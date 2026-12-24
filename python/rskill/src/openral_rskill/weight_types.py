"""Read the types of the weights a checkpoint file really stores.

A manifest dtype, a file name or a metadata field is a label: an int8 model can be
called ``fp32``. The ADR-0123 gate (:mod:`openral_rskill.quantization_gate`) reads
the file instead. Only headers and graph structure are read, never tensor data, and
no model code runs and no model library is needed, so every load path can use it.

What counts as a weight of 8 bits or fewer:

- **safetensors**: a tensor in an FP8 / FP4-class type (nothing else is stored that
  way); an ``I8`` / ``U8`` tensor with two or more dimensions that is a layer weight
  (its last name part is ``weight``, ``kernel``, ``qdata``, ...); or a tensor with the
  companions a quantizer writes (bitsandbytes ``SCB`` / ``quant_state``, GPTQ / AWQ
  ``qweight``, compressed-tensors ``weight_packed``), whatever type packs it.
- **ONNX**: a stored tensor of 8 bits or fewer that is the weight input of a quantized
  operator (``MatMulNBits``, ``MatMulInteger``, ``ConvInteger``, ``QLinear*``, ...),
  the data input of ``DequantizeLinear``, or that a chain of casts, reshapes and
  constant scaling turns into the weight of a ``MatMul``, ``Gemm`` or ``Conv``. The chain
  is followed into model functions and the bodies of ``If``, ``Loop`` and ``Scan``, and out
  of them again.

Everything else of 8 bits or fewer is data, not a quantized weight: boolean and
uint8 masks (GPT-2 stores its causal mask as ``attn.bias``), lookup tables, token
ids, zero points, and activations quantized at run time around 16/32-bit weights.
"""

from __future__ import annotations

import json
import mmap
import re
import struct
from collections import ChainMap
from collections.abc import Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import structlog
from openral_core.exceptions import ROSConfigError

__all__ = [
    "low_bit_onnx_weights",
    "low_bit_safetensors_weights",
    "read_safetensors_entries",
]

log = structlog.get_logger(__name__)


def _log_not_counted(tensors: Mapping[str, str], *, file: str = "") -> None:
    """Say which low-bit tensors were taken for data, so a wrong guess can be seen."""
    if tensors:
        log.info(
            "quantization.low_bit_not_counted",
            count=len(tensors),
            tensors=dict(sorted(tensors.items())[:5]),
            **({"file": file} if file else {}),
        )


# ── safetensors ──────────────────────────────────────────────────────────────

_PREFIX_BYTES = 8
#: The safetensors library's own cap on the JSON header.
_MAX_HEADER_BYTES = 100_000_000
_LOW_BIT_FLOAT = re.compile(r"^F[468](_|$)")
_LOW_BIT_INT = frozenset({"I8", "U8", "I4", "U4", "I2", "U2"})
#: Last name part of a tensor that a layer multiplies by.
_WEIGHT_LEAF = re.compile(r"^(weight|weights|kernel|\w*_weight|\w*_data|\w*qdata)$")
#: Low-bit weights packed in a wider integer type; only a quantizer writes these names.
_PACKED_LEAF = frozenset({"qweight", "weight_packed"})
#: ``<weight>.<suffix>`` (bitsandbytes 4-bit) or ``<module>.<suffix>`` (LLM.int8).
_WEIGHT_COMPANION = (".quant_state.bitsandbytes__", ".quant_map")
_MIN_WEIGHT_RANK = 2


def read_safetensors_entries(path: Path | str) -> dict[str, dict[str, Any]]:
    """The header entries (``dtype``, ``shape``) of one ``.safetensors`` file, by tensor name.

    Raises:
        ROSConfigError: The file is not a readable safetensors file.
    """
    p = Path(path)
    try:
        with p.open("rb") as fh:
            (length,) = struct.unpack("<Q", fh.read(_PREFIX_BYTES))
            if length > min(_MAX_HEADER_BYTES, p.stat().st_size):
                raise ValueError("header length exceeds the file")
            header = json.loads(fh.read(length))
    except (OSError, ValueError, RecursionError, struct.error) as exc:
        raise ROSConfigError(f"{p}: cannot read the safetensors header: {exc}") from exc
    if not isinstance(header, dict) or not all(isinstance(v, dict) for v in header.values()):
        raise ROSConfigError(f"{p}: safetensors header is not a JSON object of tensors")
    header.pop("__metadata__", None)
    if not all(isinstance(entry.get("shape"), list) for entry in header.values()):
        raise ROSConfigError(f"{p}: a tensor in the safetensors header has no list of dimensions")
    return header


def low_bit_safetensors_weights(entries: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """The weights of 8 bits or fewer among a checkpoint's safetensors header entries.

    Args:
        entries: Tensor name to header entry (``dtype``, ``shape``), all shards merged.

    Returns:
        Tensor name to stored dtype; empty when every weight is 16 bits or wider.

    Example:
        >>> low_bit_safetensors_weights({"q.weight": {"dtype": "I8", "shape": [8, 8]}})
        {'q.weight': 'I8'}
        >>> mask = {"h.0.attn.bias": {"dtype": "U8", "shape": [1, 1, 1024, 1024]}}
        >>> low_bit_safetensors_weights(mask)
        {}
    """
    packed = {
        name.split(marker)[0] for name in entries for marker in _WEIGHT_COMPANION if marker in name
    } | {f"{name.removesuffix('.SCB')}.weight" for name in entries if name.endswith(".SCB")}
    found: dict[str, str] = {}
    for name, entry in entries.items():
        dtype = str(entry.get("dtype", "")).upper()
        leaf = re.split(r"[./:]", name)[-1]
        if (
            _LOW_BIT_FLOAT.match(dtype)
            or name in packed
            or leaf in _PACKED_LEAF
            or (
                dtype in _LOW_BIT_INT
                and len(entry.get("shape") or ()) >= _MIN_WEIGHT_RANK
                and _WEIGHT_LEAF.match(leaf)
            )
        ):
            found[name] = dtype
    if not found:
        stored = {name: str(entry.get("dtype", "")).upper() for name, entry in entries.items()}
        _log_not_counted({name: dtype for name, dtype in stored.items() if dtype in _LOW_BIT_INT})
    return found


# ── ONNX ─────────────────────────────────────────────────────────────────────

#: ``onnx.TensorProto.DataType`` values of 8 bits or fewer that can hold a weight.
_ONNX_LOW_BIT = {
    2: "uint8",
    3: "int8",
    17: "float8e4m3fn",
    18: "float8e4m3fnuz",
    19: "float8e5m2",
    20: "float8e5m2fnuz",
    21: "uint4",
    22: "int4",
    23: "float4e2m1",
    24: "float8e8m0",
    25: "uint2",
    26: "int2",
}
#: Quantized operators, and which of their inputs carry a weight.
_QUANTIZED_INPUTS: dict[str, tuple[int, ...]] = {
    "DequantizeLinear": (0,),
    "MatMulNBits": (1,),
    "GatherBlockQuantized": (0,),
    "MatMulInteger": (0, 1),
    "MatMulInteger16": (0, 1),
    "MatMulIntegerToFloat": (0, 1),
    "DynamicQuantizeMatMul": (1,),
    "ConvInteger": (1,),
    "ConvTransposeInteger": (1,),
    "QLinearConv": (3,),
    "QLinearConvTranspose": (3,),
    "QLinearMatMul": (0, 3),
    "QGemm": (0, 3),
    "QAttention": (1,),
    "DynamicQuantizeLSTM": (1, 2),
    "QEmbedLayerNormalization": (2, 3, 4),
    "QMoE": tuple(range(2, 12)),
}
#: Float operators, and the input that is their weight.
_WEIGHT_INPUTS: dict[str, tuple[int, ...]] = {
    "MatMul": (0, 1),
    "Gemm": (0, 1),
    "FusedMatMul": (0, 1),
    "Conv": (1,),
    "FusedConv": (1,),
    "ConvTranspose": (1,),
}
#: Operators that also take a scale or a fill where others take a weight.
_SINGLE_IS_NO_WEIGHT = frozenset({"DequantizeLinear", *_WEIGHT_INPUTS})
#: Operators that move or rescale stored values without looking anything up in them.
_CARRY = frozenset(
    {
        "Cast", "CastLike", "BitCast", "Identity", "Reshape", "Transpose", "Squeeze", "Unsqueeze",
        "Flatten", "Slice", "Split", "Concat", "Mul", "Div", "Add", "Sub",
    }
)  # fmt: skip
#: Operators with a body graph: the first input the body's own inputs take, matched from the
#: same position on (``None``: the body has none), and how many body outputs come before
#: those that become the node's (``Loop``: the condition).
_BODIES: dict[str, tuple[int | None, int]] = {"If": (None, 0), "Loop": (2, 1), "Scan": (0, 0)}
_ORT_FORMAT_MAGIC = b"ORTM"
_MAX_DEPTH = 32
#: Fields read in one model. A function is read again at every call, so a small file can
#: describe an endless walk; a real graph of 100,000 nodes stays far below.
_MAX_FIELDS = 5_000_000
_MAX_VARINT_BYTES = 10

_VARINT, _FIXED64, _BYTES, _FIXED32 = 0, 1, 2, 5
_Buffer = memoryview


def _varint(buf: _Buffer, pos: int) -> tuple[int, int]:
    value = 0
    for index in range(_MAX_VARINT_BYTES):
        byte = buf[pos + index]
        value |= (byte & 0x7F) << (7 * index)
        if byte < 0x80:  # noqa: PLR2004  # reason: protobuf continuation bit
            return value, pos + index + 1
    raise ValueError("protobuf integer longer than 10 bytes")


def _view(value: _Buffer | int) -> _Buffer:
    """``value`` when it is bytes: a hostile file can put a number where a message belongs."""
    if not isinstance(value, memoryview):
        raise ValueError("protobuf field has the wrong type")
    return value


@dataclass(frozen=True)
class _Stored:
    """A stored tensor: its low-bit type (``None`` when 16 bits or wider) and its name.

    ``looked_up``: rows picked by a ``Gather``. That is a quantized embedding only when
    dequantized; otherwise it is a lookup table. ``single``: one value, which is a weight
    only where an integer operator takes it as one; elsewhere it is a scale or a fill.
    """

    name: str
    low_bit: str | None
    looked_up: bool = False
    single: bool = False


@dataclass
class _Function:
    inputs: list[str]
    outputs: list[str]
    nodes: list[_Buffer]


@dataclass
class _Scan:
    functions: dict[tuple[str, str], _Function] = field(default_factory=dict)
    found: dict[str, str] = field(default_factory=dict)
    low_bit: dict[str, str] = field(default_factory=dict)  # every one stored, weight or not
    steps: int = 0

    def step(self, count: int = 1) -> None:
        self.steps += count
        if self.steps > _MAX_FIELDS:
            raise ValueError("graph too large")

    def fields(self, message: _Buffer | int) -> Iterator[tuple[int, Any]]:
        """The ``(field number, value)`` pairs of one protobuf message; bytes stay a view."""
        buf = _view(message)
        pos, end = 0, len(buf)
        while pos < end:
            key, pos = _varint(buf, pos)
            number, wire = key >> 3, key & 7
            value: Any
            if wire == _VARINT:
                value, pos = _varint(buf, pos)
            elif wire == _BYTES:
                size, pos = _varint(buf, pos)
                value, pos = buf[pos : pos + size], pos + size
            elif wire in (_FIXED64, _FIXED32):
                size = 8 if wire == _FIXED64 else 4
                value, pos = buf[pos : pos + size], pos + size
            else:
                raise ValueError(f"unsupported protobuf wire type {wire}")
            if pos > end:
                raise ValueError("truncated protobuf message")
            self.step()
            yield number, value

    def text(self, value: _Buffer | int) -> str:
        """Decode a name; a long one costs more steps, as its bytes are copied."""
        view = _view(value)
        self.step(len(view) // 1024)
        return bytes(view).decode("utf-8", "replace")

    def store(self, stored: MutableMapping[str, _Stored], tensor: _Stored) -> None:
        stored[tensor.name] = tensor
        if tensor.low_bit is not None and not tensor.single:
            self.low_bit[tensor.name] = tensor.low_bit


def _tensor(scan: _Scan, buf: _Buffer, name: str = "") -> _Stored:
    dims: list[int] = []
    data_type = 0
    for number, value in scan.fields(buf):
        if number == 1 and isinstance(value, int):
            dims.append(value)
        elif number == 1:  # packed
            pos = 0
            while pos < len(_view(value)):
                scan.step()
                dim, pos = _varint(value, pos)
                dims.append(dim)
        elif number == 2 and isinstance(value, int):  # noqa: PLR2004  # reason: TensorProto.data_type
            data_type = value
        elif number == 8:  # noqa: PLR2004  # reason: TensorProto.name
            name = name or scan.text(value)
    low_bit = _ONNX_LOW_BIT.get(data_type) if all(dims) else None  # a 0 dimension: no values
    return _Stored(name, low_bit, single=not any(dim > 1 for dim in dims))


@dataclass
class _Node:
    op: str = ""
    domain: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    tensor: _Buffer | None = None
    graphs: list[_Buffer] = field(default_factory=list)
    scan_inputs: int = 0  # a Scan's inputs after its states


def _node(scan: _Scan, buf: _Buffer) -> _Node:
    node = _Node()
    for number, value in scan.fields(buf):
        match number:
            case 1:
                node.inputs.append(scan.text(value))
            case 2:
                node.outputs.append(scan.text(value))
            case 4:
                node.op = scan.text(value)
            case 7:
                node.domain = scan.text(value)
            case 5:
                attribute, number_value = "", 0
                for attr_number, attr_value in scan.fields(value):
                    if attr_number == 1:
                        attribute = scan.text(attr_value)
                    elif attr_number == 3 and isinstance(attr_value, int):  # noqa: PLR2004  # reason: AttributeProto.i
                        number_value = attr_value
                    elif attr_number == 5:  # noqa: PLR2004  # reason: AttributeProto.t
                        node.tensor = attr_value
                    elif attr_number in (6, 11):  # AttributeProto.g, .graphs
                        node.graphs.append(attr_value)
                if attribute == "num_scan_inputs":
                    node.scan_inputs = number_value
    return node


def _any_of(sources: Sequence[_Stored | None]) -> _Stored | None:
    """What a value is that comes from one of ``sources``: one low-bit weight is enough."""
    low = [s for s in sources if s is not None and s.low_bit is not None]
    if low:
        return min(low, key=lambda s: (s.single, s.looked_up))
    return None if None in sources else sources[0]


def _scan_bodies(
    scan: _Scan, node: _Node, stored: MutableMapping[str, _Stored], depth: int
) -> None:
    """Follow stored tensors into a node's body graphs, and those the bodies hand back out."""
    first, skipped = _BODIES.get(node.op, (None, 0))
    given = [] if first is None else [stored.get(name) for name in node.inputs[first:]]
    carried = max(0, len(given) - node.scan_inputs)  # the states of a Loop or a Scan
    while True:
        returned = [
            _scan_graph(
                scan, graph, ChainMap({}, stored), depth + 1, [None] * (first or 0) + given
            )[skipped:]
            for graph in node.graphs
        ]
        # A state holds what it started with, also when the body never runs, or what a pass
        # returned. Repeated until no pass brings anything new: a state only ever gets lower.
        states = [
            _any_of([state, *(outputs[index] for outputs in returned if index < len(outputs))])
            for index, state in enumerate(given[:carried])
        ]
        if states == given[:carried]:
            break
        given[:carried] = states
    if node.op not in _BODIES:
        return
    results = [_any_of(sources) for sources in zip(*returned, strict=False)]
    results[:carried] = states
    for output, result in zip(node.outputs, results, strict=False):
        if result is not None:
            stored[output] = result


def _scan_nodes(  # noqa: PLR0912  # reason: one linear walk, a branch per operator class
    scan: _Scan, nodes: Sequence[_Buffer], stored: MutableMapping[str, _Stored], depth: int
) -> None:
    """Follow stored tensors through ``nodes`` (topological order), noting low-bit weights."""
    if depth > _MAX_DEPTH:
        raise ValueError("graphs nested too deeply")
    for raw in nodes:
        node = _node(scan, raw)
        if node.graphs:
            _scan_bodies(scan, node, stored, depth)
        if node.op == "Constant" and node.tensor is not None and node.outputs:
            scan.store(stored, _tensor(scan, node.tensor, node.outputs[0]))
            continue
        function = scan.functions.get((node.domain, node.op))
        if function is not None:
            inner = {
                formal: stored[actual]
                for formal, actual in zip(function.inputs, node.inputs, strict=False)
                if actual in stored
            }
            _scan_nodes(scan, function.nodes, inner, depth + 1)
            for formal, actual in zip(function.outputs, node.outputs, strict=False):
                if formal in inner:
                    stored[actual] = inner[formal]
            continue
        sources = [stored.get(name) for name in node.inputs]
        weights = _QUANTIZED_INPUTS.get(node.op) or _WEIGHT_INPUTS.get(node.op, ())
        for index in weights:
            source = sources[index] if index < len(sources) else None
            if (
                source is not None
                and source.low_bit is not None
                and not (source.looked_up and node.op in _WEIGHT_INPUTS)
                and not (source.single and node.op in _SINGLE_IS_NO_WEIGHT)
            ):
                scan.found[source.name] = source.low_bit
        if node.op == "Gather" and sources and sources[0] is not None:
            stored[node.outputs[0]] = replace(sources[0], looked_up=True)
        elif node.op in _CARRY and sources and sources[0] is not None:
            # Arithmetic only carries a stored value while every operand is stored too:
            # a table added to an activation is no longer a weight.
            operands = sources if node.op in {"Mul", "Div", "Add", "Sub", "Concat"} else sources[:1]
            if all(s is not None for s in operands):
                low = next((s for s in operands if s and s.low_bit and not s.single), sources[0])
                for output in node.outputs:
                    stored[output] = low


def _scan_graph(
    scan: _Scan,
    buf: _Buffer,
    stored: MutableMapping[str, _Stored],
    depth: int,
    given: Sequence[_Stored | None] = (),
) -> list[_Stored | None]:
    """Scan one graph whose inputs are ``given``; the stored tensors behind its outputs."""
    nodes: list[_Buffer] = []
    inputs: list[str] = []
    outputs: list[str] = []
    for number, value in scan.fields(buf):
        if number == 1:
            nodes.append(value)
        elif number == 5:  # noqa: PLR2004  # reason: GraphProto.initializer
            scan.store(stored, _tensor(scan, value))
        elif number in (11, 12):  # GraphProto.input, .output: ValueInfoProto
            names = [scan.text(name) for key, name in scan.fields(value) if key == 1]
            (inputs if number == 11 else outputs).append(names[-1] if names else "")  # noqa: PLR2004  # reason: GraphProto.input
        elif number == 15:  # noqa: PLR2004  # reason: GraphProto.sparse_initializer
            for sparse_number, sparse_value in scan.fields(value):
                if sparse_number == 1:
                    scan.store(stored, _tensor(scan, sparse_value))
    for name, source in zip(inputs, given, strict=False):
        if source is not None:
            stored[name] = source
    _scan_nodes(scan, nodes, stored, depth)
    return [stored.get(name) for name in outputs]


def _function(scan: _Scan, buf: _Buffer) -> tuple[tuple[str, str], _Function]:
    name = domain = ""
    function = _Function([], [], [])
    for number, value in scan.fields(buf):
        match number:
            case 1:
                name = scan.text(value)
            case 4:
                function.inputs.append(scan.text(value))
            case 5:
                function.outputs.append(scan.text(value))
            case 7:
                function.nodes.append(value)
            case 10:
                domain = scan.text(value)
    return (domain, name), function


def low_bit_onnx_weights(path: Path | str) -> dict[str, str]:
    """The weights of 8 bits or fewer stored in an ONNX model (graph structure only).

    Args:
        path: An ``.onnx`` file. Weights in an external-data file are covered: the graph
            holds their type.

    Returns:
        Tensor name to stored type; empty when every weight is 16 bits or wider.

    Raises:
        ROSConfigError: The file is missing, is not an ONNX model, or is in ONNX
            Runtime's own ``.ort`` format, whose weight types cannot be read here.
    """
    p = Path(path)
    scan = _Scan()
    try:
        with p.open("rb") as fh:
            # Not closed here: slices of it live until this call's locals go.
            mapped = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        if mapped[4:8] == _ORT_FORMAT_MAGIC:
            raise ROSConfigError(
                f"{p}: ONNX Runtime format model; its weight types cannot be checked. "
                "Use the .onnx model it was converted from."
            )
        graphs = _scan_model(scan, memoryview(mapped))
    except (OSError, ValueError, IndexError) as exc:
        raise ROSConfigError(f"{p}: cannot read the ONNX model: {exc}") from exc
    if not graphs:
        raise ROSConfigError(f"{p}: not an ONNX model (no graph)")
    if not scan.found:
        _log_not_counted(scan.low_bit, file=str(p))
    return scan.found


def _scan_model(scan: _Scan, view: _Buffer) -> int:
    """Scan every graph of a ``ModelProto``; the number of graphs found."""
    graphs: list[_Buffer] = []
    for number, value in scan.fields(view):
        if number == 7 and not isinstance(value, int):  # noqa: PLR2004  # reason: ModelProto.graph
            graphs.append(value)
        elif number == 25:  # noqa: PLR2004  # reason: ModelProto.functions
            key, function = _function(scan, value)
            scan.functions[key] = function
    for graph in graphs:
        _scan_graph(scan, graph, {}, 0)
    return len(graphs)
