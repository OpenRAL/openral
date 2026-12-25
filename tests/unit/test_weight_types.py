"""The Pro 8-bit rule reads the stored weight types, never the declared dtype.

Every model here is a real file: ONNX graphs built with ``onnx`` and quantized with
``onnxruntime.quantization``, safetensors written with ``safetensors``. The manifests
are the in-tree ones, which declare fp32 / bf16.
"""

from __future__ import annotations

import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from openral_core.exceptions import ROSConfigError, ROSRuntimeError
from openral_rskill.loader import load_rskill_manifest
from openral_rskill.quantization_gate import (
    manifest_checkpoints,
    pro_quantization_installed,
    require_pro_for_checkpoint,
    require_pro_for_manifest,
)
from openral_rskill.runtime_onnx import ONNXRuntime
from openral_rskill.weight_types import (
    low_bit_onnx_weights,
    low_bit_safetensors_weights,
    read_safetensors_entries,
)
from safetensors.numpy import save_file

onnx = pytest.importorskip("onnx", reason="builds ONNX models")
ort_quantization = pytest.importorskip("onnxruntime.quantization", reason="quantizes them")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

pytestmark = pytest.mark.skipif(
    pro_quantization_installed(), reason="OpenRAL Pro is installed: 8-bit weights are allowed"
)

_RNG = np.random.default_rng(0)


def _weight(name: str, *shape: int) -> TensorProto:
    return numpy_helper.from_array(_RNG.normal(size=shape).astype(np.float32), name)


def _save(
    path: Path, nodes: list[Any], inputs: list[Any], outputs: list[Any], stored: list[Any]
) -> Path:
    graph = helper.make_graph(nodes, "g", inputs, outputs, stored)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    onnx.save(model, path)
    return path


def _fp32_detector(path: Path) -> Path:
    """An RT-DETR-shaped fp32 model: ``images`` in, ``logits`` and ``boxes`` out."""
    return _save(
        path,
        [
            helper.make_node(
                "Constant", [], ["axes"], value=numpy_helper.from_array(np.array([2]))
            ),
            helper.make_node("ReduceMean", ["images", "axes"], ["m"], keepdims=0),
            helper.make_node("MatMul", ["m", "wl"], ["logits"]),
            helper.make_node("MatMul", ["m", "wb"], ["boxes"]),
        ],
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3, 80]),
            helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 3, 4]),
        ],
        [_weight("wl", 640, 80), _weight("wb", 640, 4)],
    )


def _dynamic_int8(source: Path, out: Path) -> None:
    ort_quantization.quantize_dynamic(source, out, weight_type=ort_quantization.QuantType.QInt8)


def _static_qdq(source: Path, out: Path) -> None:
    class _Reader(ort_quantization.CalibrationDataReader):  # type: ignore[misc,name-defined]  # reason: untyped
        def __init__(self) -> None:
            self.batches = iter([{"images": np.zeros((1, 3, 640, 640), np.float32)}])

        def get_next(self) -> dict[str, Any] | None:
            return next(self.batches, None)

    ort_quantization.quantize_static(
        source, out, _Reader(), quant_format=ort_quantization.QuantFormat.QDQ
    )


def _int4_nbits(source: Path, out: Path) -> None:
    nbits = pytest.importorskip("onnxruntime.quantization.matmul_nbits_quantizer")
    quantizer = nbits.MatMulNBitsQuantizer(onnx.load(source), block_size=32, is_symmetric=True)
    quantizer.process()
    quantizer.model.save_model_to_file(str(out))


def _cast_by_hand(_source: Path, out: Path) -> None:
    """int8 weights that plain operators turn back into floats; no quantized operator."""
    rows = numpy_helper.from_array(_RNG.integers(-127, 127, (640, 84), dtype=np.int8), "wq")
    scale = numpy_helper.from_array(np.array(0.01, np.float32), "scale")
    split = numpy_helper.from_array(np.array([80, 4]), "split")
    axes = numpy_helper.from_array(np.array([2]), "axes")
    _save(
        out,
        [
            helper.make_node("ReduceMean", ["images", "axes"], ["m"], keepdims=0),
            helper.make_node("Cast", ["wq"], ["wf"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["wf", "scale"], ["w"]),
            helper.make_node("MatMul", ["m", "w"], ["o"]),
            helper.make_node("Split", ["o", "split"], ["logits", "boxes"], axis=2),
        ],
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [
            helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 3, 80]),
            helper.make_tensor_value_info("boxes", TensorProto.FLOAT, [1, 3, 4]),
        ],
        [rows, scale, split, axes],
    )


@pytest.mark.parametrize("quantize", [_dynamic_int8, _static_qdq, _int4_nbits, _cast_by_hand])
def test_a_quantized_onnx_labelled_fp32_is_refused(
    quantize: Callable[[Path, Path], None], tmp_path: Path
) -> None:
    from openral_runner.backends.gstreamer.detector_factory import build_manifest_detector
    from openral_runner.backends.gstreamer.objects_detector import DetectorTier

    manifest = load_rskill_manifest("rskills/rtdetr-v2-r50vd")
    assert manifest.quantization.dtype.value == "fp32"
    fp32 = _fp32_detector(tmp_path / "source.onnx")
    model = tmp_path / "model_fp32.onnx"
    quantize(fp32, model)

    build_manifest_detector(manifest, onnx_path=fp32, tier=DetectorTier.CPU_ONNX)
    with pytest.raises(ROSConfigError, match="whatever dtype it declares"):
        build_manifest_detector(manifest, onnx_path=model, tier=DetectorTier.CPU_ONNX)
    with pytest.raises(ROSConfigError, match="OpenRAL Pro"):
        ONNXRuntime().load(model)


def test_a_quantized_embedding_is_a_weight_and_a_lookup_table_is_not(tmp_path: Path) -> None:
    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 4])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8])
    table = numpy_helper.from_array(_RNG.integers(0, 255, (16, 8), dtype=np.uint8), "table")
    scale = numpy_helper.from_array(np.array(0.1, np.float32), "scale")
    gather = helper.make_node("Gather", ["table", "ids"], ["rows"])
    embedding = _save(
        tmp_path / "embedding.onnx",
        [gather, helper.make_node("DequantizeLinear", ["rows", "scale"], ["out"])],
        [ids],
        [out],
        [table, scale],
    )
    # The same table, one-hot style: looked up, cast and used as data of a float layer.
    lookup = _save(
        tmp_path / "lookup.onnx",
        [
            gather,
            helper.make_node("Cast", ["rows"], ["f"], to=TensorProto.FLOAT),
            helper.make_node("MatMul", ["f", "w"], ["out"]),
        ],
        [ids],
        [out],
        [table, _weight("w", 8, 8)],
    )
    assert low_bit_onnx_weights(embedding) == {"table": "uint8"}
    assert low_bit_onnx_weights(lookup) == {}
    ONNXRuntime().load(lookup)


def test_uint8_masks_and_run_time_activation_quantization_are_not_weights(tmp_path: Path) -> None:
    mask = numpy_helper.from_array(np.tril(np.ones((1, 8, 8), np.uint8)), "mask")
    scale = numpy_helper.from_array(np.array(0.1, np.float32), "scale")
    zero = numpy_helper.from_array(np.array(128, np.uint8), "zero")
    model = _save(
        tmp_path / "masked.onnx",
        [
            helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["q"]),
            helper.make_node("DequantizeLinear", ["q", "scale", "zero"], ["xq"]),
            helper.make_node("MatMul", ["xq", "w"], ["h"]),
            helper.make_node("Cast", ["mask"], ["maskf"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["h", "maskf"], ["out"]),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8, 8])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 8])],
        [mask, scale, zero, _weight("w", 8, 8)],
    )
    assert low_bit_onnx_weights(model) == {}
    ONNXRuntime().load(model)


def test_one_low_bit_value_is_a_weight_only_where_an_integer_layer_takes_it(
    tmp_path: Path,
) -> None:
    """A 1x1 kernel of one channel has one value, as a scale, a fill or a zero point has."""
    one = numpy_helper.from_array(np.full((1, 1, 1, 1), 3, np.int8), "one")
    scale = numpy_helper.from_array(np.array(0.1, np.float32), "scale")
    ends = (
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 4, 4])],
    )
    kernel = _save(
        tmp_path / "kernel.onnx",
        [
            helper.make_node("ConvInteger", ["x", "one"], ["h"]),
            helper.make_node("Cast", ["h"], ["out"], to=TensorProto.FLOAT),
        ],
        *ends,
        [one],
    )
    fill = _save(
        tmp_path / "fill.onnx",
        [
            helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
            helper.make_node("DequantizeLinear", ["one", "scale"], ["f"]),
            helper.make_node("Mul", ["xf", "f"], ["out"]),
        ],
        *ends,
        [one, scale],
    )
    assert low_bit_onnx_weights(kernel) == {"one": "int8"}
    assert low_bit_onnx_weights(fill) == {}


def test_weights_inside_a_subgraph_are_found(tmp_path: Path) -> None:
    """The branch of an ``If`` reads an int8 weight stored in the outer graph."""
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])
    branch = helper.make_graph(
        [
            helper.make_node("DequantizeLinear", ["wq", "scale"], ["w"]),
            helper.make_node("MatMul", ["x", "w"], ["y"]),
        ],
        "branch",
        [],
        [y],
    )
    model = _save(
        tmp_path / "if.onnx",
        [helper.make_node("If", ["flag"], ["y"], then_branch=branch, else_branch=branch)],
        [
            helper.make_tensor_value_info("flag", TensorProto.BOOL, []),
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8]),
        ],
        [y],
        [
            numpy_helper.from_array(np.ones((8, 8), np.int8), "wq"),
            numpy_helper.from_array(np.array(0.1, np.float32), "scale"),
        ],
    )
    assert low_bit_onnx_weights(model) == {"wq": "int8"}


def _in_and_out() -> tuple[list[Any], list[Any]]:
    inputs = [
        helper.make_tensor_value_info("flag", TensorProto.BOOL, []),
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8]),
    ]
    return inputs, [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])]


def _branch(stored: TensorProto) -> Any:
    out = helper.make_tensor_value_info(f"{stored.name}_out", stored.data_type, list(stored.dims))
    copy = helper.make_node("Identity", [stored.name], [out.name])
    return helper.make_graph([copy], stored.name, [], [out], [stored])


@pytest.mark.parametrize("low_bit", [("then", "else"), ("then",), ("else",), ()])
def test_a_weight_that_a_branch_returns_is_found(tmp_path: Path, low_bit: tuple[str, ...]) -> None:
    """The branches store the weight; the outer graph multiplies with what they return."""
    branches = {
        name: _branch(
            numpy_helper.from_array(np.ones((8, 8), np.int8 if name in low_bit else np.int32), name)
        )
        for name in ("then", "else")
    }
    chosen = helper.make_node(
        "If", ["flag"], ["wq"], then_branch=branches["then"], else_branch=branches["else"]
    )
    inputs, outputs = _in_and_out()
    model = _save(
        tmp_path / "if_out.onnx",
        [
            chosen,
            helper.make_node("Cast", ["wq"], ["w"], to=TensorProto.FLOAT),
            helper.make_node("MatMul", ["x", "w"], ["y"]),
        ],
        inputs,
        outputs,
        [],
    )
    found = low_bit_onnx_weights(model)
    assert list(found.values()) == ["int8"] * min(1, len(low_bit))
    assert set(found) <= set(low_bit)


@pytest.mark.parametrize("read_inside", [True, False], ids=["read-inside", "handed-out"])
def test_a_weight_that_goes_through_a_loop_is_found(tmp_path: Path, read_inside: bool) -> None:
    """The body has its own names for what the node hands in, and for what it hands out."""
    integer = helper.make_tensor_value_info
    read = [
        helper.make_node("Cast", ["w_in"], ["w"], to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["x", "w"], ["product"]),
    ]
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["go_in"], ["go_out"]),
            helper.make_node("Identity", ["w_in"], ["w_out"]),
            *(read if read_inside else []),
        ],
        "body",
        [
            integer("i", TensorProto.INT64, []),
            integer("go_in", TensorProto.BOOL, []),
            integer("w_in", TensorProto.INT8, [8, 8]),
        ],
        [integer("go_out", TensorProto.BOOL, []), integer("w_out", TensorProto.INT8, [8, 8])],
    )
    after = [
        helper.make_node("Cast", ["w_last"], ["w_float"], to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["x", "w_float"], ["y"]),
    ]
    inputs, outputs = _in_and_out()
    model = _save(
        tmp_path / "loop.onnx",
        [
            helper.make_node("Loop", ["", "flag", "wq"], ["w_last"], body=body),
            *([helper.make_node("Identity", ["x"], ["y"])] if read_inside else after),
        ],
        inputs,
        outputs,
        [numpy_helper.from_array(np.ones((8, 8), np.int8), "wq")],
    )
    assert low_bit_onnx_weights(model) == {"wq": "int8"}


@pytest.mark.parametrize("op", ["Loop", "Scan"])
@pytest.mark.parametrize("states", ["replaced", "swapped", "handed-on"])
def test_a_weight_that_only_some_passes_of_a_loop_hold_is_found(
    tmp_path: Path, op: str, states: str
) -> None:
    """A body that never runs returns the first states, and a second pass reads what the first
    one returned."""
    info = helper.make_tensor_value_info
    int8, bool_ = TensorProto.INT8, TensorProto.BOOL
    # Three states, so that a weight needs three passes to reach the one that is read.
    outs = {"replaced": ["z", "z", "z"], "swapped": ["b", "a", "z"], "handed-on": ["b", "c", "z"]}
    nodes = [
        helper.make_node("Identity", [name], [f"{state}_out"])
        for state, name in zip("abc", outs[states], strict=True)
    ]
    read_inside = states != "replaced"
    if read_inside:
        nodes += [
            helper.make_node("Cast", ["a"], ["w"], to=TensorProto.FLOAT),
            helper.make_node("MatMul", ["x", "w"], ["product"]),
        ]
    before: list[Any] = [info("i", TensorProto.INT64, []), info("go", bool_, [])]
    more: list[Any] = [helper.make_node("Identity", ["go"], ["go_out"])]
    is_loop = op == "Loop"
    body = helper.make_graph(
        [*(more if is_loop else []), *nodes],
        "body",
        [
            *(before if is_loop else []),
            *(info(state, int8, [8, 8]) for state in "abc"),
            *([] if is_loop else [info("row", TensorProto.FLOAT, [8])]),
        ],
        [
            *([info("go_out", bool_, [])] if is_loop else []),
            *(info(f"{state}_out", int8, [8, 8]) for state in "abc"),
        ],
    )
    first = {
        "replaced": ["wq", "z", "z"],
        "swapped": ["z", "wq", "z"],
        "handed-on": ["z", "z", "wq"],
    }
    lasts = ["a_last", "b_last", "c_last"]
    node = (
        helper.make_node("Loop", ["", "flag", *first[states]], lasts, body=body)
        if is_loop
        else helper.make_node("Scan", [*first[states], "x"], lasts, body=body, num_scan_inputs=1)
    )
    after = [
        helper.make_node("Cast", ["a_last"], ["w_float"], to=TensorProto.FLOAT),
        helper.make_node("MatMul", ["x", "w_float"], ["y"]),
    ]
    inputs, outputs = _in_and_out()
    model = _save(
        tmp_path / "states.onnx",
        [
            helper.make_node("Cast", ["x"], ["z"], to=int8),  # made at run time, not stored
            node,
            *([helper.make_node("Identity", ["x"], ["y"])] if read_inside else after),
        ],
        inputs,
        outputs,
        [numpy_helper.from_array(np.ones((8, 8), np.int8), "wq")],
    )
    assert low_bit_onnx_weights(model) == {"wq": "int8"}


@pytest.mark.parametrize(
    "content", [b"", b"not a model at all", b"\x18\x00\x00\x00ORTM" + b"\0" * 64]
)
def test_an_onnx_file_that_cannot_be_inspected_is_refused(content: bytes, tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(content)
    with pytest.raises(ROSConfigError):
        ONNXRuntime().load(model)


def test_a_missing_onnx_file_keeps_its_own_error(tmp_path: Path) -> None:
    with pytest.raises(ROSRuntimeError, match="not found"):
        ONNXRuntime().load(tmp_path / "absent.onnx")


@pytest.mark.parametrize(
    "tensors",
    [
        {"model.q_proj.weight": np.ones((8, 8), np.int8)},
        {  # a bitsandbytes NF4 pack: packed bytes plus its companions
            "q.weight": np.ones((32, 1), np.uint8),
            "q.weight.quant_state.bitsandbytes__nf4": np.ones(4, np.uint8),
        },
        {"q.weight": np.ones((8, 8), np.int8), "q.SCB": np.ones(8, np.float32)},
        {"q.qweight": np.ones((8, 8), np.int32), "q.scales": np.ones((8, 1), np.float16)},
        {"q.weight_packed": np.ones((8, 8), np.int32)},
    ],
    ids=["plain-int8", "bnb-nf4", "bnb-int8", "gptq", "compressed-tensors"],
)
def test_a_quantized_safetensors_checkpoint_labelled_bf16_is_refused(
    tensors: dict[str, npt.NDArray[Any]], tmp_path: Path
) -> None:
    """No ``quantization_config`` anywhere: only the stored types tell."""
    save_file(tensors, tmp_path / "model.safetensors")
    manifest = load_rskill_manifest("rskills/smolvla-libero").model_copy(
        update={"weights_uri": f"local://{tmp_path}"}
    )
    with pytest.raises(ROSConfigError, match="whatever dtype it declares"):
        require_pro_for_manifest(manifest)


def test_fp8_is_refused_by_its_type_whatever_the_tensor_is_called() -> None:
    assert low_bit_safetensors_weights({"blocks.0.lin": {"dtype": "F8_E4M3", "shape": [4]}}) == {
        "blocks.0.lin": "F8_E4M3"
    }


def test_masks_token_ids_and_flags_in_a_float_checkpoint_pass(tmp_path: Path) -> None:
    save_file(
        {
            "h.0.attn.weight": np.ones((8, 8), np.float16),
            "h.0.attn.bias": np.tril(np.ones((1, 1, 1024, 1024), np.uint8)),
            "lookup_table": np.ones((256, 3), np.uint8),
            "valid": np.ones((8, 8), np.bool_),
            "position_ids": np.ones((1, 8), np.int64),
        },
        tmp_path / "model.safetensors",
    )
    require_pro_for_checkpoint(f"local://{tmp_path}", what="float checkpoint")


def test_the_base_model_under_an_adapter_is_checked_too(tmp_path: Path) -> None:
    save_file({"q.weight": np.ones((8, 8), np.int8)}, tmp_path / "model.safetensors")
    lora = load_rskill_manifest("rskills/pi05-metal-pick-place")
    assert lora.base_weights_uri in manifest_checkpoints(lora, lora.weights_uri)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    patched = lora.model_copy(
        update={"weights_uri": f"local://{adapter}", "base_weights_uri": f"local://{tmp_path}"}
    )
    with pytest.raises(ROSConfigError, match="whatever dtype it declares"):
        require_pro_for_manifest(patched)


def test_a_cached_hub_checkpoint_is_read_without_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned commit in the Hub cache is checked from its files, as a robot offline has it."""
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    sha = "3cef6b29f29d5e6c454f7c77f41d31832fad7861"
    snapshot = tmp_path / "models--Calvert0921--smolvla_franka_liftcube_1000" / "snapshots" / sha
    snapshot.mkdir(parents=True)
    source = f"hf://Calvert0921/smolvla_franka_liftcube_1000@{sha}"
    (snapshot / "config.json").write_text("{}")
    save_file({"q.weight": np.ones((8, 8), np.float32)}, snapshot / "model.safetensors")
    require_pro_for_checkpoint(source, what="fp32 in the cache")
    save_file({"q.weight": np.ones((8, 8), np.int8)}, snapshot / "model.safetensors")
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(source, what="int8 in the cache")


@pytest.mark.parametrize(
    "header",
    [
        b"[]",
        b'{"a":' + b"[" * 200_000,
        b'{"a.weight":{"dtype":"I8","shape":5}}',
        b'{"a":{"dtype":"F32","shape":[' + b"9" * 5000 + b"]}}",
    ],
    ids=["not-an-object", "nested-too-deeply", "shape-is-a-number", "endless-number"],
)
def test_a_malformed_safetensors_header_is_a_config_error(header: bytes, tmp_path: Path) -> None:
    model = tmp_path / "model.safetensors"
    model.write_bytes(struct.pack("<Q", len(header)) + header)
    with pytest.raises(ROSConfigError, match="header"):
        read_safetensors_entries(model)
    with pytest.raises(ROSConfigError, match="header"):
        require_pro_for_checkpoint(f"local://{tmp_path}", what="malformed")


@pytest.mark.parametrize(
    "config", ["[1]", "{broken", "[" * 200_000], ids=["list", "broken", "deep"]
)
def test_a_malformed_checkpoint_config_is_a_config_error(config: str, tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(config)
    with pytest.raises(ROSConfigError, match="checkpoint config"):
        require_pro_for_checkpoint(str(tmp_path), what="malformed")


def test_a_single_weight_file_is_checked_by_its_path(tmp_path: Path) -> None:
    model = tmp_path / "model.safetensors"
    save_file({"q.weight": np.ones((8, 8), np.int8)}, model)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(str(model), what="one file")


@pytest.mark.parametrize("source", ["{folder}/policy.pt", "{folder}"])
def test_pickled_weights_are_logged_as_not_checked(
    tmp_path: Path, source: str, events_of: Callable[[str], list[Any]]
) -> None:
    """Named by its own path, the file passed without a word."""
    logs = events_of("openral_rskill.quantization_gate.log")
    (tmp_path / "policy.pt").write_bytes(b"\x80\x02}q\x00.")
    require_pro_for_checkpoint(source.format(folder=tmp_path), what="pickled")
    found = [log for log in logs if log["event"] == "quantization.weights_not_inspectable"]
    assert [log["files"] for log in found] == [["policy.pt"]]


def test_a_linked_folder_of_a_checkpoint_is_checked(tmp_path: Path) -> None:
    """A loader follows the link; the check read no file behind it."""
    elsewhere, checkpoint = tmp_path / "elsewhere", tmp_path / "checkpoint"
    elsewhere.mkdir()
    checkpoint.mkdir()
    save_file({"q.weight": np.ones((8, 8), np.int8)}, elsewhere / "model.safetensors")
    (elsewhere / "up").symlink_to(checkpoint, target_is_directory=True)  # and it still ends
    (checkpoint / "transformer").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(ROSConfigError, match=r"q\.weight"):
        require_pro_for_checkpoint(str(checkpoint), what="linked folder")


def _varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def _field(number: int, value: int | bytes) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    return _varint(number << 3 | 2) + _varint(len(value)) + value


def _nested_functions(levels: int, name: bytes = b"x") -> bytes:
    """Function ``i`` calls function ``i + 1`` twice: 2**levels calls in a few hundred bytes.

    ``name`` is an input of the innermost node.
    """
    call = _field(4, b"f0") + _field(7, b"d")
    model = _field(7, _field(1, call))
    for i in range(levels):
        inner = _field(4, b"f%d" % (i + 1)) + _field(7, b"d")
        body = _field(1, b"f%d" % i) + _field(7, inner) * 2 + _field(10, b"d")
        model += _field(25, body)
    leaf = _field(4, b"Relu") + _field(1, name)
    return model + _field(25, _field(1, b"f%d" % levels) + _field(7, leaf) + _field(10, b"d"))


@pytest.mark.parametrize(
    "content",
    [
        b"\xff" * 3_000_000 + b"\x01",
        _field(7, _field(5, _field(8, 10**12))),
        _field(7, _field(1, 5)),
        _nested_functions(30),
        _nested_functions(20, b"n" * 10_000_000),
    ],
    ids=[
        "endless-varint",
        "number-as-name",
        "number-as-node",
        "nested-functions",
        "nested-functions-long-name",
    ],
)
def test_a_hostile_onnx_file_is_refused_quickly(content: bytes, tmp_path: Path) -> None:
    model = tmp_path / "model.onnx"
    model.write_bytes(content)
    start = time.process_time()  # a busy machine makes the clock on the wall useless
    with pytest.raises(ROSConfigError, match="cannot read the ONNX model"):
        low_bit_onnx_weights(model)
    assert time.process_time() - start < 60


def test_low_bit_tensors_taken_for_data_are_logged(tmp_path: Path, events_of: Any) -> None:
    """The names or operators are not ones the rule knows; the load goes on and says so."""
    events = events_of("openral_rskill.weight_types.log")
    save_file({"proj.w": np.ones((8, 8), np.int8)}, tmp_path / "model.safetensors")
    require_pro_for_checkpoint(f"local://{tmp_path}", what="unknown name")
    model = _save(
        tmp_path / "einsum.onnx",
        [
            helper.make_node("Cast", ["wq"], ["w"], to=TensorProto.FLOAT),
            helper.make_node("Einsum", ["x", "w"], ["y"], equation="ij,jk->ik"),
        ],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(np.ones((8, 8), np.int8), "wq")],
    )
    assert low_bit_onnx_weights(model) == {}
    logged = [e["tensors"] for e in events if e["event"] == "quantization.low_bit_not_counted"]
    assert logged == [{"proj.w": "I8"}, {"wq": "int8"}]
