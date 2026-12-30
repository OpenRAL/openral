"""Unit tests for the shared sidecar port-derivation helper.

``openral_sim._sidecar_common.sidecar_port_for_key`` replaces five
byte-for-byte copies of a SHA-256(-or-SHA-1)-digest-into-port-range helper
that used to live in ``backends/isaac_sim.py``, ``backends/robotwin.py``,
``backends/rlbench.py``, ``policies/lingbot_vla2.py``, and
``policies/rldx.py``. Each caller's port for a fixed identity key must stay
byte-identical after consolidation — a changed port would silently break a
sidecar an operator already has running. The expected values below were
computed from each module's original (pre-consolidation) implementation
before it was deleted.
"""

from __future__ import annotations

import os
import socket
import sys
from contextlib import closing
from pathlib import Path

import pytest
from openral_sim._sidecar_common import (
    _LOOPBACK_BINDS,
    listening_socket,
    sidecar_port_for_key,
    torch_backend,
    venv_ptxas,
)


def test_isaac_sim_port_matches_original_implementation() -> None:
    from openral_sim.backends.isaac_sim import _scene_default_port

    # 20000-32767 since 2026-10-23 (below Linux's ephemeral range; Spark restock R332): the
    # band moved, the derivation (sha256 of the scene key) did not.
    assert _scene_default_port("test_task", "franka_panda", "default") == 22739


def test_robotwin_port_matches_original_implementation() -> None:
    from openral_sim.backends.robotwin import _scene_default_port

    assert _scene_default_port("test_task", "aloha") == 38498


def test_rlbench_port_matches_original_implementation() -> None:
    from openral_sim.backends.rlbench import _scene_default_port

    assert _scene_default_port("reach_target", 0) == 21361


def test_lingbot_default_ports_differ_with_what_is_served() -> None:
    from openral_sim.policies.lingbot_vla2 import _policy_default_port

    v2 = _policy_default_port("lingbot/model-v2", "franka", "v2", "nf4")
    v1 = _policy_default_port("lingbot/model-v1", "franka", "v1", "nf4")
    # The same model at bf16 beside it: one port for both refused the second run.
    bf16 = _policy_default_port("lingbot/model-v2", "franka", "v2", "none")
    assert len({v2, v1, bf16}) == 3
    assert v2 == _policy_default_port("lingbot/model-v2", "franka", "v2", "nf4")


def test_rldx_port_matches_original_implementation() -> None:
    from openral_sim.policies.rldx import _derive_sidecar_port

    assert (
        _derive_sidecar_port(
            family="rldx",
            model="rlwrld/rldx-1",
            embodiment_tag="franka",
            quantization="nf4",
            layout="default",
        )
        == 22613
    )


def test_shared_helper_is_deterministic_and_in_range() -> None:
    a = sidecar_port_for_key("some-identity", port_min=20_000, port_max=40_000)
    b = sidecar_port_for_key("some-identity", port_min=20_000, port_max=40_000)
    assert a == b
    assert 20_000 <= a < 40_000


def test_shared_helper_algorithm_changes_the_port() -> None:
    """``rldx`` relies on the ``algorithm`` override to keep its SHA-1 ports."""
    sha256_port = sidecar_port_for_key("x", algorithm="sha256")
    sha1_port = sidecar_port_for_key("x", algorithm="sha1")
    assert sha256_port != sha1_port


# ``default_expandable_segments``: the one allocator default, never on Jetson,
# where torch's expandable path crashes on the iGPU's NVML fabric query.


# The real probe, pointed at a captured AGX Orin L4T release file or at a path
# that does not exist (``openral_core.gpu.is_tegra_host`` reads the constant at
# call time for exactly this).
_ORIN_RELEASE = Path(__file__).parent / "fixtures" / "jetson" / "orin_agx" / "nv_tegra_release"


@pytest.fixture
def _not_jetson(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import openral_core.gpu

    monkeypatch.setattr(openral_core.gpu, "TEGRA_RELEASE_PATH", tmp_path / "nv_tegra_release")


@pytest.fixture
def _jetson(monkeypatch: pytest.MonkeyPatch) -> None:
    import openral_core.gpu

    assert _ORIN_RELEASE.is_file(), _ORIN_RELEASE
    monkeypatch.setattr(openral_core.gpu, "TEGRA_RELEASE_PATH", _ORIN_RELEASE)


@pytest.mark.usefixtures("_not_jetson")
def test_default_expandable_segments_sets_this_process(monkeypatch: pytest.MonkeyPatch) -> None:
    from openral_sim._sidecar_common import default_expandable_segments, installed_alloc_conf_var

    var = installed_alloc_conf_var()
    monkeypatch.delenv(var, raising=False)
    default_expandable_segments()
    assert os.environ[var] == "expandable_segments:True"


@pytest.mark.usefixtures("_jetson")
def test_default_expandable_segments_leaves_jetson_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    from openral_sim._sidecar_common import default_expandable_segments, installed_alloc_conf_var

    var = installed_alloc_conf_var()
    monkeypatch.delenv(var, raising=False)
    child: dict[str, str] = {}
    default_expandable_segments()
    default_expandable_segments(child, var="PYTORCH_ALLOC_CONF")
    assert var not in os.environ
    assert child == {}


@pytest.mark.usefixtures("_not_jetson")
def test_default_expandable_segments_targets_a_child_env_and_var() -> None:
    from openral_sim._sidecar_common import default_expandable_segments

    child: dict[str, str] = {}
    default_expandable_segments(child, var="PYTORCH_CUDA_ALLOC_CONF")
    assert child == {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


@pytest.mark.usefixtures("_not_jetson")
def test_default_expandable_segments_keeps_an_operator_value() -> None:
    from openral_sim._sidecar_common import default_expandable_segments

    child = {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"}
    default_expandable_segments(child, var="PYTORCH_ALLOC_CONF")
    assert child == {"PYTORCH_ALLOC_CONF": "max_split_size_mb:128"}


def test_torch_backend_routes_aarch64_to_cu130() -> None:
    # Thor (sm_110) has no kernels in the cu128 wheels; x86_64 stays on the validated cu128.
    assert torch_backend("aarch64") == "cu130"
    assert torch_backend("x86_64") == "cu128"
    assert torch_backend() in {"cu128", "cu130"}


def test_venv_ptxas_finds_both_wheel_layouts_and_prefers_cuda13(tmp_path: Path) -> None:
    # CUDA 13 (`nvidia-cuda-nvcc`) is the only ptxas that targets Jetson Thor
    # (sm_110); the cu12 layout is still honoured for venvs provisioned before it.
    site = tmp_path / "lib" / "python3.12" / "site-packages"
    assert venv_ptxas(tmp_path) is None
    cu12 = site / "nvidia" / "cuda_nvcc" / "bin" / "ptxas"
    cu12.parent.mkdir(parents=True)
    cu12.touch()
    assert venv_ptxas(tmp_path) == cu12
    cu13 = site / "nvidia" / "cu13" / "bin" / "ptxas"
    cu13.parent.mkdir(parents=True)
    cu13.touch()
    assert venv_ptxas(tmp_path) == cu13


def _listener(address: str, port: int = 0) -> socket.socket:
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    try:
        return socket.create_server(
            (address, port), family=family, dualstack_ipv6=family == socket.AF_INET6
        )
    except (OSError, ValueError) as exc:  # no IPv6 on this machine
        pytest.skip(f"cannot listen on {address} here: {exc}")


@pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="reads Linux's socket tables")
@pytest.mark.parametrize(
    "address", ["127.0.0.1", "0.0.0.0", "::", "::ffff:127.0.0.1", "::ffff:0.0.0.0"]
)
def test_the_listening_socket_is_the_one_that_answers_on_loopback(address: str) -> None:
    with closing(_listener(address)) as server:
        port = server.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), timeout=5).close()
        assert listening_socket(port) == str(os.fstat(server.fileno()).st_ino)
    assert listening_socket(port) is None


@pytest.mark.skipif(sys.byteorder != "little", reason="the kernel writes them in host order")
def test_the_addresses_are_written_as_the_kernel_writes_them() -> None:
    """Also where the test above has no IPv6 to listen on."""
    assert _LOOPBACK_BINDS == (
        "0100007F",
        "0000000000000000FFFF00000100007F",
        "00000000",
        "0000000000000000FFFF000000000000",
        "00000000000000000000000000000000",
    )


@pytest.mark.skipif(not Path("/proc/net/tcp").exists(), reason="reads Linux's socket tables")
def test_a_server_with_the_same_port_on_another_address_is_not_taken_for_ours() -> None:
    """RLDX compared the record of the process on 127.0.0.2, and talked to the other one."""
    with closing(_listener("127.0.0.2")) as other:
        port = other.getsockname()[1]
        assert listening_socket(port) is None
        with closing(_listener("127.0.0.1", port)) as ours:
            assert listening_socket(port) == str(os.fstat(ours.fileno()).st_ino)
