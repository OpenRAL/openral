"""``tools/_robometer_scorer.Scorer`` refuses a non-NF4 checkpoint with a typed error.

A bf16 (not pre-quantized) ``model.safetensors`` is a bad-weights configuration,
so it raises ``ROSConfigError`` (CLAUDE.md §5), not a bare ``RuntimeError``.
The scorer module flips process-global torch determinism flags on import, so it
is exercised in a child interpreter to keep them out of this test process.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def test_non_prequantized_checkpoint_raises_ros_config_error(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    import torch
    from safetensors.torch import save_file

    save_file(
        {"lm_head.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}, tmp_path / "model.safetensors"
    )
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(_REPO / 'tools')!r})\n"
        "import _robometer_scorer as s\n"
        "from openral_core.exceptions import ROSConfigError\n"
        "try:\n"
        f"    s.Scorer({str(tmp_path)!r}, device='cpu')\n"
        "except ROSConfigError as exc:\n"
        "    print('ROSConfigError:', exc)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=True
    )
    assert "ROSConfigError:" in out.stdout
    assert "is not an NF4 pack" in out.stdout


def test_a_processor_without_its_vocabulary_is_refused(tmp_path: Path) -> None:
    """transformers loads it with special tokens only, so the text of the task is dropped."""
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    import torch
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(4, 4, dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(_REPO / 'tools')!r})\n"
        "import _robometer_scorer as s\n"
        "from openral_core.exceptions import ROSConfigError\n"
        "repo, commit = s._BF16_PROCESSOR_REPO.split('@')\n"
        f"cached = Path({str(tmp_path)!r}, 'hub', 'models--' + repo.replace('/', '--'))\n"
        "folder = cached / 'snapshots' / commit\n"
        "folder.mkdir(parents=True)\n"
        "(folder / 'video_preprocessor_config.json').write_text('{}')\n"
        "try:\n"
        f"    s.Scorer({str(tmp_path)!r}, device='cpu', quantization='none')\n"
        "except ROSConfigError as exc:\n"
        "    print('ROSConfigError:', exc)\n"
    )
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1"}
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        env=env,
    )
    assert "lacks tokenizer.json" in out.stdout


def test_warm_up_loads_the_model_at_configure_not_at_the_first_score(tmp_path: Path) -> None:
    """Spark R219: the lazy load ate ~40 s of the goal. ``warm_up`` loads it, typed errors too."""
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    import torch
    from safetensors.torch import save_file

    save_file(
        {"lm_head.weight": torch.zeros(4, 4, dtype=torch.bfloat16)}, tmp_path / "model.safetensors"
    )
    script = (
        "from openral_runner.backends.reward.robometer_reward import RobometerInProcessReward\n"
        "from openral_core.exceptions import ROSConfigError\n"
        f"m = RobometerInProcessReward(model_id='robometer', weights_source={str(tmp_path)!r},"
        " device='cpu')\n"
        "try:\n"
        "    m.warm_up()\n"
        "except ROSConfigError as exc:\n"
        "    print('ROSConfigError:', exc)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=True
    )
    assert "ROSConfigError:" in out.stdout, out.stderr


def test_full_precision_load_opens_only_the_files_the_check_read(tmp_path: Path) -> None:
    """A stale int8 shard beside the named ones is unchecked, so it must not be loaded."""
    pytest.importorskip("safetensors")
    pytest.importorskip("torch")
    import json

    import torch
    from openral_rskill.quantization_gate import require_pro_for_checkpoint
    from safetensors.torch import save_file

    shards = {"lm_head.weight": "model-00001-of-00002.safetensors", "head": "part-2.safetensors"}
    for key, name in shards.items():
        save_file({key: torch.zeros(2, 2, dtype=torch.bfloat16)}, tmp_path / name)
    save_file(
        {"stale.weight": torch.zeros(2, 2, dtype=torch.int8)}, tmp_path / "model-old.safetensors"
    )
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": shards}))
    require_pro_for_checkpoint(str(tmp_path), what="the scorer")  # the named files are bf16

    def read_state() -> str:
        script = (
            "import sys\n"
            f"sys.path.insert(0, {str(_REPO / 'tools')!r})\n"
            "import _robometer_scorer as s\n"
            "from openral_core.exceptions import ROSConfigError\n"
            "try:\n"
            f"    print('KEYS', sorted(s._full_precision_state({str(tmp_path)!r}, 'cpu')))\n"
            "except ROSConfigError as exc:\n"
            "    print('ROSConfigError:', exc)\n"
        )
        return subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=True
        ).stdout

    assert "KEYS ['head', 'lm_head.weight']" in read_state()

    (tmp_path / "part-2.safetensors").unlink()
    assert "lacks part-2.safetensors, which its shard index names" in read_state()
