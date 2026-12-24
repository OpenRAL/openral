r"""Benchmark runner — loop a ``list[BenchmarkScene]`` and emit a ``RSkillEvalResult``.

A benchmark suite is a bare ``list[BenchmarkScene]`` on disk
(``benchmarks/<suite_id>.yaml``) and in memory; the suite id is the
filename stem. The runner is the **only** way to produce a
``rskills/<vla>/eval/<suite_id>.json`` with ``reproduced_locally=true``;
hand-edited JSONs remain valid but carry ``reproduced_locally=false`` and
a ``reproduction_cli`` pointing back at ``openral benchmark run``.

The runner is intentionally a thin layer over ``SimRunner``:

* For every (``scene``, ``seed``) tuple in
  ``scenes × range(seed, seed + n_episodes)``, build a one-episode
  ``SimEnvironment`` and drive it with a fresh ``SimRunner``
  (sim and hardware share the same
  ``InferenceRunner`` Protocol). Each ``BenchmarkScene``
  carries its own ``robot_id``, ``task``, ``n_episodes``, ``seed``, and
  paper provenance (suite-level invariants — uniformity of robot_id /
  n_episodes / seed / metadata, unique task ids, non-empty — are
  validated by ``openral_core.raise_on_invalid_suite``).
* Aggregate per-task success rates + the overall average into a
  ``RSkillEvalResult``. The numbers are computed inside
  ``_aggregate_results`` so callers (CLI + tests) share the same
  rolled-up shape.

Example::

    from pathlib import Path
    from openral_core import VLASpec, load_benchmark_suite, raise_on_invalid_suite
    from openral_sim.benchmark import run_benchmark

    path = Path("benchmarks/libero_spatial.yaml")
    scenes = load_benchmark_suite(str(path))
    suite_id = path.stem  # "libero_spatial"
    raise_on_invalid_suite(scenes, suite_id=suite_id)
    vla = VLASpec(id="smolvla", weights_uri="rskills/smolvla-libero")
    result, episodes = run_benchmark(scenes, suite_id=suite_id, vla=vla)
    print(result.results["avg_success_rate"])
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from openral_core import (
        BenchmarkScene,
        RSkillEvalResult,
        RSkillManifest,
        VLASpec,
    )

    from openral_sim.rollout import EpisodeResult


_log = structlog.get_logger(__name__)


def _task_matches(task_id: str, scene_id: str, declared: list[str]) -> bool:
    """Whether ``task_id`` / ``scene_id`` is covered by a ``declared`` entry.

    An entry matches as an exact task id, a ``"<scene>/<...>"`` family prefix
    (so ``"libero_spatial"`` covers ``"libero_spatial/0".."/9"``), or the bare
    ``scene.id``.
    """
    for entry in declared:
        e = entry.rstrip("/")
        if task_id == e or task_id.startswith(f"{e}/") or scene_id == e:
            return True
    return False


def check_benchmark_task_compatibility(
    manifest: RSkillManifest,
    *,
    task_id: str,
    scene_id: str,
) -> None:
    """Gate a benchmark scene's task against the rSkill's ``evaluated_tasks``.

    Complements the embodiment/sensor gate (``rSkill.check_compatibility``) with
    the missing *task-data* axis: a checkpoint trained for one task (e.g.
    LiftCube) must not be silently run on a different benchmark task (PickCube),
    where it produces a sensible-looking rollout that can never satisfy success.

    Args:
        manifest: The rSkill manifest being dispatched.
        task_id: The benchmark scene's ``task.id`` (e.g. ``maniskill3/PickCube-v1``).
        scene_id: The benchmark scene's ``scene.id`` (e.g. ``maniskill3``).

    Raises:
        ROSCapabilityMismatch: ``manifest.evaluated_tasks`` is non-empty and
            none of its entries cover ``task_id`` / ``scene_id``.
    """
    declared = manifest.evaluated_tasks
    if not declared:
        _log.warning(
            "rskill_task_compat_undeclared",
            skill=manifest.name,
            task=task_id,
            scene=scene_id,
        )
        return
    if _task_matches(task_id, scene_id, declared):
        _log.info("rskill_task_compat_ok", skill=manifest.name, task=task_id, declared=declared)
        return
    from openral_core.exceptions import ROSCapabilityMismatch

    raise ROSCapabilityMismatch(
        f"rSkill {manifest.name!r} declares evaluated_tasks={declared}, which do "
        f"not cover this benchmark's task {task_id!r} (scene {scene_id!r}). The "
        "checkpoint was trained/validated for a different task; running it here "
        "yields a plausible-looking rollout that cannot succeed. Pair the scene "
        "with a task-matched rSkill, or add the task to the manifest's "
        "evaluated_tasks if the checkpoint genuinely covers it."
    )


def _manifest_for_filter(vla: VLASpec) -> RSkillManifest | None:
    """Load the rSkill manifest used for suite auto-filtering, or ``None``.

    Mirrors the gate guard in ``run_benchmark_scene``: the built-in mock
    policies and raw ``hf://`` URIs have no local manifest, so they are
    unfilterable and the suite runner keeps every scene (permissive).
    """
    from openral_sim.factory import _MOCK_POLICY_IDS
    from openral_sim.sim_runner import _MOCK_PLACEHOLDER_URI

    is_mock = vla.id in _MOCK_POLICY_IDS and vla.weights_uri == _MOCK_PLACEHOLDER_URI
    if is_mock or vla.weights_uri.startswith("hf://"):
        return None
    from openral_rskill.loader import load_rskill_manifest

    return load_rskill_manifest(vla.weights_uri)


def filter_scenes_for_skill(
    scenes: list[BenchmarkScene],
    manifest: RSkillManifest | None,
) -> tuple[list[BenchmarkScene], list[BenchmarkScene]]:
    """Partition suite scenes by the rSkill's declared ``evaluated_tasks``.

    The suite analogue of ``check_benchmark_task_compatibility``: instead of
    raising on a single mismatched scene, a suite run keeps the scenes the
    rSkill is trained for and skips the rest (the caller logs the skips and
    raises only when *nothing* matches). Delivers "run my rSkill against
    everything it supports" in one command, and closes the task-compatibility
    gate's suite-path gap — the suite path never called the gate, so a
    mismatched task ran and silently scored 0.

    Args:
        scenes: The suite's scenes (pre-validated by ``raise_on_invalid_suite``).
        manifest: The rSkill manifest, or ``None`` for unfilterable skills
            (mock / ``hf://``). ``None`` or an empty ``evaluated_tasks`` is
            permissive — every scene is kept (mirrors the single-scene gate's
            legacy branch).

    Returns:
        ``(kept, skipped)``. ``kept`` preserves input order; together they
        partition ``scenes``.
    """
    declared = list(manifest.evaluated_tasks) if manifest is not None else []
    if not declared:
        return list(scenes), []
    kept: list[BenchmarkScene] = []
    skipped: list[BenchmarkScene] = []
    for scene in scenes:
        if _task_matches(scene.task.id, scene.scene.id, declared):
            kept.append(scene)
        else:
            skipped.append(scene)
    return kept, skipped


def release_episode_frames(episode: EpisodeResult) -> None:
    """Drop an episode's image buffers once its video is written.

    ``run_benchmark`` keeps every ``EpisodeResult`` for the eval JSON, so any frame
    left on one is held for the whole suite: the world ``frames`` and the policy-input
    ``vla_input_frames`` (a 3-camera policy records ~4 GB of these per 900-step
    episode). Grades, actions and joint traces stay.

    Example:
        >>> import numpy as np
        >>> from openral_sim.rollout import EpisodeResult
        >>> img = np.zeros((2, 2, 3), np.uint8)
        >>> ep = EpisodeResult(frames=[img], vla_input_frames=[img], frame_grades=[None])
        >>> release_episode_frames(ep)
        >>> (len(ep.frames), len(ep.vla_input_frames), len(ep.frame_grades))
        (0, 0, 1)
    """
    episode.frames.clear()
    episode.vla_input_frames.clear()


def run_benchmark(
    scenes: list[BenchmarkScene],
    *,
    suite_id: str,
    vla: VLASpec,
    device: str | None = None,
    save_dir: str | None = None,
    video_dir: str | None = None,
) -> tuple[RSkillEvalResult, list[EpisodeResult]]:
    """Run a benchmark suite end-to-end against one rSkill.

    A benchmark suite is a bare ``list[BenchmarkScene]`` plus a
    ``suite_id`` (typically ``Path("benchmarks/<id>.yaml").stem``). Callers
    that load from disk should use ``openral_core.load_benchmark_suite``
    and ``openral_core.raise_on_invalid_suite`` before calling this
    function; the runner does not re-validate suite invariants.

    Args:
        scenes: The list of ``BenchmarkScene``s to evaluate. Each
            entry carries its own scene, task, robot, episode count, and
            seed offset. Suite-level invariants (uniformity of robot_id /
            n_episodes / seed / metadata, unique task ids, non-empty) are
            assumed pre-validated.
        suite_id: Stable suite identifier (the YAML filename stem). Used
            in log lines and embedded into ``reproduction_cli``.
        vla: The single free axis — which rSkill to evaluate. Its
            ``weights_uri`` must be a bare rSkill reference (name, path, or
            HF repo ID); the strict runner rejects raw ``hf://`` URIs.
        device: Optional torch device override applied to every rollout
            (``"cpu"``, ``"cuda:0"``, ``"mps"``, ``"auto"``). ``None``
            keeps the manifest's preferred device.
        save_dir: Optional directory written to each ``SimEnvironment``
            for adapter-side artefacts (videos, traces). Unrelated to where
            the final ``RSkillEvalResult`` JSON lives — that path is
            chosen by the caller (see ``default_output_path``).
        video_dir: When set, record per-step world frames and write one MP4
            per episode into this directory via
            ``openral_sim._website_video.write_world_videos``
            (named ``<task>[_seed<n>]_<rskill>_<success|fail>.mp4`` plus a
            merged ``videos.json``). Frames are written and freed after each
            episode so multi-hundred-episode suites don't accumulate
            gigabytes of RGB in memory. ``None`` disables frame capture.

    Returns:
        A pair ``(result, episodes)`` where ``result`` is a validated
        ``RSkillEvalResult`` ready to be written to
        ``rskills/<vla>/eval/<suite_id>.json`` and ``episodes`` is the
        flat per-(task, seed) list of ``EpisodeResult`` objects for
        callers that want fine-grained data (e.g. unit tests asserting on
        latency).

    Raises:
        openral_core.exceptions.ROSConfigError: Any error propagated
            from ``SimRunner`` — typically a missing rSkill
            manifest, an incompatible robot, or an unresolvable rSkill
            reference. The runner does not catch them; the whole suite
            fails so partial JSONs never reach disk.
    """
    from openral_core import SimEnvironment

    from openral_sim.registry import SCENES
    from openral_sim.sim_runner import SimRunner

    # Suite auto-filter: keep only the tasks the rSkill declares it
    # was trained/validated for, skip the rest with a logged summary. Unlike
    # run_benchmark_scene the suite path never gated tasks, so a task-mismatched
    # but same-embodiment rSkill used to run and silently score 0; now it is
    # skipped. Undeclared / mock / hf:// skills are unfilterable (keep all).
    manifest = _manifest_for_filter(vla)
    declared = list(manifest.evaluated_tasks) if manifest is not None else []
    kept, skipped = filter_scenes_for_skill(scenes, manifest)
    if skipped:
        _log.info(
            "benchmark_suite_task_filter",
            suite=suite_id,
            skill=vla.id,
            ran=len(kept),
            skipped=len(skipped),
            skipped_tasks=[s.task.id for s in skipped],
            declared=declared,
        )
    if not kept:
        from openral_core.exceptions import ROSCapabilityMismatch

        raise ROSCapabilityMismatch(
            f"rSkill {vla.id!r} declares evaluated_tasks={declared}, which match none "
            f"of the {len(scenes)} task(s) in suite {suite_id!r} "
            f"(e.g. {[s.task.id for s in scenes][:3]}). Nothing to run — pair the suite "
            "with an rSkill trained for its tasks."
        )
    scenes = kept

    # Suite invariants (see openral_core.raise_on_invalid_suite) guarantee
    # every BenchmarkScene shares robot_id / n_episodes / seed / metadata.
    # Read from scenes[0] for the seed sweep; pull per-scene robot_id /
    # task / max_steps from each scene inside the loop.
    first = scenes[0]
    seeds = list(range(first.seed, first.seed + first.n_episodes))

    per_task: dict[str, list[bool]] = {}
    all_episodes: list[EpisodeResult] = []

    for scene in scenes:
        task_id = scene.task.id
        # SCENES.resolve_robot is the shared binding rule (refuses a robot the
        # scene can't build). BenchmarkScene._require_task_eval_fields asserts
        # task.max_steps is set; re-narrow for mypy.
        robot_id = SCENES.resolve_robot(scene.scene.id, scene.robot_id)
        max_steps = scene.task.max_steps
        assert max_steps is not None
        per_task[task_id] = []
        for seed in seeds:
            vla_for_episode = vla.model_copy(update={"device": device}) if device else vla
            env_cfg = SimEnvironment(
                robot_id=robot_id,
                scene=scene.scene,
                task=scene.task,
                vla=vla_for_episode,
                base_pose=scene.base_pose,
                seed=seed,
                n_episodes=1,
                save_dir=save_dir,
                record_video=video_dir is not None,
                robot_unit=scene.robot_unit,
            )
            runner = SimRunner(env_cfg, view=False, strict_view=False)
            try:
                runner.activate()
                runner.run(max_ticks=max_steps + 1)
                episodes = runner.episode_results
            finally:
                runner.deactivate()
            episode = episodes[0]
            episode.metadata.update(task_id=task_id, seed=seed)
            if video_dir is not None:
                from openral_sim._website_video import write_world_videos

                # Suffix the seed so multi-episode sweeps of one task don't
                # overwrite each other's <task>_<rskill>_<outcome>.mp4.
                video_slug = task_id if len(seeds) == 1 else f"{task_id}_seed{seed}"
                from openral_sim.cli import _scene_control_rate_hz

                write_world_videos(
                    [episode],
                    Path(video_dir),
                    scene=video_slug,
                    rskill=Path(str(vla.weights_uri)).name,
                    section="benchmark",
                    fps=round(_scene_control_rate_hz(env_cfg)),
                )
                release_episode_frames(episode)
            per_task[task_id].append(episode.success)
            all_episodes.append(episode)
            _log.info(
                "benchmark_episode_done",
                benchmark=suite_id,
                task=task_id,
                seed=seed,
                success=episode.success,
                steps=episode.steps,
            )

    result = _aggregate_results(
        scenes,
        suite_id=suite_id,
        vla=vla,
        per_task=per_task,
        episodes=all_episodes,
    )
    return result, all_episodes


def _aggregate_results(
    scenes: list[BenchmarkScene],
    *,
    suite_id: str,
    vla: VLASpec,
    per_task: dict[str, list[bool]],
    episodes: list[EpisodeResult],
) -> RSkillEvalResult:
    """Roll up per-task booleans into a ``RSkillEvalResult``.

    Pulled out of ``run_benchmark`` so the same aggregation shape is
    exercised by unit tests that build synthetic per-task lists without
    paying for a full rollout.

    Paper-comparison display strings (``display_name``,
    ``simulator``) and the optional arxiv URL all flow from the per-scene
    ``BenchmarkMetadata`` block (suite-uniform by invariant). The
    ``RSkillEvalBenchmark.name`` falls back to ``suite_id`` and
    ``RSkillEvalBenchmark.simulator`` falls back to ``scenes[0].scene.id``
    when the optional metadata fields are not set; the arxiv URL is
    auto-derived from the paper field when the URL contains
    ``arxiv.org/`` (mirrors ``_aggregate_scene_results``).
    """
    from openral_core import (
        RSkillEvalBenchmark,
        RSkillEvalResult,
        RSkillEvalSource,
    )
    from openral_observability.propagation import current_trace_id

    per_task_rate = {tid: (sum(r) / len(r) if r else 0.0) for tid, r in per_task.items()}
    avg = (sum(per_task_rate.values()) / len(per_task_rate)) if per_task_rate else 0.0

    # Suite invariants (see openral_core.raise_on_invalid_suite): every
    # scene shares robot_id / n_episodes / seed / metadata. Read the
    # representative scene from scenes[0]; for ``max_steps`` take the
    # per-task maximum so the suite-level protocol summary describes the
    # worst-case bound rather than being biased by which task happens to
    # be ``scenes[0]`` (matches the pre-Task-10 behaviour where
    # ``protocol.max_steps`` carried the suite-wide ceiling).
    first = scenes[0]
    robot_id = first.robot_id
    success_key = first.task.success_key
    assert robot_id is not None  # raise_on_invalid_suite rejects None
    assert success_key is not None  # BenchmarkScene validator rejects None
    # BenchmarkScene._require_task_eval_fields guarantees task.max_steps
    # is non-None on every scene; the generator expression below is safe.
    max_steps = max(scene.task.max_steps for scene in scenes if scene.task.max_steps is not None)
    seeds = list(range(first.seed, first.seed + first.n_episodes))

    results: dict[str, object] = {
        **{f"{tid}_success_rate": rate for tid, rate in per_task_rate.items()},
        "avg_success_rate": avg,
        "n_tasks": len(scenes),
        "n_episodes_per_task": first.n_episodes,
        "n_episodes_total": sum(len(r) for r in per_task.values()),
    }
    if episodes:
        latencies = [e.mean_step_latency_ms for e in episodes if e.mean_step_latency_ms is not None]
        if latencies:
            results["mean_step_latency_ms_avg"] = sum(latencies) / len(latencies)
        # Diffusion Policy on PushT reports per-rollout max coverage (the
        # closest the T-block got to its goal pose) and averages across
        # seeds — ``avg_success_rate`` on this scene is a different
        # metric from the paper. Emit both so the eval JSON is directly
        # comparable. The reward signal on gym_pusht *is* the coverage
        # IoU at each step (see ``EpisodeResult.max_step_reward`` and the
        # diffusion-pusht eval JSON's protocol notes).
        if first.scene.id == "pusht":
            results["mean_coverage_iou"] = sum(e.max_step_reward for e in episodes) / len(episodes)

    # Per-scene metadata is the single source of truth. ``paper``
    # is the canonical per-scene provenance (required by
    # ``BenchmarkMetadata``); the arxiv URL is auto-derived from it
    # when the URL contains ``arxiv.org/`` — matches the per-scene
    # ``_aggregate_scene_results`` and means a suite eval JSON has
    # the same ``source.arxiv`` policy as a single-scene eval JSON.
    paper = first.metadata.paper
    arxiv = paper if "arxiv.org/" in paper else None

    return RSkillEvalResult(
        schema_version="0.1",
        source=RSkillEvalSource(
            paper=paper or "n/a",
            arxiv=arxiv,
            model_variant=vla.id,
            evaluated_by="OpenRAL:openral benchmark run",
            reproduced_locally=True,
            reproduction_cli=(
                f"openral benchmark run --suite {suite_id} --rskill {vla.weights_uri}"
            ),
            status="reproduced",
        ),
        benchmark=RSkillEvalBenchmark(
            name=first.metadata.display_name or suite_id,
            protocol=(
                f"{first.n_episodes} episodes per task, "
                f"success_key={success_key}, "
                f"max_steps={max_steps}"
            ),
            robot=robot_id,
            simulator=first.metadata.simulator or first.scene.id,
        ),
        eval_config={
            "n_episodes": first.n_episodes,
            "seeds": seeds,
            "success_key": success_key,
            "max_steps": max_steps,
            "vla_id": vla.id,
            "weights_uri": vla.weights_uri,
        },
        results=results,
        trace_id=current_trace_id(),
        grade_counts=grade_counts(episodes),
    )


def run_benchmark_scene(
    scene: BenchmarkScene,
    vla: VLASpec,
    *,
    device: str | None = None,
    save_dir: str | None = None,
    config_path: str | None = None,
    view: bool | None = None,
    record_video: bool = False,
) -> tuple[RSkillEvalResult, list[EpisodeResult]]:
    """Run a ``BenchmarkScene`` end-to-end against one rSkill.

    Single-scene counterpart of ``run_benchmark`` — the rollout loop
    that backs ``openral benchmark scene`` (sibling of ``openral benchmark
    run --suite``). Iterates ``range(scene.seed, scene.seed + scene.n_episodes)``
    against the one ``(scene, task)`` pair carried by the
    ``BenchmarkScene`` and emits the same ``RSkillEvalResult``
    JSON shape so paper-comparison reports stay uniform.

    Args:
        scene: The published-protocol benchmark scene — exactly one task
            and a scalar ``seed`` (the seed list is derived as
            ``[seed, seed+1, …, seed+n_episodes-1]``).
        vla: The single free axis — which rSkill to evaluate. ``weights_uri``
            must be a bare rSkill reference; the strict runner rejects
            raw ``hf://`` URIs.
        device: Optional torch device override applied to every rollout.
        save_dir: Optional directory written to each ``SimEnvironment``
            for adapter-side artefacts (videos, traces).
        config_path: Optional path to the BenchmarkScene YAML this scene
            was loaded from — embedded into ``RSkillEvalSource.reproduction_cli``
            so reviewers can re-run the exact eval from disk.
        record_video: When True, capture per-step world frames into each
            ``EpisodeResult.frames`` so callers can write clean
            website MP4s (``openral benchmark scene --save-video``). Off by
            default — eval/CI runs stay allocation-light.
        view: Tri-state viewer flag, identical in meaning to ``openral sim
            run --view/--no-view``. ``None`` (default) keeps the headless
            behaviour benchmark rollouts have always had — eval artefacts
            and CI/deploy runs are unaffected. ``True`` opens a passive
            ``mujoco.viewer`` window per episode and streams the rollout
            (strict — raises on a missing display); ``False`` forces
            offscreen. Resolved through ``openral_sim.cli._resolve_view``
            so the ``MUJOCO_GL`` / ``DISPLAY`` semantics match ``sim run``.

    Returns:
        A pair ``(result, episodes)`` where ``result`` is a validated
        ``RSkillEvalResult`` ready to be written to
        ``rskills/<vla>/eval/scene_<scene_id>.json``.

    Raises:
        openral_core.exceptions.ROSConfigError: When ``scene.robot_id`` is
            not a robot the scene can instantiate (or is ``None`` on a
            free-axis scene — ``SCENES.resolve_robot``), or for any error
            propagated from ``SimRunner``.
    """
    from openral_core import SimEnvironment

    from openral_sim.registry import SCENES
    from openral_sim.sim_runner import SimRunner

    # The one robot-binding rule (shared with `sim run` / `deploy sim` / the
    # sim HAL): a robot the scene cannot instantiate is refused, a fixed scene
    # supplies its default. Rebind so the eval record names the robot run.
    scene = scene.model_copy(
        update={"robot_id": SCENES.resolve_robot(scene.scene.id, scene.robot_id)}
    )
    # BenchmarkScene._require_task_eval_fields guarantees these are set,
    # but mypy --strict still needs the local narrowing.
    success_key = scene.task.success_key
    max_steps = scene.task.max_steps
    assert success_key is not None
    assert max_steps is not None

    # Task-data gate: refuse a checkpoint trained for a different
    # task than this benchmark evaluates (e.g. a LiftCube policy on PickCube).
    # Fail fast — before the rollout. Skipped for the built-in mock policies
    # (no manifest) and hf:// URIs (rejected by the sim runner anyway).
    # Permissive when the manifest declares no evaluated_tasks (legacy rSkills
    # warn, don't break).
    from openral_sim.factory import _MOCK_POLICY_IDS
    from openral_sim.sim_runner import _MOCK_PLACEHOLDER_URI

    is_mock = vla.id in _MOCK_POLICY_IDS and vla.weights_uri == _MOCK_PLACEHOLDER_URI
    if not is_mock and not vla.weights_uri.startswith("hf://"):
        from openral_rskill.loader import load_rskill_manifest

        check_benchmark_task_compatibility(
            load_rskill_manifest(vla.weights_uri),
            task_id=scene.task.id,
            scene_id=scene.scene.id,
        )

    # Default (``view is None``) preserves the headless behaviour benchmark
    # rollouts have always had — eval artefacts and CI/deploy runs must be
    # unaffected. Only an explicit ``--view``/``--no-view`` engages the
    # shared ``sim run`` resolver (display/MUJOCO_GL handling, strict mode).
    if view is None:
        view_flag, strict_view = False, False
    else:
        from openral_sim.cli import _resolve_view

        view_flag, strict_view = _resolve_view(view)

    seeds = list(range(scene.seed, scene.seed + scene.n_episodes))
    successes: list[bool] = []
    all_episodes: list[EpisodeResult] = []

    for seed in seeds:
        vla_for_episode = vla.model_copy(update={"device": device}) if device else vla
        env_cfg = SimEnvironment(
            robot_id=scene.robot_id,
            scene=scene.scene,
            task=scene.task,
            vla=vla_for_episode,
            base_pose=scene.base_pose,
            seed=seed,
            n_episodes=1,
            save_dir=save_dir,
            record_video=record_video,
            robot_unit=scene.robot_unit,
        )
        runner = SimRunner(env_cfg, view=view_flag, strict_view=strict_view)
        try:
            runner.activate()
            runner.run(max_ticks=max_steps + 1)
            episodes = runner.episode_results
        finally:
            runner.deactivate()
        episode = episodes[0]
        successes.append(episode.success)
        all_episodes.append(episode)
        _log.info(
            "benchmark_scene_episode_done",
            scene=scene.scene.id,
            task=scene.task.id,
            seed=seed,
            success=episode.success,
            steps=episode.steps,
        )

    result = _aggregate_scene_results(scene, vla, successes, all_episodes, config_path)
    return result, all_episodes


def _aggregate_scene_results(
    scene: BenchmarkScene,
    vla: VLASpec,
    successes: list[bool],
    episodes: list[EpisodeResult],
    config_path: str | None,
) -> RSkillEvalResult:
    """Roll up a per-episode list into a ``RSkillEvalResult``.

    Single-scene counterpart of ``_aggregate_results``. Shares the
    output schema so ``openral benchmark report`` does not need to
    distinguish ``run --suite`` JSONs from ``scene --config`` JSONs.
    """
    from openral_core import (
        RSkillEvalBenchmark,
        RSkillEvalResult,
        RSkillEvalSource,
    )
    from openral_observability.propagation import current_trace_id

    # BenchmarkScene-level invariants asserted in run_benchmark_scene().
    assert scene.robot_id is not None
    success_key = scene.task.success_key
    max_steps = scene.task.max_steps
    assert success_key is not None
    assert max_steps is not None

    task_id = scene.task.id
    per_task_rate = (sum(successes) / len(successes)) if successes else 0.0
    seeds = list(range(scene.seed, scene.seed + scene.n_episodes))

    results: dict[str, object] = {
        f"{task_id}_success_rate": per_task_rate,
        "avg_success_rate": per_task_rate,
        "n_tasks": 1,
        "n_episodes_per_task": scene.n_episodes,
        "n_episodes_total": len(successes),
    }
    if episodes:
        latencies = [e.mean_step_latency_ms for e in episodes if e.mean_step_latency_ms is not None]
        if latencies:
            results["mean_step_latency_ms_avg"] = sum(latencies) / len(latencies)
        # PushT special-case — same handling as ``_aggregate_results``,
        # since the same scene id can ship as either a SuiteSpec or a
        # BenchmarkScene.
        if scene.scene.id == "pusht":
            results["mean_coverage_iou"] = sum(e.max_step_reward for e in episodes) / len(episodes)

    # Surface the arxiv URL separately when the paper field happens to be
    # one — keeps the eval JSON forward-compatible with rSkill catalogue
    # filters that index on arxiv id.
    paper = scene.metadata.paper
    arxiv = paper if "arxiv.org/" in paper else None

    config_ref = (
        config_path if config_path is not None else f"scenes/benchmark/{scene.scene.id}.yaml"
    )

    return RSkillEvalResult(
        schema_version="0.1",
        source=RSkillEvalSource(
            paper=paper,
            arxiv=arxiv,
            model_variant=vla.id,
            evaluated_by="OpenRAL:openral benchmark scene",
            reproduced_locally=True,
            reproduction_cli=(
                f"openral benchmark scene --config {config_ref} --rskill {vla.weights_uri}"
            ),
            status="reproduced",
        ),
        benchmark=RSkillEvalBenchmark(
            name=scene.scene.id,
            protocol=(
                f"{scene.n_episodes} episodes, seed={scene.seed}, "
                f"success_key={success_key}, max_steps={max_steps}"
            ),
            robot=scene.robot_id,
            simulator=scene.scene.id,
        ),
        eval_config={
            "n_episodes": scene.n_episodes,
            "seeds": seeds,
            "success_key": success_key,
            "max_steps": max_steps,
            "vla_id": vla.id,
            "weights_uri": vla.weights_uri,
        },
        results=results,
        trace_id=current_trace_id(),
        grade_counts=grade_counts(episodes),
    )


def grade_counts(episodes: list[EpisodeResult]) -> dict[str, int] | None:
    """Episodes per final ``placement_grade``; ``None`` when no episode was graded.

    Example:
        >>> from openral_sim.rollout import EpisodeResult
        >>> grade_counts([EpisodeResult(final_info={"placement_grade": g}) for g in "aab"])
        {'a': 2, 'b': 1}
        >>> grade_counts([EpisodeResult()]) is None
        True
    """
    from collections import Counter

    counts = Counter(
        g for e in episodes if isinstance(g := e.final_info.get("placement_grade"), str)
    )
    return dict(counts) or None


def episode_records(episodes: list[EpisodeResult]) -> list[dict[str, object]]:
    """One JSON-ready record per episode: task, seed, outcome and its last step's ``info``.

    ``final_info`` carries a graded scene's ``placement_grade`` / ``placement_score`` and
    whatever else the scene reports (``lifted``, ``placement_overlap``, ...).

    Example:
        >>> from openral_sim.rollout import EpisodeResult
        >>> r = EpisodeResult(metadata={"task_id": "t", "seed": 1}, final_info={"lifted": True})
        >>> episode_records([r])[0]["lifted"]
        True
    """
    return [
        {
            "task_id": e.metadata.get("task_id"),
            "seed": e.metadata.get("seed"),
            "success": e.success,
            "steps": e.steps,
            "total_reward": e.total_reward,
            **e.final_info,
        }
        for e in episodes
    ]


def default_output_path(weights_uri: str, benchmark_id: str) -> str:
    """Compute the canonical eval-JSON path from a bare rSkill reference.

    A weights ref like ``rskills/smolvla-libero`` resolves to
    ``rskills/smolvla-libero/eval/<benchmark_id>.json``. The caller is
    responsible for ``mkdir -p`` of the parent directory and for actually
    writing the JSON (typically via ``RSkillEvalResult.model_dump_json``).

    Args:
        weights_uri: The bare rSkill reference from ``VLASpec.weights_uri``.
        benchmark_id: The benchmark suite id (the YAML filename stem) — used
            as the JSON filename stem so re-running the same suite
            overwrites the same eval JSON.

    Returns:
        A relative path string in the form ``<skill_dir>/eval/<id>.json``.

    Raises:
        ValueError: If ``weights_uri`` starts with ``hf://`` (cannot write
            to the HF Hub; only locally-resolvable rSkills are writable).
    """
    if weights_uri.startswith("hf://"):
        raise ValueError(
            f"default_output_path expects a bare rSkill ref (e.g. rskills/<name>); "
            f"got {weights_uri!r}. The benchmark runner only writes JSONs for "
            "locally-resolvable rSkills."
        )
    return f"{weights_uri}/eval/{benchmark_id}.json"


# ── rskill.yaml writeback ─────────────────────────────────────────────────────

# Top-level `benchmarks:` key at column 0. We match it on its own line, then
# replace everything up to (but not including) the next top-level key. This
# is intentionally a *surgical* edit so the comments + ordering of every
# other field in rskill.yaml are preserved verbatim — yaml.safe_dump would
# round-trip the data but drop every comment and reorder keys.
_BENCHMARKS_BLOCK_RE = re.compile(
    r"^benchmarks:[^\n]*\n(?:[ \t][^\n]*\n)*",
    re.MULTILINE,
)


def update_rskill_benchmarks(
    skill_dir: str | Path,
    benchmark_id: str,
    score: float,
) -> Path:
    """Persist a benchmark headline rate back into a skill's ``rskill.yaml``.

    The benchmark runner is the only canonical producer of the headline
    rates that land in ``RSkillManifest.benchmarks``; this helper closes
    the loop so ``openral benchmark run`` finalisation actually updates the
    manifest field that downstream tools (``openral benchmark report``,
    skill_catalog, the hosted dashboard) read from.

    The on-disk edit is a *surgical* replacement of the top-level
    ``benchmarks:`` block — every other line in ``rskill.yaml`` (comments,
    ordering, blank lines) is left untouched. The merged manifest is then
    re-validated through ``RSkillManifest``, and ``benchmark_id`` is checked
    against the checkout's benchmark ids
    (``openral_rskill.loader.known_benchmark_ids``), so an unknown id or an
    out-of-range ``score`` fails loud before the bytes hit disk.

    Args:
        skill_dir: Path to the skill directory (the parent of
            ``rskill.yaml``). Accepts either ``Path`` or string forms.
        benchmark_id: The benchmark suite id (the YAML filename stem) whose
            headline rate to record. MUST be a ``benchmarks/*.yaml`` or
            ``scenes/benchmark/*.yaml`` stem of the checkout.
        score: Headline success rate in ``[0.0, 1.0]``. Typically the
            ``avg_success_rate`` from ``RSkillEvalResult.results``.

    Returns:
        The ``pathlib.Path`` of the ``rskill.yaml`` that was written.

    Raises:
        FileNotFoundError: If ``<skill_dir>/rskill.yaml`` does not exist.
        openral_core.exceptions.ROSConfigError: If the merged manifest
            fails ``RSkillManifest`` validation (unknown
            ``benchmark_id``, score out of range, malformed YAML).
    """
    import yaml
    from openral_core import RSkillManifest
    from openral_core.exceptions import ROSConfigError
    from openral_rskill.loader import known_benchmark_ids

    known = known_benchmark_ids()
    if known is not None and benchmark_id not in known:
        raise ROSConfigError(
            f"refusing to record benchmark {benchmark_id!r}: not a benchmarks/*.yaml "
            f"or scenes/benchmark/*.yaml id of this checkout (known: {sorted(known)})"
        )

    skill_path = Path(skill_dir)
    manifest_path = skill_path / "rskill.yaml"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"rskill.yaml not found at {manifest_path}; cannot update benchmarks."
        )

    text = manifest_path.read_text()
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ROSConfigError(f"{manifest_path} did not parse to a mapping")

    benchmarks = dict(raw.get("benchmarks") or {})
    benchmarks[benchmark_id] = float(score)
    raw["benchmarks"] = benchmarks

    # Re-validate — raises a pydantic ValidationError (wrapped) if the
    # benchmark_id is malformed or the score is out of range. We
    # deliberately validate *before* writing so a bad call does not
    # corrupt the manifest.
    try:
        RSkillManifest.model_validate(raw)
    except Exception as exc:  # pragma: no cover — surfaced as ROSConfigError
        raise ROSConfigError(
            f"refusing to write {manifest_path}: merged manifest failed validation: {exc}"
        ) from exc

    # Render the new benchmarks block. Sort keys so re-running with the
    # same benchmark on different days yields a stable diff.
    if benchmarks:
        rendered_lines = ["benchmarks:\n"]
        for key in sorted(benchmarks):
            rendered_lines.append(f"  {key}: {float(benchmarks[key])}\n")
        rendered = "".join(rendered_lines)
    else:  # pragma: no cover — unreachable, we just added a key
        rendered = "benchmarks: {}\n"

    match = _BENCHMARKS_BLOCK_RE.search(text)
    if match is not None:
        new_text = text[: match.start()] + rendered + text[match.end() :]
    else:
        # No `benchmarks:` key in the manifest yet — append a separator + block
        # at the end of the file. This branch is reachable for legacy
        # manifests authored before the field was added.
        sep = "" if text.endswith("\n") else "\n"
        new_text = f"{text}{sep}\n{rendered}"

    manifest_path.write_text(new_text)
    _log.info(
        "rskill_manifest_benchmarks_updated",
        manifest=str(manifest_path),
        benchmark=benchmark_id,
        score=float(score),
    )
    return manifest_path


def update_rskill_benchmarks_from_uri(
    weights_uri: str,
    benchmark_id: str,
    score: float,
) -> Path:
    """Convenience wrapper that delegates to ``update_rskill_benchmarks``.

    Callers (the ``openral benchmark run`` finaliser, future
    ``openral benchmark report --update`` paths) can pass the same
    ``VLASpec.weights_uri`` they already hold.

    Raises:
        ValueError: If ``weights_uri`` starts with ``hf://`` (cannot write
            to the HF Hub; only locally-resolvable rSkills have a writable
            manifest).
    """
    if weights_uri.startswith("hf://"):
        raise ValueError(
            f"update_rskill_benchmarks_from_uri expects a bare rSkill ref; "
            f"got {weights_uri!r}. Only locally-resolvable rSkills carry a "
            "writable manifest."
        )
    return update_rskill_benchmarks(weights_uri, benchmark_id, score)
