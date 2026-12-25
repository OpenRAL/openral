"""Our renderers leave another renderer on the same thread its OpenGL context.

A simulator may bind its context once and never again. robosuite 1.4 (LIBERO) does: whatever
this package renders on the env's thread in between must not change its pictures, which come
out wrong with no error. Real MuJoCo, a real SO-100 twin, one process per offscreen backend.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from _renderer_probe import mujoco_renderer_probe_error

pytest.importorskip("mujoco")

_SCRIPT = """
import logging, math, os, sys
import mujoco, numpy as np
from mujoco.rendering.classic.gl_context import GLContext
from openral_core import RobotDescription
from openral_hal import build_hal

class BoundOnce:
    '''Renders as robosuite 1.4's MjRenderContext does: make_current here, never again.'''
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.context = GLContext(640, 480)
        self.context.make_current()
        self.scene = mujoco.MjvScene(model, maxgeom=1000)
        self.mjr = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.mjr)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.camera)
        if model.ncam:
            self.camera.type, self.camera.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, 0
    def picture(self):
        view = mujoco.MjrRect(0, 0, 256, 192)
        mujoco.mjv_updateScene(self.model, self.data, mujoco.MjvOption(), mujoco.MjvPerturb(),
                               self.camera, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(view, self.scene, self.mjr)
        rgb = np.zeros((192, 256, 3), np.uint8)
        mujoco.mjr_readPixels(rgb, None, view, self.mjr)
        return rgb

class Node:
    '''The bridge's ROS node: a process boundary, so a log and no timer.'''
    def get_logger(self): return logging.getLogger("bridge")
    def create_timer(self, *_): return None

ours, frames = sys.argv[1:]
desc = RobotDescription.from_yaml("robots/so100_follower/robot.yaml")
hal = build_hal(desc, mode="sim")
hal.connect()
model, data = hal.mujoco_handles()
if ours == "twin":  # beside a simulator of its own: another model
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody><light pos="0 0 3"/>
      <geom type="plane" size="1 1 .1" rgba=".2 .8 .3 1"/>
      <geom type="box" size=".2 .1 .3" rgba=".9 .1 .1 1"/></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
theirs = BoundOnce(model, data)
before = theirs.picture()
assert before.std() > 5, f"nothing to see: {before.std()}"

if ours == "twin":
    render = lambda: len(hal.read_images()) > 0
else:  # the bridge renders the simulator's own model
    from openral_hal.sim_sensor_bridge import SimSensorBridge
    bridge = SimSensorBridge(Node(), hal, desc, viewer_enabled=False)
    if ours == "cinecam":
        os.environ.update(OPENRAL_CINECAM_DIR=frames, OPENRAL_CINECAM_SIZE="320x240")
        bridge._setup_cinecam()
        assert (before == theirs.picture()).all(), "the cinecam's setup changed their picture"
        def render():
            bridge._render_cinecam()
            return len(os.listdir(frames)) > 0
    else:
        w, h = 320, 240
        f = h / 2 / math.tan(math.radians(float(model.cam_fovy[0])) / 2)
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, 0)
        def render():
            k = [f, f, w / 2, h / 2]
            colour = bridge._render_registered_colour("d", model, data, name, w, h, k)
            return colour is not None and colour.std() > 0
for _ in range(3):
    assert render(), "our renderer made no picture"
    assert (before == theirs.picture()).all(), "their picture changed"
"""


@pytest.mark.parametrize("backend", ["osmesa", "egl"])
@pytest.mark.parametrize("ours", ["twin", "registered_colour", "cinecam"])
def test_a_context_bound_once_still_renders_its_own_picture(
    ours: str, backend: str, tmp_path: Path
) -> None:
    if (missing := mujoco_renderer_probe_error(backend)) is not None:
        pytest.skip(f"no offscreen {backend} renderer: {missing}")
    env = {**os.environ, "MUJOCO_GL": backend, "PYOPENGL_PLATFORM": backend}
    run = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _SCRIPT, ours, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]


# The bridge renders on the camera thread and leaves its context current there. Another thread
# then closes it, or binds it, so the twin's next read on the camera thread cannot put it back.
_LOST_MEANWHILE = """
import logging, math, sys
from concurrent.futures import ThreadPoolExecutor
import mujoco
from mujoco import egl
from openral_core import RobotDescription
from openral_hal import build_hal
from openral_hal.sim_sensor_bridge import SimSensorBridge

class Node:
    '''The bridge's ROS node: a process boundary, so a log and no timer.'''
    def get_logger(self): return logging.getLogger("bridge")
    def create_timer(self, *_): return None

camera_thread, other_thread = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
def there(call, *args): return camera_thread.submit(call, *args).result(120)
def has_context(): return bool(egl.EGL.eglGetCurrentContext())

hal = build_hal(RobotDescription.from_yaml("robots/so100_follower/robot.yaml"), mode="sim")
hal.connect()
model, data = hal.mujoco_handles()
name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, 0)
f = 120 / math.tan(math.radians(float(model.cam_fovy[0])) / 2)
def bridge_that_rendered_there():
    bridge = SimSensorBridge(Node(), hal, hal.description, viewer_enabled=False)
    raster = ("d", model, data, name, 320, 240, [f, f, 160, 120])
    assert there(bridge._render_registered_colour, *raster) is not None
    return bridge

twin_reads = hal._twin._read_images_locked
for _ in range(3):
    bridge = bridge_that_rendered_there()
    if sys.argv[1] == "closed":
        bridge.teardown()
    else:
        bind = bridge._depth_colour_renderers["d"][1]._gl_context.make_current
        def read_while_another_thread_binds(rgb):
            frames = twin_reads(rgb)
            other_thread.submit(bind).result(60)
            return frames
        hal._twin._read_images_locked = read_while_another_thread_binds
    assert there(hal.read_images), "no frames"
    hal._twin._read_images_locked = twin_reads
    assert not there(has_context), "a context is still current"
    assert there(hal.read_images), "no frames at the next read"

bridge_that_rendered_there().teardown()
def fail_after_the_render(rgb):
    twin_reads(rgb)
    raise ZeroDivisionError
hal._twin._read_images_locked = fail_after_the_render
try:
    there(hal.read_images)
except ZeroDivisionError:
    print("the render's own error arrived")
"""


@pytest.mark.parametrize(
    ("lost", "reason"), [("closed", "EGL_BAD_CONTEXT"), ("bound", "EGL_BAD_ACCESS")]
)
def test_a_context_lost_to_another_thread_does_not_break_a_read(lost: str, reason: str) -> None:
    """EGL refuses the earlier context: ``read_images`` still answers, and a warning says why."""
    if (missing := mujoco_renderer_probe_error("egl")) is not None:
        pytest.skip(f"no offscreen egl renderer: {missing}")
    env = {**os.environ, "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl"}
    run = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", _LOST_MEANWHILE, lost],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert "the render's own error arrived" in run.stdout
    # Once for each of the three lost contexts, and once for the read that failed.
    warnings = [line for line in run.stdout.splitlines() if "hal.gl_context_not_restored" in line]
    assert len(warnings) == 4, run.stdout
    assert all(reason in line for line in warnings[:3]), warnings


_NO_BACKEND = """
from openral_core import RobotDescription
from openral_hal import build_hal

hal = build_hal(RobotDescription.from_yaml("robots/so100_follower/robot.yaml"), mode="sim")
hal.connect()
for _ in range(2):
    assert hal.read_images() == {}, "frames without a backend"
hal.disconnect()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="mujoco has egl and osmesa only on Linux")
@pytest.mark.parametrize(("mujoco_gl", "pyopengl"), [("egl", "osmesa"), ("osmesa", "egl")])
def test_a_read_without_a_usable_backend_returns_no_frames(mujoco_gl: str, pyopengl: str) -> None:
    """mujoco refuses the two variables when they disagree: one warning, no frames, no error."""
    env = {**os.environ, "MUJOCO_GL": mujoco_gl, "PYOPENGL_PLATFORM": pyopengl}
    run = subprocess.run(
        [sys.executable, "-c", _NO_BACKEND],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    assert run.stdout.count("hal.read_images.renderer_failed") == 1, run.stdout
