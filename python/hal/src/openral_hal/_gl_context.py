"""The OpenGL context that a ``mujoco.Renderer`` leaves current in the calling thread."""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator

import structlog

__all__ = ["keep_gl_context"]

log = structlog.get_logger(__name__)


@contextlib.contextmanager
def keep_gl_context() -> Iterator[None]:
    """Leave the calling thread with the OpenGL context it had before, or with none.

    For renders with a ``mujoco.Renderer`` that another thread may close or use, under the lock
    that keeps the two apart. ``Renderer.render`` leaves its context current, and
    ``Renderer.close`` unbinds it only in the thread that closes. After a close elsewhere,
    OSMesa reads the freed context at this thread's next ``make_current`` and can segfault.
    EGL defers the close, and refuses the context to other threads until this one lets it go.

    The context from before goes back because its owner may have bound it once and never
    again: robosuite 1.4's camera pictures come out wrong, with no error, without it. When EGL
    refuses it, because another thread closed or bound it in the meantime, a warning gives the
    reason and the thread is left with none. An error of the block itself always arrives.
    When mujoco refuses the OpenGL backend (``MUJOCO_GL`` and ``PYOPENGL_PLATFORM`` disagree)
    there is nothing to keep, and the block's own render reports the fault.

    Limit: OSMesa cannot tell whether a context still exists. One that another thread closed
    while it was current here is read after it was freed, and that can segfault. So close a
    renderer on the thread that rendered with it, or render with it inside this block too.

    Example:
        >>> from openral_hal._gl_context import keep_gl_context
        >>> with keep_gl_context():  # doctest: +SKIP
        ...     frame = renderer.render()
    """
    restore: Callable[[], None] | None = None
    try:
        from mujoco.rendering.classic import gl_context  # noqa: PLC0415  # reason: optional sim dep
    except ImportError as exc:
        log.debug("hal.no_gl_backend", reason=str(exc))  # the block's own render reports it
    else:
        backend = {
            "mujoco.osmesa": _osmesa_restore,
            "mujoco.egl": _egl_restore,
            "mujoco.glfw": _glfw_restore,
        }.get(getattr(gl_context, "GLContext", keep_gl_context).__module__)
        if backend is not None:
            restore = backend()
    try:
        yield
    finally:
        if restore is not None:
            restore()


def _osmesa_restore() -> Callable[[], None]:
    from OpenGL import (  # type: ignore[import-untyped]  # noqa: PLC0415  # reason: no stubs
        GL,
        osmesa,
    )

    before = osmesa.OSMesaGetCurrentContext()
    if not before:
        return lambda: osmesa.OSMesaMakeCurrent(None, None, GL.GL_FLOAT, 0, 0)
    kind = osmesa.OSMesaGetIntegerv(osmesa.OSMESA_TYPE)
    width, height, _, buffer = osmesa.OSMesaGetColorBuffer(before)
    return lambda: osmesa.OSMesaMakeCurrent(before, buffer, kind, width, height)


def _egl_restore() -> Callable[[], None]:
    from mujoco.egl import egl_ext as egl  # noqa: PLC0415  # reason: only the backend in use loads
    from OpenGL.error import (  # type: ignore[import-untyped]  # noqa: PLC0415  # reason: no stubs
        GLError,
    )

    egl.eglBindAPI(egl.EGL_OPENGL_API)  # which current context is asked for; mujoco binds it too
    before = egl.eglGetCurrentContext()
    display = egl.eglGetCurrentDisplay()
    surfaces = [egl.eglGetCurrentSurface(which) for which in (egl.EGL_DRAW, egl.EGL_READ)]

    def restore() -> None:
        if before:
            try:
                egl.eglMakeCurrent(display, *surfaces, before)
                return
            except GLError as exc:
                log.warning("hal.gl_context_not_restored", reason=str(exc.err))
        if here := egl.eglGetCurrentDisplay():
            egl.eglMakeCurrent(here, egl.EGL_NO_SURFACE, egl.EGL_NO_SURFACE, egl.EGL_NO_CONTEXT)

    return restore


def _glfw_restore() -> Callable[[], None]:
    import glfw  # type: ignore[import-untyped]  # noqa: PLC0415  # reason: no stubs

    if not glfw.init():
        return lambda: None
    before = glfw.get_current_context()
    return lambda: glfw.make_context_current(before or None)
