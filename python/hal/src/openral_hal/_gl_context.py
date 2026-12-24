"""Rendering with mujoco without leaving the thread bound to an OpenGL context."""

from __future__ import annotations

__all__ = ["release_gl_context"]


def release_gl_context() -> None:
    """Leave the calling thread without a current OpenGL context.

    Call it after using a ``mujoco.Renderer`` that another thread may close or use, under
    the lock that thread holds too. ``Renderer.render`` leaves its context current in the
    calling thread, and ``Renderer.close`` unbinds it only in the thread that closes. Closed
    elsewhere, OSMesa reads the freed context at this thread's next ``make_current`` and can
    crash the process, GLFW calls it undefined, and EGL refuses a context that is current in
    one thread to every other. The next ``render`` makes its own context current again.
    Does nothing under CGL, which mujoco locks to a thread.

    Example:
        >>> release_gl_context()  # doctest: +SKIP
    """
    from mujoco.rendering.classic import gl_context  # noqa: PLC0415  # reason: optional sim dep

    backend = gl_context.GLContext.__module__
    if backend == "mujoco.osmesa":
        from OpenGL import (  # type: ignore[import-untyped]  # noqa: PLC0415  # reason: no stubs
            GL,
            osmesa,
        )

        osmesa.OSMesaMakeCurrent(None, None, GL.GL_FLOAT, 0, 0)
    elif backend == "mujoco.egl":
        from mujoco import egl  # noqa: PLC0415  # reason: only the backend in use loads

        nothing = (egl.EGL.EGL_NO_SURFACE, egl.EGL.EGL_NO_SURFACE, egl.EGL.EGL_NO_CONTEXT)
        egl.EGL.eglMakeCurrent(egl.EGL_DISPLAY, *nothing)
    elif backend == "mujoco.glfw":
        import glfw  # type: ignore[import-untyped]  # noqa: PLC0415  # reason: no stubs

        glfw.make_context_current(None)
