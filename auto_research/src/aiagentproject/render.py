"""读取 MuJoCo 实际使用的 OpenGL 厂商和渲染器，用于确认 EGL 落在 NVIDIA 上。"""

import ctypes
import sys


def gl_info():
    import mujoco

    context = mujoco.GLContext(1, 1)
    try:
        context.make_current()
        library = ctypes.windll.opengl32 if sys.platform == "win32" else ctypes.CDLL("libGL.so.1")
        library.glGetString.argtypes = [ctypes.c_uint]
        library.glGetString.restype = ctypes.c_char_p
        values = [library.glGetString(i) for i in (0x1F00, 0x1F01)]
        return {
            key: value.decode(errors="replace") if value else None
            for key, value in zip(("vendor", "renderer"), values, strict=True)
        }
    finally:
        context.free()
