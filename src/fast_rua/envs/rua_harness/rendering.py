"""Select Mesa's software device before RuaHarness imports the benchmark renderer."""

import ctypes
import os


def select_software_device():
    # System Mesa may expose DRM GPUs before llvmpipe; Fast-RUA's swrast-only build exposes just llvmpipe.
    # Query EGL directly, before importing mujoco.egl (which initializes a device at import time).
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    query_address = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
    string_address = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not query_address or not string_address:
        raise RuntimeError("Mesa EGL device enumeration is unavailable")
    query = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
    )(query_address)
    extensions = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int)(string_address)
    devices, count = (ctypes.c_void_p * 64)(), ctypes.c_int()
    if not query(len(devices), devices, ctypes.byref(count)):
        raise RuntimeError("Mesa EGL device enumeration failed")
    for index in range(count.value):
        if b"EGL_MESA_device_software" in (extensions(devices[index], 0x3055) or b"").split():
            os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
            os.environ["HEXA_EGL_DEVICE"] = ""
            os.environ["RUA_HARNESS_EGL_DEVICE"] = ""
            return index
    raise RuntimeError("Mesa has no software EGL device; refusing to render on a policy GPU")
