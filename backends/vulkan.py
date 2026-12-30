"""Query an optional system Vulkan loader for hardware detection."""
import ctypes as c
import os


def devices():
    # Vulkan 1.0 instance, no extensions or rendering surface. Properties start
    # with five uint32 fields and a 256-byte name; leave room for the limits.
    class Info(c.Structure):
        _fields_ = [("type", c.c_uint), ("next", c.c_void_p), ("flags", c.c_uint),
                    ("app", c.c_void_p), ("layers", c.c_uint), ("names", c.c_void_p),
                    ("extensions", c.c_uint), ("ext", c.c_void_p)]
    try:
        vk = c.WinDLL("vulkan-1.dll") if os.name=="nt" else c.CDLL("libvulkan.so.1")
    except (AttributeError, OSError):
        return []
    instance = c.c_void_p()
    if vk.vkCreateInstance(c.byref(Info(1)), None, c.byref(instance)):
        return []
    try:
        count = c.c_uint()
        if vk.vkEnumeratePhysicalDevices(instance, c.byref(count), None):
            return []
        handles = (c.c_void_p * count.value)()
        if vk.vkEnumeratePhysicalDevices(instance, c.byref(count), handles):
            return []
        result = []
        for h in handles:
            buf = c.create_string_buffer(4096)
            vk.vkGetPhysicalDeviceProperties(c.c_void_p(h), buf)
            kind = int.from_bytes(buf.raw[16:20], "little")
            result.append(dict(name=buf.raw[20:276].split(b"\0")[0].decode(errors="replace"),
                               integrated=kind == 1, type=kind))
        return result
    finally:
        vk.vkDestroyInstance(instance, None)


