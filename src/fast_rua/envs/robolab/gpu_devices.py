"""Read CUDA UUIDs without allocating a context; cloud NVML UUIDs may be remapped."""
import ctypes
import json
import uuid


def cuda_devices():
    driver = ctypes.CDLL("libcuda.so.1")

    def checked(name, *args):
        status = getattr(driver, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with CUDA status {status}")

    checked("cuInit", 0)
    count = ctypes.c_int()
    checked("cuDeviceGetCount", ctypes.byref(count))
    result = {}
    for device in range(count.value):
        bus = ctypes.create_string_buffer(32)
        raw_uuid = (ctypes.c_ubyte * 16)()
        checked("cuDeviceGetPCIBusId", bus, len(bus), device)
        checked("cuDeviceGetUuid", raw_uuid, device)
        result[bus.value.decode().lower()] = "GPU-" + str(uuid.UUID(bytes=bytes(raw_uuid)))
    return result


if __name__ == "__main__":
    print(json.dumps(cuda_devices()))
