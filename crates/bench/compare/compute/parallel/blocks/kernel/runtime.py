"""Small optional Linux driver for fixed CUDA kernels. Importing it needs no GPU."""

import ctypes as ct
import hashlib
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
I, U, Z, PTR, STR = ct.c_int, ct.c_uint, ct.c_size_t, ct.c_void_p, ct.c_char_p
PI, PZ, PP, PS = (ct.POINTER(t) for t in (I, Z, PTR, STR))
DRIVER = {
    "cuInit": [U],
    "cuDriverGetVersion": [PI],
    "cuDeviceGet": [PI, I],
    "cuDeviceGetName": [PTR, I, I],
    "cuDeviceGetAttribute": [PI, I, I],
    "cuCtxCreate_v2": [PP, U, I],
    "cuCtxDestroy_v2": [PTR],
    "cuModuleLoadData": [PP, PTR],
    "cuModuleUnload": [PTR],
    "cuModuleGetFunction": [PP, PTR, STR],
    "cuFuncGetAttribute": [PI, I, PTR],
    "cuCtxSynchronize": [],
    "cuEventCreate": [PP, U],
    "cuEventDestroy_v2": [PTR],
    "cuEventRecord": [PTR, PTR],
    "cuEventElapsedTime": [ct.POINTER(ct.c_float), PTR, PTR],
    "cuMemGetInfo_v2": [PZ, PZ],
    "cuMemAlloc_v2": [PZ, Z],
    "cuMemFree_v2": [Z],
    "cuMemcpyHtoD_v2": [Z, PTR, Z],
    "cuMemcpyDtoH_v2": [PTR, Z, Z],
    "cuLaunchKernel": [PTR, U, U, U, U, U, U, U, PTR, PP, PP],
}
RTC = {
    "nvrtcVersion": [PI, PI],
    "nvrtcCreateProgram": [PP, STR, STR, I, PS, PS],
    "nvrtcDestroyProgram": [PP],
    "nvrtcCompileProgram": [PTR, I, PS],
    "nvrtcGetProgramLogSize": [PTR, PZ],
    "nvrtcGetProgramLog": [PTR, PTR],
    "nvrtcGetPTXSize": [PTR, PZ],
    "nvrtcGetPTX": [PTR, PTR],
}


def success(result, function, _args):
    if result != 0:
        raise RuntimeError(f"{function.__name__} failed with {result}")


def bindings(lib, functions):
    dll = ct.CDLL(lib)
    for name, types in functions.items():
        call = getattr(dll, name)
        call.argtypes, call.restype, call.errcheck = types, I, success
    return dll


def compile_ptx(source, arch, info):
    lib = bindings("libnvrtc.so.12", RTC)
    major, minor = I(), I()
    lib.nvrtcVersion(major, minor)
    info["nvrtc"] = f"{major.value}.{minor.value}"
    options = [
        "--std=c++17",
        f"--gpu-architecture=compute_{arch}",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
    ]
    info["options"] = options
    flags = (STR * len(options))(*(s.encode() for s in options))
    program = PTR()
    lib.nvrtcCreateProgram(program, source, b"forecast.cu", 0, None, None)
    try:
        size = Z()
        try:
            lib.nvrtcCompileProgram(program, len(flags), flags)
        finally:
            lib.nvrtcGetProgramLogSize(program, size)
            buf = ct.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, buf)
            if buf.value:
                print(buf.value.decode(errors="replace"), file=sys.stderr)
        lib.nvrtcGetPTXSize(program, size)
        buf = ct.create_string_buffer(size.value)
        lib.nvrtcGetPTX(program, buf)
        info["ptx"] = hashlib.sha256(buf.raw).hexdigest()
        return buf
    finally:
        lib.nvrtcDestroyProgram(program)


class Device:
    def __init__(self, stack, source):
        if sys.byteorder != "little" or ct.sizeof(PTR) != 8:
            raise RuntimeError("expected a little-endian 64-bit Linux host")
        self.info = {"source": hashlib.sha256(source).hexdigest()}
        self.lib = lib = bindings("libcuda.so.1", DRIVER)
        lib.cuInit(0)
        device, version = I(), I()
        lib.cuDriverGetVersion(version)
        self.info["driver_api"] = version.value
        lib.cuDeviceGet(device, 0)
        name = ct.create_string_buffer(256)
        lib.cuDeviceGetName(name, len(name), device)
        self.info["device"] = name.value.decode()
        fields = {"major": 75, "minor": 76, "multiprocessors": 16}
        for label, idx in fields.items():
            value = I()
            lib.cuDeviceGetAttribute(value, idx, device)
            self.info[label] = value.value
        arch = 10 * self.info["major"] + self.info["minor"]
        if arch < 70:
            raise RuntimeError("warp scans require compute capability 7.0 or newer")
        context = PTR()
        lib.cuCtxCreate_v2(context, 0, device)
        stack.callback(lib.cuCtxDestroy_v2, context)
        start = perf_counter_ns()
        ptx = compile_ptx(source, arch, self.info)
        self.info["compile_ns"] = perf_counter_ns() - start
        start = perf_counter_ns()
        self.module = PTR()
        lib.cuModuleLoadData(self.module, ptx)
        stack.callback(lib.cuModuleUnload, self.module)
        self.info["load_ns"] = perf_counter_ns() - start
        self.kernels = {}
        self.info["functions"] = {}
        self.events = (PTR(), PTR())
        for event in self.events:
            lib.cuEventCreate(event, 0)
            stack.callback(lib.cuEventDestroy_v2, event)
        self.sync = lib.cuCtxSynchronize

    def function(self, name):
        if name not in self.kernels:
            f = PTR()
            self.lib.cuModuleGetFunction(f, self.module, name.encode())
            attrs = {}
            for label, idx in (
                ("threads", 0),
                ("static_shared", 1),
                ("local", 3),
                ("registers", 4),
            ):
                value = I()
                self.lib.cuFuncGetAttribute(value, idx, f)
                attrs[label] = value.value
            self.info["functions"][name] = attrs
            self.kernels[name] = f
        return self.kernels[name]

    def memory(self):
        free, total = Z(), Z()
        self.lib.cuMemGetInfo_v2(free, total)
        return total.value - free.value

    def elapsed(self):
        ms = ct.c_float()
        self.lib.cuEventElapsedTime(ms, *self.events)
        return round(ms.value * 1_000_000)

    def stamp(self, index):
        self.lib.cuEventRecord(self.events[index], None)


@contextmanager
def device(*, layout=True):
    paths = ["serial.cu", "blocks.cu"]
    if layout:
        paths.append("layout.cu")
    source = b"\n".join((HERE / f).read_bytes() for f in paths)
    with ExitStack() as stack:
        yield Device(stack, source)


class Allocations(ExitStack):
    """Own disjoint buffers and prepare each submission outside timed regions."""

    def __init__(self, gpu):
        super().__init__()
        self.gpu = gpu
        self.lib = gpu.lib
        self.buffers = {}
        self.allocated = 0
        self.references = []

    def allocate(self, name, count):
        if name in self.buffers or count < 1:
            raise ValueError(name)
        address = Z()
        n = count * 8
        self.lib.cuMemAlloc_v2(address, n)
        self.callback(self.lib.cuMemFree_v2, address)
        self.buffers[name] = (address, count)
        self.allocated += n

    def bind_copy(self, name, host, *, upload=False):
        address, count = self.buffers[name]
        if host.typecode != "d" or host.itemsize != 8 or len(host) != count:
            raise ValueError(name)
        # An exported buffer prevents resizing while the device driver holds the pointer.
        view = (ct.c_double * count).from_buffer(host)
        self.references.append(view)
        if upload:
            return self.lib.cuMemcpyHtoD_v2, (address, view, 8 * count)
        return self.lib.cuMemcpyDtoH_v2, (view, address, 8 * count)

    def bind_kernel(self, shape, buffers, ints):
        name, grid, threads, shared = shape
        function = self.gpu.function(name)
        slots = [self.buffers[b][0] for b in buffers] + [I(j) for j in ints]
        params = (PTR * len(slots))(*(ct.addressof(x) for x in slots))
        self.references.append(slots)
        return self.lib.cuLaunchKernel, (
            function,
            grid,
            1,
            1,
            threads,
            1,
            1,
            shared,
            None,
            params,
            None,
        )


def submit(commands):
    for call, args in commands:
        call(*args)
