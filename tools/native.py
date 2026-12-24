"""The compiled helpers in tools/native: built with gcc the first time (kept in ~/.cache/lmu-replay-studio/native), and None
without a compiler or with LMU_NATIVE=0: every user of it has a Python version that gives the same."""
import ctypes, hashlib, os, subprocess

_LIBS = {}
THREADS = max(1, min(int(os.environ.get("LMU_THREADS", "0") or 0) or (os.cpu_count() or 4), 64))


def lib(name):
    if name in _LIBS:
        return _LIBS[name]
    _LIBS[name] = None
    if os.environ.get("LMU_NATIVE") == "0":
        return None
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", name + ".c")
    try:
        code = open(src, "rb").read()
        cpu = next((l for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
        d = os.path.expanduser("~/.cache/lmu-replay-studio/native")
        so = os.path.join(d, f"{name}_{hashlib.md5(code + cpu.encode()).hexdigest()[:12]}.so")
        if not os.path.exists(so):
            os.makedirs(d, exist_ok=True)
            tmp = f"{so}.{os.getpid()}"
            subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", src, "-o", tmp, "-lm"],
                           check=True, capture_output=True, timeout=120)
            os.replace(tmp, so)
        _LIBS[name] = ctypes.CDLL(so)
    except Exception as e:  # noqa: BLE001
        out = getattr(e, "stderr", b"") or b""
        print(f"compiled {name} not available ({type(e).__name__} {out.decode(errors='replace')[:300]}): slower Python version", flush=True)
    return _LIBS[name]
