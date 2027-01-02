"""Thread limits for timing-sensitive benchmarks.

Import this module BEFORE numpy / torch / highspy and call ``limit()``:

    from bnb_wm.threads import limit; limit()      # first lines of the entry point
    import numpy as np                              # only afterwards

OpenBLAS / MKL / OpenMP read their thread counts when the library loads, so a
limit set after ``import numpy`` has no effect (this broke test 5 and every
``run_benchmark.py`` run before 2026-12-29). ``runtime_info()`` records what is
actually in force and goes into every benchmark's metadata.
Set BNB_THREADS=<n> to allow n threads per process (default 1).
"""
import os
import sys

_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
         "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def n_threads() -> int:
    return int(os.environ.get("BNB_THREADS", "1"))


def limit(warn: bool = True) -> int:
    """Set the env limits (inherited by spawned/forked workers) and limit torch if loaded."""
    n = str(n_threads())
    late = [m for m in ("numpy", "torch", "scipy") if m in sys.modules]
    for k in _VARS:
        os.environ[k] = n
    if late and warn:
        print(f"[threads] warning: {late} imported before limit(); BLAS pools may already be sized", file=sys.stderr)
    if "torch" in sys.modules:
        torch_threads(int(n))
    return int(n)


def torch_threads(n: int | None = None) -> None:
    import torch
    n = n or n_threads()
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(n)
    except RuntimeError:        # already set once in this process
        pass


def highs_threads(h, n: int | None = None) -> None:
    """Limit a highspy.Highs object (call before the first run())."""
    h.setOptionValue("threads", int(n or n_threads()))


def runtime_info(highs=None) -> dict:
    """What is actually in force in this process (for benchmark metadata)."""
    info = {"env": {k: os.environ.get(k) for k in _VARS + ("BNB_THREADS",)}, "n_cpu": os.cpu_count()}
    try:
        from threadpoolctl import threadpool_info
        info["threadpools"] = [{"api": d.get("internal_api"), "lib": os.path.basename(d.get("filepath", "")),
                                "threads": d.get("num_threads")} for d in threadpool_info()]
    except ImportError:
        info["threadpools"] = "threadpoolctl not installed"
    if "torch" in sys.modules:
        import torch
        info["torch"] = {"intra": torch.get_num_threads(), "interop": torch.get_num_interop_threads()}
    if highs is not None:
        try:
            v = highs.getOptionValue("threads")
            info["highs_threads"] = int(v[1] if isinstance(v, tuple) else v)
        except Exception:
            info["highs_threads"] = None
    try:
        info["os_threads"] = len(os.listdir("/proc/self/task"))
    except OSError:
        pass
    return info


def check(info: dict | None = None) -> list[str]:
    """Return a list of violations (empty = all limits effective)."""
    info = info or runtime_info()
    n, bad = n_threads(), []
    if isinstance(info.get("threadpools"), list):
        bad += [f"{p['api']}={p['threads']}" for p in info["threadpools"] if (p["threads"] or 0) > n]
    t = info.get("torch")
    if t and t["intra"] > n:
        bad.append(f"torch intra={t['intra']}")
    if info.get("highs_threads") not in (None, n):
        bad.append(f"highs={info['highs_threads']}")
    return bad
