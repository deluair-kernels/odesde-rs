"""Measure matching scalar ROS2 kernels and cross-check with adaptive SciPy."""

import json
import math
import platform
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
N = 131072
H = 1.0 / 8192
RUNS = 9


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def rhs(t, y):
    return -1000.0 * (y - math.cos(t)) - math.sin(t)


def ros2(initial):
    gamma = 1.0 - 1.0 / math.sqrt(2.0)
    jac = -1000.0
    d = 1.0 - H * gamma * jac
    y = initial
    checksum = 0.0
    for i in range(N):
        t = i * H
        k1 = H * rhs(t, y) / d
        k2 = (H * rhs(t + H, y + k1) - 2.0 * H * gamma * jac * k1) / d
        y += 0.5 * (k1 + k2)
        checksum += y
    return y, checksum


def radau():
    solution = solve_ivp(
        rhs, (0, N * H), [1.0], method="Radau", atol=1e-11, rtol=1e-9, t_eval=[N * H]
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return (solution.y[0, -1],)


def measure(kernel):
    result = []
    for _ in range(RUNS + 1):
        start = time.perf_counter()
        values = kernel()
        result.append((time.perf_counter() - start, *map(float, values)))
    return result


def compiled(name):
    return [tuple(map(float, row.split())) for row in command(name).splitlines()]


def summarize(rows):
    if len(rows) != RUNS + 1 or len({row[1:] for row in rows}) != 1:
        raise ValueError(f"non-repeatable results: {rows}")
    times = [row[0] for row in rows[1:]]
    if not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError(times)
    final = rows[0][1]
    error = abs(final - math.cos(N * H))
    if not error < (1e-6 if len(rows[0]) == 3 else 1e-9):
        raise ValueError(f"endpoint error: {error}")
    record = {
        "median_seconds": statistics.median(times),
        "seconds": times,
        "endpoint": final,
        "absolute_error": error,
    }
    if len(rows[0]) == 3:
        record["checksum_hex"] = rows[0][2].hex()
        record["checksum"] = rows[0][2]
    return record


def main():
    flags = ["-std=c11", "-O3", "-ffp-contract=off"]
    command("clang", *flags, "benchmarks/reference.c", "-lm", "-o", "target/reference")
    kernels = {
        "rust": summarize(compiled("target/release/bench")),
        "clang": summarize(compiled("target/reference")),
        "python": summarize(measure(lambda: ros2(1.0))),
        "numpy_scalar": summarize(measure(lambda: ros2(np.float64(1.0)))),
    }
    if len({(x["endpoint"].hex(), x["checksum_hex"]) for x in kernels.values()}) != 1:
        raise ValueError(f"ROS2 parity failed: {kernels}")
    kernels["scipy_radau"] = summarize(measure(radau))
    for result in kernels.values():
        result["rust_speedup"] = (
            result["median_seconds"] / kernels["rust"]["median_seconds"]
        )
    report = {
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.platform(),
        "machine": platform.machine(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if platform.system() == "Darwin"
        else platform.processor() or platform.machine(),
        "rustc": command("rustc", "-Vv"),
        "clang": command("clang", "--version").splitlines()[0],
        "clang_flags": flags,
        "rust_profile": "release",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "warmups": 1,
        "runs": RUNS,
        "steps": N,
        "step": H,
        "exact_endpoint": math.cos(N * H),
        "problem": "y'=-1000*(y-cos(t))-sin(t), y(0)=1, t in [0,16]",
        "checksum_definition": "Sum of all ROS2 step endpoints, excluding the initial value",
        "scipy_reference": "Independent adaptive Radau, rtol=1e-9, atol=1e-11, endpoint only",
        "kernels": kernels,
    }
    (ROOT / "benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, result in kernels.items():
        print(name, result["median_seconds"], result["endpoint"])


if __name__ == "__main__":
    main()
