"""Measure matching scalar ROS2 kernels and cross-check with adaptive SciPy."""

import json
import math
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime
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
    gamma = 1.0 - math.sqrt(0.5)
    jac = -1000.0
    d = 1.0 - H * gamma * jac
    y = initial
    checksum = 0.0
    s, c = 0.0, 1.0
    for i in range(N):
        t = i * H
        k1 = H * (-1000.0 * (y - c) - s) / d
        s, c = math.sin(t + H), math.cos(t + H)
        k2 = (H * (-1000.0 * (y + k1 - c) - s) - 2.0 * H * gamma * jac * k1) / d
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


SCALAR_ENDPOINT = math.cos(N * H)


def summarize(rows, exact=SCALAR_ENDPOINT):
    if len(rows) != RUNS + 1 or len({row[1:] for row in rows}) != 1:
        raise ValueError(f"non-repeatable results: {rows}")
    times = [row[0] for row in rows[1:]]
    if not all(math.isfinite(x) and x > 0 for x in times):
        raise ValueError(times)
    final = rows[0][1]
    error = abs(final - exact)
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


def heat(rust, clang):
    h = 1.0 / 32768
    gamma = 1.0 - math.sqrt(0.5)
    rates = -(np.arange(1.0, 129.0) ** 2)
    initial = -1.0 / rates
    d = 1.0 - h * gamma * rates
    k1 = h * rates / d
    k2 = (h * (rates * (1.0 + k1)) - 2.0 * h * gamma * rates * k1) / d
    factors = 1.0 + 0.5 * (k1 + k2)
    weights = factors.tolist()
    exact = initial * np.exp(rates / 32.0)

    def run(vector):
        rows = []
        for _ in range(RUNS + 1):
            state = initial.copy() if vector else initial.tolist()
            start = time.perf_counter()
            checksum = 0.0
            for _ in range(1024):
                if vector:
                    state *= factors
                    total = np.add.accumulate(state)[-1]
                else:
                    total = 0.0
                    for j in range(128):
                        state[j] *= weights[j]
                        total += state[j]
                checksum += total
            rows.append((time.perf_counter() - start, float(state[0]), float(checksum)))
            np.testing.assert_allclose(state, exact, atol=2e-9, rtol=0)
        return rows

    def scipy_heat():
        from scipy.sparse import diags

        result = solve_ivp(
            lambda t, y: rates * y,
            (0, 1 / 32),
            initial,
            method="Radau",
            jac=diags(rates, format="csc"),
            atol=1e-11,
            rtol=1e-9,
            t_eval=[1 / 32],
        )
        if not result.success:
            raise ValueError(result.message)
        return (result.y[0, -1],)

    kernels = {
        key: summarize(rows, float(exact[0]))
        for key, rows in [
            ("rust", rust),
            ("clang", clang),
            ("python", run(False)),
            ("numpy", run(True)),
        ]
    }
    if len({(x["endpoint"].hex(), x["checksum_hex"]) for x in kernels.values()}) != 1:
        raise ValueError(f"heat parity failed: {kernels}")
    kernels["scipy_radau"] = summarize(measure(scipy_heat), float(exact[0]))
    for result in kernels.values():
        result["rust_speedup"] = (
            result["median_seconds"] / kernels["rust"]["median_seconds"]
        )
    return {
        "problem": "Dirichlet heat equation on (0, pi), modes k=1..128, y'_k=-k^2 y_k, y_k(0)=1/k^2",
        "steps": 1024,
        "step": h,
        "endpoint_definition": "first mode at t=1/32",
        "checksum_definition": "Sum over steps of sequential modal sums, excluding initial state",
        "timing": "ROS2 excludes factor setup and initialization. SciPy includes adaptive solver setup.",
        "kernels": kernels,
    }


def update_table(report):
    def cell(data, name):
        item = data[name]
        return f"{1000 * item['median_seconds']:.4f} ({item['rust_speedup']:.2f}×)"

    rows = [
        "| Implementation | Forced relaxation | Heat modes |",
        "|---|---:|---:|",
    ]
    for label, key in [
        ("Rust", "rust"),
        ("Clang -O3", "clang"),
        ("Python", "python"),
        ("NumPy", "numpy"),
        ("SciPy Radau (independent)", "scipy_radau"),
    ]:
        scalar_key = "numpy_scalar" if key == "numpy" else key
        rows.append(
            f"| {label} | {cell(report['kernels'], scalar_key)} | {cell(report['heat']['kernels'], key)} |"
        )
    readme = ROOT / "README.md"
    before, rest = readme.read_text().split("<!-- timings -->")
    _, after = rest.split("<!-- /timings -->")
    readme.write_text(
        before
        + "<!-- timings -->\n\n"
        + "\n".join(rows)
        + "\n\n<!-- /timings -->"
        + after
    )


def main():
    flags = ["-std=c11", "-O3", "-ffp-contract=off"]
    command("clang", *flags, "benchmarks/reference.c", "-lm", "-o", "target/reference")
    rust = compiled("target/release/bench")
    clang = compiled("target/reference")
    cut = RUNS + 1
    kernels = {
        "rust": summarize(rust[:cut]),
        "clang": summarize(clang[:cut]),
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
        "heat": heat(rust[cut:], clang[cut:]),
        "measured_at_utc": datetime.now(UTC).isoformat(),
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
    update_table(report)
    for name, result in kernels.items():
        print(name, result["median_seconds"], result["endpoint"])


if __name__ == "__main__":
    main()
