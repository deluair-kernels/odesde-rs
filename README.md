# odesde-rs

Pure Rust integrators for stiff ODEs, constant-mass DAEs and Itô SDEs. The workspace uses only the Rust standard library. Computation uses `f64`.

## Getting started

Run the forced relaxation problem $y'=-1000(y-\cos t)-\sin t$, $y(0)=1$. The CLI reports the endpoint, error against $\cos t$, accepted and rejected steps, and highest order used.

```sh
cargo run --release -p odesde-cli -- radau 4 1e-7
```

Choose `bdf`, `radau`, `esdirk` or `ros2`. For other models, depend on `odesde-core` and supply an RHS that writes every output entry.

```rust
use odesde_core::{solve, Error, Options};

fn main() -> Result<(), Error> {
    let decay = |_: f64, y: &[f64], dy: &mut [f64]| dy[0] = -2.0 * y[0];
    let path = solve(&decay, 0.0, 2.0, &[1.0], Options::default())?;
    let mut sample = [0.0];
    path.at(0.5, &mut sample)?;
    let half_life = path.crossings(|_, y| y[0] - 0.5)?[0];
    assert!((half_life - 0.5 * 2.0_f64.ln()).abs() < 1e-4);
    Ok(())
}
```

## Methods

| Method | Step and error control |
|---|---|
| BDF | Orders 1–5. Differentiate the interpolant on the actual time mesh and solve $M\sum_j\alpha_j y_{n+1-j}=h f_{n+1}$. A polynomial predictor estimates error after startup. Accepted streaks permit order increases and large errors reduce order. |
| Radau IIA | Three-stage, order-five L-stable collocation. Coupled Newton solves $M(Y_i-y_n)=h\sum_j a_{ij}f_j$. The endpoint uses the final stage. |
| ESDIRK | Three stages with an explicit first stage, order two and implicit diagonal $1-1/\sqrt{2}$. |
| ROS2 | Two linearly implicit stages with matrix $M-h(1-1/\sqrt{2})J$. `ModalRos2` caches stability factors for independent constant linear modes. |

The one-step methods compare a full step with two half steps, keep the latter and divide the difference by three, conservatively allowing for stiff order reduction in Radau. Error weights are `atol + rtol * max(abs(old), abs(new))`. The controller uses the weighted RMS norm. Local tolerances do not bound global error.

- **Linear systems.** Supply a row-major Jacobian through `System` or use central differences. Choose pivoted elimination or restarted, right-preconditioned GMRES. `solve_sparse` accepts mass and Jacobian values on a shared CSR pattern and assembles stage blocks directly in CSR.
- **DAEs.** Use `solve_mass` with Radau or BDF for singular matrices. For $M=\mathrm{diag}(I,0)$, `consistent` solves $g(t,x,z)=0$ for index one. For index two it first adjusts specified components of $x$ to satisfy $g(t,x)=0$, then solves $g_t+g_x f=0$ for $z$.
- **Dense output and events.** Interpolation uses the BDF history, a cubic through Radau samples or a quadratic through half-step values. `crossings` bisects sign changes after integration. Tangencies and multiple roots inside one step can be missed. Limit `max_step` for fast crossings.
- **Sensitivities.** For ODEs, `forward` integrates $S'=J S+f_p$. For a terminal objective, `adjoint` solves $-\lambda'=J^T\lambda$ along the stored trajectory and integrates $f_p^T\lambda$. The returned parameter gradient assumes fixed initial data and no explicit objective dependence on parameters.
- **Stochastic paths.** Implement `sde::Ito<N, M>` and call `sde::ensemble`. Milstein adds $\sum_{j,k}(Dg_k)g_j I_{jk}$ to Euler–Maruyama. Noncommuting noise uses a truncated Fourier approximation of Lévy areas. Drift-implicit Milstein solves the endpoint drift by Newton. Rößler SRIW1 targets strong order 1.5 with one Brownian driver. Both Milstein variants target order one under regularity assumptions.

## Measurements

The [raw results](benchmarks/results.json) include host and compiler versions, per-run times, endpoints and checksums. Each cell gives median milliseconds and the ratio of that median to Rust. One warmup precedes nine timed runs. The compiled timers run inside each process.

<!-- timings -->

| Implementation | Forced relaxation | Heat modes |
|---|---:|---:|
| Rust | 1.8940 (1.00×) | 0.0498 (1.00×) |
| Clang -O3 | 1.7970 (0.95×) | 0.0810 (1.63×) |
| Python | 16.3508 (8.63×) | 2.8684 (57.66×) |
| NumPy | 42.4330 (22.40×) | 0.5476 (11.01×) |
| SciPy Radau (independent) | 18.8843 (9.97×) | 11.0894 (222.90×) |

<!-- /timings -->

The scalar case advances 131,072 ROS2 steps to $t=16$. The heat case advances 128 Dirichlet sine modes $y_k'=-k^2 y_k$ from $1/k^2$ for 1,024 steps to $t=1/32$. Fixed-step heat timings exclude factor setup. All four fixed-step implementations must match endpoint and trajectory checksum bits. NumPy uses scalars for relaxation and arrays for heat.

SciPy uses adaptive Radau with relative tolerance $10^{-9}$ and absolute tolerance $10^{-11}$, including solver setup. Its endpoint is checked against the analytic solution. Its time ratio compares different accuracy targets and algorithms. These benchmarks measure specialized kernels. They do not establish a speedup for adaptive Newton solves.

## Scope and verification

Integration runs forward in time. Dense trajectories grow with accepted steps. Newton workspaces are reused. DAE initialization requires locally solvable constraints and a nearby guess. Interpolated DAE states may need projection. SDEs use fixed steps and return terminal states in path order. Noncommuting paths use as many Fourier modes as steps, so their work is quadratic in step count. Choose state dimensions that fit the worker stack.

Run `scripts/verify.sh` locally with stable Rust, rustfmt, Clippy, Clang, Git and uv. It builds and tests in release mode, checks numerical parity, refreshes the measurements and rejects hosted workflows. See the [verification ledger](docs/CODEBASE_LEDGER.md) for coverage. MIT licensed.
