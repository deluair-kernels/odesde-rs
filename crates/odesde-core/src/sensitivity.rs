use super::{solve, Error, Options, Solution, System};
use std::cell::RefCell;

/// Parameter Jacobian in row-major order, evaluated at the nominal parameters.
pub trait Parametric: System {
    fn parameters(&self) -> usize;
    fn partials(&self, t: f64, y: &[f64], out: &mut [f64]);
}
/// Integrate the augmented ODE [y, vec(dy/dp)] with row-major sensitivities.
pub fn forward(
    model: &impl Parametric,
    t: f64,
    end: f64,
    y: &[f64],
    initial: &[f64],
    o: Options,
) -> Result<Solution, Error> {
    let n = y.len();
    let p = model.parameters();
    if p == 0 || initial.len() != n * p {
        return Err(Error::InvalidInput);
    }
    let mut state = y.to_vec();
    state.extend_from_slice(initial);
    let buf = RefCell::new(vec![0.; n * n + 3 * n]);
    solve(
        &|t: f64, state: &[f64], out: &mut [f64]| {
            let mut buf = buf.borrow_mut();
            let (j, w) = buf.split_at_mut(n * n);
            let (x, s) = state.split_at(n);
            let (f, ds) = out.split_at_mut(n);
            model.rhs(t, x, f);
            model.jacobian(t, x, j, w);
            model.partials(t, x, ds);
            for i in 0..n {
                for k in 0..n {
                    for l in 0..p {
                        ds[i * p + l] += j[i * n + k] * s[k * p + l]
                    }
                }
            }
        },
        t,
        end,
        &state,
        o,
    )
}
/// Continuous adjoint for a terminal objective. Returns [dL/dy0, dL/dp]
/// for fixed initial state and no explicit parameter dependence of L.
pub fn adjoint(
    model: &impl Parametric,
    path: &Solution,
    terminal: &[f64],
    o: Options,
) -> Result<Vec<f64>, Error> {
    let n = path.n;
    let p = model.parameters();
    if terminal.len() != n || p == 0 {
        return Err(Error::InvalidInput);
    }
    let mut state = terminal.to_vec();
    state.resize(n + p, 0.);
    let end = *path.times.last().unwrap();
    let t0 = path.times[0];
    let buf = RefCell::new(vec![0.; n * n + n * p + 4 * n]);
    let rev = solve(
        &|s: f64, state: &[f64], out: &mut [f64]| {
            let t = (end - s).clamp(t0, end);
            let mut buf = buf.borrow_mut();
            let (x, w) = buf.split_at_mut(n);
            let (j, w) = w.split_at_mut(n * n);
            let (b, w) = w.split_at_mut(n * p);
            path.at(t, x).unwrap();
            model.jacobian(t, x, j, w);
            model.partials(t, x, b);
            out.fill(0.);
            for i in 0..n {
                for k in 0..n {
                    out[k] += j[i * n + k] * state[i]
                }
                for k in 0..p {
                    out[n + k] += b[i * p + k] * state[i]
                }
            }
        },
        0.,
        end - t0,
        &state,
        o,
    )?;
    Ok(rev.last().to_vec())
}
