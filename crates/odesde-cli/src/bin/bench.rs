use odesde_core::ros2_scalar;
use std::{hint::black_box, time::Instant};

fn scalar() {
    const H: f64 = 1.0 / 8192.0;

    for _ in 0..10 {
        let start = Instant::now();
        let mut y = black_box(1.0);
        let mut checksum = 0.0;
        let mut left = (0., 1.);
        for i in 0..131072 {
            let t = f64::from(i) * H;
            let right = (t + H).sin_cos();
            let rhs = |u: f64, v: f64| {
                let (s, c) = if u == t { left } else { right };
                -1000. * (v - c) - s
            };
            y = ros2_scalar(f64::from(i) * H, y, H, rhs, -1000.0);
            left = right;
            checksum += y;
        }
        black_box((y, checksum));
        let elapsed = start.elapsed().as_secs_f64();
        println!("{elapsed:e} {y:e} {checksum:e}");
    }
}

fn heat() {
    // Sine coefficients of the Dirichlet heat equation on (0, pi).
    let rates: Vec<_> = (1..=128).map(|k| -f64::from(k * k)).collect();
    let op = odesde_core::ModalRos2::new(&rates, 1. / 32768.).unwrap();
    let mut state = vec![0.; rates.len()];
    for _ in 0..10 {
        for (x, r) in state.iter_mut().zip(&rates) {
            *x = -1. / r;
        }
        let start = Instant::now();
        let mut checksum = 0.;
        for _ in 0..1024 {
            op.step(&mut state);
            checksum += state.iter().sum::<f64>();
        }
        black_box((&state, checksum));
        let elapsed = start.elapsed().as_secs_f64();
        println!("{elapsed:e} {:e} {checksum:e}", state[0]);
    }
}
fn main() {
    scalar();
    heat();
}
