use odesde_core::ros2_scalar;
use std::{hint::black_box, time::Instant};

fn main() {
    const H: f64 = 1.0 / 8192.0;
    let rhs = |t: f64, y: f64| -1000.0 * (y - t.cos()) - t.sin();
    for _ in 0..10 {
        let start = Instant::now();
        let mut y = black_box(1.0);
        let mut checksum = 0.0;
        for i in 0..131072 {
            y = ros2_scalar(f64::from(i) * H, y, H, rhs, -1000.0);
            checksum += y;
        }
        black_box((y, checksum));
        let elapsed = start.elapsed().as_secs_f64();
        println!("{elapsed:e} {y:e} {checksum:e}");
    }
}
