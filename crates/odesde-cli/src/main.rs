use odesde_core::{solve, Method, Options};
use std::process::ExitCode;

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let usage="Usage: odesde-cli <bdf|radau|esdirk|ros2> <end-time> [rtol]\nSolves y' = -1000(y - cos t) - sin t, y(0) = 1.";
    if args == ["--help"] {
        println!("{usage}");
        return Ok(());
    }
    if !(2..=3).contains(&args.len()) {
        return Err(usage.into());
    }
    let method = match args[0].as_str() {
        "bdf" => Method::Bdf,
        "radau" => Method::Radau,
        "esdirk" => Method::Esdirk,
        "ros2" => Method::Ros2,
        _ => return Err(usage.into()),
    };
    let end: f64 = args[1].parse().map_err(|_| usage)?;
    let rtol: f64 = args
        .get(2)
        .map(String::as_str)
        .unwrap_or("1e-6")
        .parse()
        .map_err(|_| usage)?;
    let s = solve(
        &|t: f64, y: &[f64], f: &mut [f64]| f[0] = -1000. * (y[0] - t.cos()) - t.sin(),
        0.,
        end,
        &[1.],
        Options {
            method,
            rtol,
            atol: rtol * 1e-3,
            ..Options::default()
        },
    )
    .map_err(|e| format!("{e:?}"))?;
    println!("time,value,absolute_error,accepted,rejected,max_order");
    println!(
        "{end},{:.16e},{:.8e},{},{},{}",
        s.last()[0],
        (s.last()[0] - end.cos()).abs(),
        s.stats.accepted,
        s.stats.rejected,
        s.stats.max_order
    );
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
