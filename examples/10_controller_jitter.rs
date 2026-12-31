//! Measures the time between input reports of a game controller on Linux.
//!
//! `cargo run --release --example 10_controller_jitter -- /dev/hidrawN [report-id-in-hex]`
//!
//! Keep moving a stick while it runs: some controllers only report changes,
//! and the program waits until it has all its samples or the device goes away.
//! Reading the device usually needs a udev rule or `sudo`.
//!
//! What is measured is the time between `read()` returns. Every report counts,
//! unless a report ID is given: only devices that number their reports put it
//! in the first byte, and there it keeps command replies out of the figures.
//! The time includes host scheduling, and it cannot tell a delayed
//! report from a lost one: treat it as a coarse probe.

use std::{fs::File, io::Read, time::Instant};

const REPORTS: usize = 1000;

/// Nearest-rank percentile of a sorted, non-empty slice.
fn percentile(sorted: &[f64], p: usize) -> f64 {
    sorted[(sorted.len() * p).div_ceil(100).saturating_sub(1)]
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: 10_controller_jitter /dev/hidrawN [report-id-in-hex]");
        return Ok(());
    };
    let wanted = match args.next() {
        Some(hex) => match u8::from_str_radix(hex.trim_start_matches("0x"), 16) {
            Ok(id) => Some(id),
            Err(_) => {
                eprintln!("not a report ID: {hex}");
                return Ok(());
            }
        },
        None => None,
    };
    let mut device = File::open(path)?;
    let mut report = [0u8; 1024];
    let mut arrivals: Vec<(u8, Instant)> = Vec::with_capacity(REPORTS + 1);
    while arrivals.len() <= REPORTS {
        // hidraw returns one report per read, and an error on disconnect:
        // either way, keep what was already collected.
        match device.read(&mut report) {
            Ok(0) => break,
            Ok(_) => arrivals.push((report[0], Instant::now())),
            Err(error) => {
                eprintln!("stopped: {error}");
                break;
            }
        }
    }
    let times: Vec<Instant> = arrivals
        .iter()
        .filter(|a| wanted.is_none_or(|id| a.0 == id))
        .map(|a| a.1)
        .collect();
    let mut gaps: Vec<f64> = times
        .windows(2)
        .map(|w| (w[1] - w[0]).as_secs_f64() * 1e3)
        .collect();
    if gaps.is_empty() {
        eprintln!("not enough reports received");
        return Ok(());
    }
    let rate = 1e3 * gaps.len() as f64 / gaps.iter().sum::<f64>();
    gaps.sort_by(f64::total_cmp);
    println!("{} intervals, {rate:.1} per second", gaps.len());
    println!("min  {:.2} ms", gaps[0]);
    for p in [50, 95, 99, 100] {
        println!("p{p:<3} {:.2} ms", percentile(&gaps, p));
    }
    Ok(())
}
