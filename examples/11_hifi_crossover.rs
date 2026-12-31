//! Two building blocks of an active loudspeaker: a 4th-order Linkwitz-Riley
//! crossover and a peak limiter. The program checks each band's level, the
//! flatness of their sum and the limiter's behaviour, and panics on a mismatch.
//! Non-finite input samples are treated as silence.
//!
//! `cargo run --release --example 11_hifi_crossover`

use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// Second-order IIR section, transposed direct form II.
#[derive(Clone, Copy)]
struct Biquad {
    b: [f64; 3],
    a: [f64; 2],
    z: [f64; 2],
}

impl Biquad {
    /// Butterworth low-pass or high-pass (RBJ Audio EQ Cookbook).
    fn butterworth(cutoff_hz: f64, sample_hz: f64, highpass: bool) -> Self {
        let w = TAU * cutoff_hz / sample_hz;
        let (cos, alpha) = (w.cos(), w.sin() * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let (b0, b1) = if highpass {
            ((1.0 + cos) / 2.0, -(1.0 + cos))
        } else {
            ((1.0 - cos) / 2.0, 1.0 - cos)
        };
        Self {
            b: [b0 / a0, b1 / a0, b0 / a0],
            a: [-2.0 * cos / a0, (1.0 - alpha) / a0],
            z: [0.0; 2],
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        // One NaN would otherwise stay in the filter state forever.
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.b[0] * x + self.z[0];
        self.z[0] = self.b[1] * x - self.a[0] * y + self.z[1];
        self.z[1] = self.b[2] * x - self.a[1] * y;
        y
    }
}

/// Sample-peak limiter: instant attack, exponential release. It does not catch
/// inter-sample (true) peaks.
struct Limiter {
    ceiling: f64,
    release: f64,
    gain: f64,
}

impl Limiter {
    /// `release` is per sample, so its time constant depends on the rate.
    fn process(&mut self, x: f64) -> f64 {
        let x = if x.is_finite() { x } else { 0.0 };
        let needed = (self.ceiling / x.abs()).min(1.0);
        self.gain = needed.min(1.0 - (1.0 - self.gain) * self.release);
        x * self.gain
    }
}

/// Magnitude of an impulse response at one frequency.
fn magnitude(h: &[f64], hz: f64, sample_hz: f64) -> f64 {
    let (re, im) = h.iter().enumerate().fold((0.0, 0.0), |(re, im), (n, &v)| {
        let phase = TAU * hz * n as f64 / sample_hz;
        (re + v * phase.cos(), im - v * phase.sin())
    });
    f64::hypot(re, im)
}

fn main() {
    let (fs, fc) = (48_000.0, 2_000.0);
    // Linkwitz-Riley 4 is the same Butterworth section applied twice.
    let mut low = [Biquad::butterworth(fc, fs, false); 2];
    let mut high = [Biquad::butterworth(fc, fs, true); 2];
    let (woofer, tweeter): (Vec<f64>, Vec<f64>) = (0..8192)
        .map(|n| {
            let x = if n == 0 { 1.0 } else { 0.0 };
            (
                low.iter_mut().fold(x, |v, f| f.process(v)),
                high.iter_mut().fold(x, |v, f| f.process(v)),
            )
        })
        .unzip();
    let sum: Vec<f64> = woofer.iter().zip(&tweeter).map(|(l, h)| l + h).collect();
    let level = |h: &[f64], hz| 20.0 * magnitude(h, hz, fs).log10();
    // A Linkwitz-Riley band is 6 dB down at the cutoff and falls 24 dB/octave.
    assert!((level(&woofer, fc) + 6.02).abs() < 0.01);
    assert!((level(&tweeter, fc) + 6.02).abs() < 0.01);
    assert!(level(&woofer, 4.0 * fc) < -45.0 && level(&tweeter, fc / 4.0) < -45.0);
    for hz in [50.0, 500.0, 2_000.0, 8_000.0, 18_000.0] {
        let db = level(&sum, hz);
        println!("woofer + tweeter at {hz:>7} Hz: {db:+.4} dB");
        assert!(db.abs() < 0.01, "the two bands must sum flat");
    }

    let mut limiter = Limiter {
        ceiling: 0.9,
        release: 0.999,
        gain: 1.0,
    };
    assert_eq!(limiter.process(0.5), 0.5, "quiet input must pass untouched");
    let peak = (0..4800)
        .map(|n| {
            limiter
                .process(2.0 * (TAU * 997.0 * f64::from(n) / fs).sin())
                .abs()
        })
        .fold(0.0, f64::max);
    println!("limiter peak for a +6 dBFS sine: {peak:.4}");
    assert!((peak - 0.9).abs() < 1e-12, "peak must sit at the ceiling");
    // A hard clipper would pass 0.5 untouched here; a limiter is still releasing.
    assert!(
        limiter.process(0.5).abs() < 0.5,
        "gain must release gradually"
    );
    for _ in 0..48_000 {
        limiter.process(0.0);
    }
    assert!(
        (limiter.process(0.5) - 0.5).abs() < 1e-9,
        "gain must recover"
    );
    assert_eq!(limiter.process(f64::NAN), 0.0);
    low[0].process(f64::NAN);
    assert!(
        low[0].process(1.0).is_finite(),
        "NaN must not stick in the filter"
    );
}
