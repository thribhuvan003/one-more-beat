//! The few numeric kernels the model needs, written so the compiler can use SIMD without unsafe code.

use std::f64::consts::PI;

/// Weights stored one input at a time, so multiplying is a run of `out += x * column`.
pub struct Matrix {
    pub outs: usize,
    pub cols: Vec<f32>,
}

impl Matrix {
    /// out += M x, four columns per pass.
    pub fn add_to(&self, x: &[f32], out: &mut [f32]) {
        let n = self.outs;
        let out = &mut out[..n];
        let mut x4 = x.chunks_exact(4);
        let mut c4 = self.cols.chunks_exact(4 * n);
        for (x, c) in (&mut x4).zip(&mut c4) {
            let (a, c) = c.split_at(n);
            let (b, c) = c.split_at(n);
            let (c, d) = c.split_at(n);
            for i in 0..n {
                out[i] += x[0] * a[i] + x[1] * b[i] + x[2] * c[i] + x[3] * d[i];
            }
        }
        for (x, c) in x4.remainder().iter().zip(c4.remainder().chunks_exact(n)) {
            for i in 0..n {
                out[i] += x * c[i];
            }
        }
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub const WIN: usize = 400;
pub const N: usize = 512;
pub const MELS: usize = 64;

/// 512-point FFT plus the mel bank. Two real windows share one complex transform.
pub struct Mel {
    window: Vec<f32>,
    twiddle: Vec<(f32, f32)>,
    /// Per mel band: first FFT bin and its weights. The bank is mostly zeros.
    bands: Vec<(usize, Vec<f32>)>,
}

impl Mel {
    pub fn new() -> Self {
        let window = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / 399.0).cos()).map(|v| v as f32).collect();
        let twiddle = (0..N / 2)
            .map(|k| (-2.0 * PI * k as f64 / N as f64).sin_cos())
            .map(|(s, c)| (c as f32, s as f32))
            .collect();
        let top = 2595.0 * (1.0f64 + 8000.0 / 700.0).log10();
        let edge = |i: usize| 700.0 * (10f64.powf(top * i as f64 / (MELS + 1) as f64 / 2595.0) - 1.0);
        let bands = (0..MELS)
            .map(|m| {
                let (lo, mid, hi) = (edge(m), edge(m + 1), edge(m + 2));
                let weight = |k: usize| {
                    let f = k as f64 * 16000.0 / N as f64;
                    ((f - lo) / (mid - lo)).min((hi - f) / (hi - mid)).max(0.0) as f32
                };
                let first = (0..=N / 2).find(|&k| weight(k) > 0.0).unwrap_or(0);
                (first, (first..=N / 2).map(weight).take_while(|&w| w > 0.0).collect())
            })
            .collect();
        Mel { window, twiddle, bands }
    }

    /// Log-mel of two 400-sample windows, written one after the other into `out` (128 numbers).
    pub fn pair(&self, a: &[f32], b: &[f32], out: &mut [f32]) {
        let (mut re, mut im) = ([0f32; N], [0f32; N]);
        for i in 0..WIN {
            let j = (i as u32).reverse_bits() as usize >> 23;
            re[j] = a[i] * self.window[i];
            im[j] = b[i] * self.window[i];
        }
        self.fft(&mut re, &mut im);
        // Split the transform of a + ib into the power of a and the power of b.
        let (mut pa, mut pb) = ([0f32; N / 2 + 1], [0f32; N / 2 + 1]);
        for k in 0..=N / 2 {
            let m = (N - k) % N;
            let (sr, si) = (re[k] + re[m], im[k] - im[m]);
            let (dr, di) = (im[k] + im[m], re[m] - re[k]);
            pa[k] = 0.25 * (sr * sr + si * si);
            pb[k] = 0.25 * (dr * dr + di * di);
        }
        for (power, out) in [pa, pb].iter().zip(out.chunks_exact_mut(MELS)) {
            for ((first, w), o) in self.bands.iter().zip(out) {
                *o = (w.iter().zip(&power[*first..]).map(|(w, p)| w * p).sum::<f32>() + 1e-6).ln();
            }
        }
    }

    fn fft(&self, re: &mut [f32; N], im: &mut [f32; N]) {
        let mut half = 1;
        while half < N {
            let stride = N / (2 * half);
            for start in (0..N).step_by(2 * half) {
                for k in 0..half {
                    let (c, s) = self.twiddle[k * stride];
                    let (i, j) = (start + k, start + k + half);
                    let (r, t) = (re[j] * c - im[j] * s, re[j] * s + im[j] * c);
                    (re[j], im[j]) = (re[i] - r, im[i] - t);
                    (re[i], im[i]) = (re[i] + r, im[i] + t);
                }
            }
            half *= 2;
        }
    }
}
