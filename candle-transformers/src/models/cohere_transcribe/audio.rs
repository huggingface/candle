//! Cohere Transcribe's log-mel features and long-audio splitting, following
//! `CohereAsrFeatureExtractor` in transformers (with dither off: it adds seeded random noise
//! of amplitude 1e-5, which makes no practical difference).

pub const SAMPLE_RATE: usize = 16_000;
pub const HOP: usize = 160;
pub const N_FFT: usize = 512;
pub const WIN_LENGTH: usize = 400;
const PREEMPHASIS: f32 = 0.97;
const LOG_GUARD: f32 = 1.0 / (1 << 24) as f32; // 2^-24
const NORM_EPS: f32 = 1e-5;
/// Chunks are at most this long...
pub const MAX_CLIP_SECS: f64 = 35.0;
/// ...and the split point is the quietest spot in the last this-many seconds of a chunk.
const BOUNDARY_SECS: f64 = 5.0;
const ENERGY_WINDOW: usize = 1600;

/// Normalized log-mel features, row-major (frames, n_mels). `filters` is the checkpoint's
/// `preprocessor.featurizer.fb`, (n_mels, 257); `window` its 400-sample Hann window.
pub fn log_mel(
    samples: &[f32],
    filters: &[f32],
    n_mels: usize,
    window: &[f32],
) -> (Vec<f32>, usize) {
    let n_bins = N_FFT / 2 + 1;
    // Frames that cover real audio; the reference masks out the extra one `center=True` adds.
    let frames = samples.len() / HOP;
    if frames == 0 {
        return (Vec::new(), 0);
    }

    // Pre-emphasis, then zero-pad n_fft/2 on each side (torch.stft center=True, constant pad).
    let mut x = vec![0f32; samples.len() + N_FFT];
    x[N_FFT / 2] = samples[0];
    for i in 1..samples.len() {
        x[N_FFT / 2 + i] = samples[i] - PREEMPHASIS * samples[i - 1];
    }
    // The window is centred in the n_fft frame.
    let mut win = vec![0f32; N_FFT];
    let off = (N_FFT - window.len()) / 2;
    win[off..off + window.len()].copy_from_slice(window);

    let fft = Fft::new(N_FFT);
    let mut re = vec![0f32; N_FFT];
    let mut im = vec![0f32; N_FFT];
    let mut power = vec![0f32; n_bins];
    let mut mel = vec![0f32; frames * n_mels];
    for f in 0..frames {
        let start = f * HOP;
        for i in 0..N_FFT {
            re[i] = x[start + i] * win[i];
            im[i] = 0.0;
        }
        fft.forward(&mut re, &mut im);
        for (k, p) in power.iter_mut().enumerate() {
            *p = re[k] * re[k] + im[k] * im[k];
        }
        for m in 0..n_mels {
            let row = &filters[m * n_bins..(m + 1) * n_bins];
            let e: f32 = row.iter().zip(&power).map(|(w, p)| w * p).sum();
            mel[f * n_mels + m] = (e + LOG_GUARD).ln();
        }
    }

    // Per-mel-bin mean/std normalization over the frames (std with n - 1).
    for m in 0..n_mels {
        let mean = (0..frames).map(|f| mel[f * n_mels + m]).sum::<f32>() / frames as f32;
        let var = (0..frames)
            .map(|f| (mel[f * n_mels + m] - mean).powi(2))
            .sum::<f32>()
            / (frames.saturating_sub(1)).max(1) as f32;
        let std = var.sqrt() + NORM_EPS;
        for f in 0..frames {
            let v = &mut mel[f * n_mels + m];
            *v = (*v - mean) / std;
        }
    }
    (mel, frames)
}

/// In-place iterative radix-2 FFT for a fixed power-of-two size.
struct Fft {
    n: usize,
    /// cos/sin of -2πk/n for k < n/2, computed in f64.
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl Fft {
    fn new(n: usize) -> Self {
        assert!(n.is_power_of_two());
        let (cos, sin) = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                (a.cos() as f32, a.sin() as f32)
            })
            .unzip();
        Self { n, cos, sin }
    }

    fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if j > i {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = n / len;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = (self.cos[k * step], self.sin[k * step]);
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = re[b] * wr - im[b] * wi;
                    let ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr;
                    im[b] = im[a] - ti;
                    re[a] += tr;
                    im[a] += ti;
                }
            }
            len *= 2;
        }
    }
}

/// Split long audio into chunks of at most 35 s, each cut at the quietest 100 ms in its last
/// 5 s. Audio up to 30 s is one chunk. Returns (start, end) sample ranges.
pub fn split_chunks(samples: &[f32]) -> Vec<(usize, usize)> {
    let total = samples.len();
    let chunk = (MAX_CLIP_SECS * SAMPLE_RATE as f64).round() as usize;
    let context = (BOUNDARY_SECS * SAMPLE_RATE as f64).round() as usize;
    if total as f64 / SAMPLE_RATE as f64 <= MAX_CLIP_SECS - BOUNDARY_SECS || total <= chunk {
        return vec![(0, total)];
    }
    let mut out = Vec::new();
    let mut idx = 0;
    while idx < total {
        if idx + chunk >= total {
            out.push((idx, total));
            break;
        }
        let search_start = idx.max(idx + chunk - context);
        let search_end = (idx + chunk).min(total);
        let split = if search_end <= search_start {
            idx + chunk
        } else {
            quietest(samples, search_start, search_end)
        };
        let split = split.clamp(idx + 1, total);
        out.push((idx, split));
        idx = split;
    }
    out.retain(|(s, e)| e > s);
    out
}

fn quietest(samples: &[f32], start: usize, end: usize) -> usize {
    let seg = &samples[start..end];
    if seg.len() <= ENERGY_WINDOW {
        return (start + end) / 2;
    }
    let mut best = (f32::INFINITY, start);
    let mut i = 0;
    while i < seg.len() - ENERGY_WINDOW {
        let w = &seg[i..i + ENERGY_WINDOW];
        let e = (w.iter().map(|x| x * x).sum::<f32>() / ENERGY_WINDOW as f32).sqrt();
        if e < best.0 {
            best = (e, start + i);
        }
        i += ENERGY_WINDOW;
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_direct_dft() {
        let n = 512;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i * 7919) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let (mut re, mut im) = (x.clone(), vec![0f32; n]);
        Fft::new(n).forward(&mut re, &mut im);
        for k in [0, 1, 37, 255, 256, 400] {
            let (mut dr, mut di) = (0f64, 0f64);
            for (t, &v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                dr += v as f64 * a.cos();
                di += v as f64 * a.sin();
            }
            assert!(
                (re[k] as f64 - dr).abs() < 1e-3 && (im[k] as f64 - di).abs() < 1e-3,
                "bin {k}"
            );
        }
    }
}
