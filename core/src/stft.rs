//! Short-time Fourier transform, shared by noise profiling and denoising.
//!
//! Analysis and synthesis both apply a Hann window and the overlap-add is
//! normalised by the accumulated squared window, so an analyse/synthesise round
//! trip reconstructs the input for any hop that overlaps at all (weighted
//! overlap-add). That keeps the transform usable for spectral modification, not
//! just measurement.

use crate::error::{CoreError, Result};
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// One frame's worth of spectrum: `fft_size / 2 + 1` complex bins.
pub type Spectrum = Vec<Complex32>;

/// A reusable STFT analyser/synthesiser for a fixed window and hop size.
pub struct Stft {
    fft_size: usize,
    hop_size: usize,
    window: Vec<f32>,
    forward: Arc<dyn Fft<f32>>,
    inverse: Arc<dyn Fft<f32>>,
}

impl std::fmt::Debug for Stft {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stft")
            .field("fft_size", &self.fft_size)
            .field("hop_size", &self.hop_size)
            .finish_non_exhaustive()
    }
}

impl Stft {
    /// Build an STFT with the given window length and hop, in samples.
    ///
    /// `fft_size` must be even and at least 8; `hop_size` must be in
    /// `(0, fft_size]`.
    pub fn new(fft_size: usize, hop_size: usize) -> Result<Self> {
        if fft_size < 8 || fft_size % 2 != 0 {
            return Err(CoreError::InvalidArgument(format!(
                "fft size {fft_size} must be even and >= 8"
            )));
        }
        if hop_size == 0 || hop_size > fft_size {
            return Err(CoreError::InvalidArgument(format!(
                "hop size {hop_size} must be in (0, {fft_size}]"
            )));
        }
        let mut planner = FftPlanner::new();
        Ok(Self {
            fft_size,
            hop_size,
            window: hann(fft_size),
            forward: planner.plan_fft_forward(fft_size),
            inverse: planner.plan_fft_inverse(fft_size),
        })
    }

    /// A 75%-overlap STFT, the default for spectral subtraction.
    pub fn with_fft_size(fft_size: usize) -> Result<Self> {
        Self::new(fft_size, fft_size / 4)
    }

    /// Window length in samples.
    #[inline]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Hop between successive frames, in samples.
    #[inline]
    pub fn hop_size(&self) -> usize {
        self.hop_size
    }

    /// Number of frequency bins per frame (`fft_size / 2 + 1`).
    #[inline]
    pub fn bin_count(&self) -> usize {
        self.fft_size / 2 + 1
    }

    /// Centre frequency of bin `bin` for a stream at `sample_rate`.
    pub fn bin_frequency(&self, bin: usize, sample_rate: u32) -> f64 {
        bin as f64 * sample_rate as f64 / self.fft_size as f64
    }

    /// How many frames [`Stft::analyze`] will produce for `len` samples.
    pub fn frame_count(&self, len: usize) -> usize {
        if len == 0 {
            0
        } else {
            // The signal is zero-padded by half a window at each end so that
            // every sample is covered by a whole number of windows.
            (len + self.fft_size) / self.hop_size + 1
        }
    }

    /// Analyse a mono signal into one spectrum per frame.
    pub fn analyze(&self, signal: &[f32]) -> Vec<Spectrum> {
        let frames = self.frame_count(signal.len());
        let pad = self.fft_size / 2;
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fft_size];
        let mut out = Vec::with_capacity(frames);
        for frame in 0..frames {
            let start = frame as isize * self.hop_size as isize - pad as isize;
            for (i, slot) in scratch.iter_mut().enumerate() {
                let idx = start + i as isize;
                let x = if idx < 0 || idx as usize >= signal.len() {
                    0.0
                } else {
                    signal[idx as usize]
                };
                *slot = Complex32::new(x * self.window[i], 0.0);
            }
            self.forward.process(&mut scratch);
            out.push(scratch[..self.bin_count()].to_vec());
        }
        out
    }

    /// Synthesise `len` samples from per-frame spectra, inverting [`Stft::analyze`].
    pub fn synthesize(&self, frames: &[Spectrum], len: usize) -> Vec<f32> {
        let pad = self.fft_size / 2;
        let mut acc = vec![0.0f32; len + 2 * self.fft_size];
        let mut norm = vec![0.0f32; len + 2 * self.fft_size];
        let mut scratch = vec![Complex32::new(0.0, 0.0); self.fft_size];
        let scale = 1.0 / self.fft_size as f32;

        for (frame_idx, spectrum) in frames.iter().enumerate() {
            // Rebuild the full conjugate-symmetric spectrum.
            let bins = spectrum.len();
            for (bin, slot) in scratch.iter_mut().enumerate() {
                *slot = if bin < bins {
                    spectrum[bin]
                } else {
                    spectrum[self.fft_size - bin].conj()
                };
            }
            self.inverse.process(&mut scratch);

            let start = frame_idx as isize * self.hop_size as isize - pad as isize;
            for (i, value) in scratch.iter().enumerate() {
                let idx = start + i as isize + pad as isize;
                if idx < 0 || idx as usize >= acc.len() {
                    continue;
                }
                let idx = idx as usize;
                let w = self.window[i];
                acc[idx] += value.re * scale * w;
                norm[idx] += w * w;
            }
        }

        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let idx = i + pad;
            let n = norm[idx];
            out.push(if n > 1e-8 { acc[idx] / n } else { 0.0 });
        }
        out
    }

    /// Analyse a mono signal into magnitude and phase, which is what the
    /// denoiser works with.
    pub fn analyze_polar(&self, signal: &[f32]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let frames = self.analyze(signal);
        let mut mags = Vec::with_capacity(frames.len());
        let mut phases = Vec::with_capacity(frames.len());
        for frame in &frames {
            mags.push(frame.iter().map(|c| c.norm()).collect());
            phases.push(frame.iter().map(|c| c.arg()).collect());
        }
        (mags, phases)
    }

    /// Rebuild a signal from magnitudes and phases produced by [`Stft::analyze_polar`].
    pub fn synthesize_polar(&self, mags: &[Vec<f32>], phases: &[Vec<f32>], len: usize) -> Vec<f32> {
        let frames: Vec<Spectrum> = mags
            .iter()
            .zip(phases)
            .map(|(m, p)| {
                m.iter()
                    .zip(p)
                    .map(|(m, p)| Complex32::from_polar(*m, *p))
                    .collect()
            })
            .collect();
        self.synthesize(&frames, len)
    }
}

/// A periodic Hann window of `len` samples.
pub fn hann(len: usize) -> Vec<f32> {
    (0..len)
        .map(|n| {
            let x = 2.0 * std::f64::consts::PI * n as f64 / len as f64;
            (0.5 - 0.5 * x.cos()) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, white_noise, SPEC_MONO_48K};

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn rejects_impossible_sizes() {
        assert!(Stft::new(4, 2).is_err());
        assert!(Stft::new(511, 128).is_err());
        assert!(Stft::new(512, 0).is_err());
        assert!(Stft::new(512, 1024).is_err());
        assert!(Stft::new(512, 128).is_ok());
    }

    #[test]
    fn round_trips_a_sine() {
        let stft = Stft::with_fft_size(1024).unwrap();
        let signal = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.2).into_samples();
        let frames = stft.analyze(&signal);
        let rebuilt = stft.synthesize(&frames, signal.len());
        assert_eq!(rebuilt.len(), signal.len());
        let err = max_abs_diff(&signal, &rebuilt);
        assert!(err < 1e-3, "round trip error {err}");
    }

    #[test]
    fn round_trips_white_noise() {
        let stft = Stft::with_fft_size(512).unwrap();
        let signal = white_noise(SPEC_MONO_48K, 0.3, 0.1, 7).into_samples();
        let rebuilt = stft.synthesize(&stft.analyze(&signal), signal.len());
        let err = max_abs_diff(&signal, &rebuilt);
        assert!(err < 1e-3, "round trip error {err}");
    }

    #[test]
    fn round_trips_through_polar_form() {
        let stft = Stft::with_fft_size(256).unwrap();
        let signal = sine(SPEC_MONO_48K, 440.0, 0.4, 0.05).into_samples();
        let (mags, phases) = stft.analyze_polar(&signal);
        let rebuilt = stft.synthesize_polar(&mags, &phases, signal.len());
        let err = max_abs_diff(&signal, &rebuilt);
        assert!(err < 1e-3, "polar round trip error {err}");
    }

    #[test]
    fn a_sine_concentrates_in_one_bin() {
        let stft = Stft::with_fft_size(2048).unwrap();
        let signal = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.2).into_samples();
        let (mags, _) = stft.analyze_polar(&signal);
        // Pick a frame well inside the signal.
        let frame = &mags[mags.len() / 2];
        let peak_bin = frame
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let freq = stft.bin_frequency(peak_bin, 48_000);
        assert!((freq - 1_000.0).abs() < 30.0, "peak landed at {freq} Hz");
    }

    #[test]
    fn an_empty_signal_produces_no_frames() {
        let stft = Stft::with_fft_size(256).unwrap();
        assert!(stft.analyze(&[]).is_empty());
        assert!(stft.synthesize(&[], 0).is_empty());
    }
}
