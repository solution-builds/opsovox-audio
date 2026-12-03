//! Synthetic signal generators for tests and examples.
//!
//! Every test in this workspace builds its own input from these helpers, so no
//! fixture files are needed. They are public because `opsovox-audio-engine`'s
//! tests want the same signals.

use crate::buffer::{AudioSpec, SampleBuffer};

/// Mono at 48 kHz, the default shape for tests.
pub const SPEC_MONO_48K: AudioSpec = AudioSpec {
    sample_rate: 48_000,
    channels: 1,
};

/// Stereo at 48 kHz.
pub const SPEC_STEREO_48K: AudioSpec = AudioSpec {
    sample_rate: 48_000,
    channels: 2,
};

/// A sine wave of `amplitude` at `freq_hz`, `secs` long, identical in every channel.
pub fn sine(spec: AudioSpec, freq_hz: f64, amplitude: f32, secs: f64) -> SampleBuffer {
    let frames = (spec.sample_rate as f64 * secs).round() as usize;
    let step = 2.0 * std::f64::consts::PI * freq_hz / spec.sample_rate as f64;
    let mut samples = Vec::with_capacity(frames * spec.channel_count());
    for frame in 0..frames {
        let value = (amplitude as f64 * (step * frame as f64).sin()) as f32;
        for _ in 0..spec.channel_count() {
            samples.push(value);
        }
    }
    SampleBuffer::new(samples, spec).expect("generated samples are frame-aligned")
}

/// Uniform white noise in `[-amplitude, amplitude]`, `secs` long.
///
/// Uses a small deterministic generator so that tests do not depend on an RNG
/// crate and never flake. Each channel gets its own stream.
pub fn white_noise(spec: AudioSpec, amplitude: f32, secs: f64, seed: u64) -> SampleBuffer {
    let frames = (spec.sample_rate as f64 * secs).round() as usize;
    let mut rng = Xorshift64::new(seed);
    let mut samples = Vec::with_capacity(frames * spec.channel_count());
    for _ in 0..frames {
        for _ in 0..spec.channel_count() {
            samples.push(rng.next_bipolar() * amplitude);
        }
    }
    SampleBuffer::new(samples, spec).expect("generated samples are frame-aligned")
}

/// `signal` with `noise` added sample for sample, truncated to the shorter of the two.
///
/// Panics if the specs differ: in a test that is a mistake worth stopping for.
pub fn mix(signal: &SampleBuffer, noise: &SampleBuffer) -> SampleBuffer {
    assert_eq!(signal.spec(), noise.spec(), "mix needs matching specs");
    let len = signal.samples().len().min(noise.samples().len());
    let samples = signal.samples()[..len]
        .iter()
        .zip(&noise.samples()[..len])
        .map(|(a, b)| a + b)
        .collect();
    SampleBuffer::new(samples, signal.spec()).expect("mixed samples are frame-aligned")
}

/// `buffer` with `secs` of digital silence in front of it.
pub fn with_leading_silence(buffer: &SampleBuffer, secs: f64) -> SampleBuffer {
    let frames = (buffer.spec().sample_rate as f64 * secs).round() as usize;
    let mut out = SampleBuffer::silence(buffer.spec(), frames);
    out.append(buffer).expect("specs match");
    out
}

/// A sine hard-clipped at `ceiling`, which is what a too-hot recording looks like.
pub fn clipped_sine(
    spec: AudioSpec,
    freq_hz: f64,
    amplitude: f32,
    secs: f64,
    ceiling: f32,
) -> SampleBuffer {
    let mut buf = sine(spec, freq_hz, amplitude, secs);
    for sample in buf.samples_mut() {
        *sample = sample.clamp(-ceiling, ceiling);
    }
    buf
}

/// Signal-to-noise ratio of `signal` against `reference`, in dB.
///
/// `reference` is the clean signal; the difference between the two is treated as
/// the error. Useful for asserting that a denoiser actually helped.
pub fn snr_db(signal: &SampleBuffer, reference: &SampleBuffer) -> f64 {
    let len = signal.samples().len().min(reference.samples().len());
    let mut signal_power = 0.0f64;
    let mut error_power = 0.0f64;
    for (s, r) in signal.samples()[..len]
        .iter()
        .zip(&reference.samples()[..len])
    {
        let r = *r as f64;
        let e = *s as f64 - r;
        signal_power += r * r;
        error_power += e * e;
    }
    if error_power <= 0.0 {
        return f64::INFINITY;
    }
    10.0 * (signal_power / error_power).log10()
}

/// A tiny xorshift generator, so tests are reproducible without a dependency.
#[derive(Debug, Clone)]
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    /// Seed the generator. A zero seed is replaced, since xorshift cannot leave it.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    /// The next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// The next value in `[-1, 1)`.
    pub fn next_bipolar(&mut self) -> f32 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (unit * 2.0 - 1.0) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sine_has_the_amplitude_it_was_asked_for() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1);
        assert!((buf.peak() - 0.5).abs() < 1e-3);
    }

    #[test]
    fn noise_is_bounded_and_reproducible() {
        let a = white_noise(SPEC_MONO_48K, 0.25, 0.01, 42);
        let b = white_noise(SPEC_MONO_48K, 0.25, 0.01, 42);
        assert_eq!(a, b);
        assert!(a.peak() <= 0.25);
        let different = white_noise(SPEC_MONO_48K, 0.25, 0.01, 43);
        assert_ne!(a, different);
    }

    #[test]
    fn uniform_noise_has_the_expected_rms() {
        let amplitude = 0.3f32;
        let noise = white_noise(SPEC_MONO_48K, amplitude, 1.0, 5);
        // RMS of a uniform distribution over [-a, a] is a / sqrt(3).
        let expected = amplitude / 3f32.sqrt();
        assert!((noise.rms() - expected).abs() < 0.01 * expected.max(1e-6) + 0.005);
    }

    #[test]
    fn clipping_flattens_the_peaks() {
        let buf = clipped_sine(SPEC_MONO_48K, 1_000.0, 1.0, 0.05, 0.5);
        assert!((buf.peak() - 0.5).abs() < 1e-6);
        let at_ceiling = buf.samples().iter().filter(|s| s.abs() >= 0.4999).count();
        assert!(at_ceiling > 100, "expected a flat top, found {at_ceiling}");
    }

    #[test]
    fn snr_is_infinite_for_an_identical_signal_and_falls_as_noise_is_added() {
        let clean = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.2);
        assert!(snr_db(&clean, &clean).is_infinite());
        let a_little = mix(&clean, &white_noise(SPEC_MONO_48K, 0.01, 0.2, 1));
        let a_lot = mix(&clean, &white_noise(SPEC_MONO_48K, 0.2, 0.2, 1));
        assert!(snr_db(&a_little, &clean) > snr_db(&a_lot, &clean));
    }

    #[test]
    fn leading_silence_is_added_in_front() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.4, 0.1);
        let padded = with_leading_silence(&buf, 0.5);
        assert_eq!(padded.frame_count(), buf.frame_count() + 24_000);
        assert!(padded.samples()[..24_000].iter().all(|s| *s == 0.0));
    }
}
