//! Biquad filter primitives.
//!
//! A small, self-contained direct-form-I biquad with the usual RBJ "audio EQ
//! cookbook" designs, plus the two stages ITU-R BS.1770 K-weighting needs. It is
//! vendored rather than taken from a crate so that the loudness meter and the
//! denoiser share exactly one filter implementation.

use crate::buffer::SampleBuffer;
use crate::error::{CoreError, Result};
use std::f64::consts::PI;

/// A second-order IIR section with `a0` normalised to 1.
///
/// The difference equation is
/// `y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Biquad {
    /// Feed-forward coefficients.
    pub b0: f64,
    /// Feed-forward coefficient for `x[n-1]`.
    pub b1: f64,
    /// Feed-forward coefficient for `x[n-2]`.
    pub b2: f64,
    /// Feedback coefficient for `y[n-1]`.
    pub a1: f64,
    /// Feedback coefficient for `y[n-2]`.
    pub a2: f64,
    state: BiquadState,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct BiquadState {
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

/// `1/sqrt(2)`, the Butterworth Q that gives a maximally flat passband.
pub const BUTTERWORTH_Q: f64 = std::f64::consts::FRAC_1_SQRT_2;

impl Biquad {
    /// Build from already-normalised coefficients.
    pub fn from_coefficients(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            state: BiquadState::default(),
        }
    }

    /// A unity-gain pass-through, useful as an identity element.
    pub fn identity() -> Self {
        Self::from_coefficients(1.0, 0.0, 0.0, 0.0, 0.0)
    }

    fn check(sample_rate: u32, cutoff_hz: f64, q: f64) -> Result<()> {
        if sample_rate == 0 {
            return Err(CoreError::InvalidArgument("sample rate must be > 0".into()));
        }
        if !cutoff_hz.is_finite() || cutoff_hz <= 0.0 || cutoff_hz >= sample_rate as f64 / 2.0 {
            return Err(CoreError::InvalidArgument(format!(
                "cutoff {cutoff_hz} Hz must be in (0, {}) Hz",
                sample_rate as f64 / 2.0
            )));
        }
        if !q.is_finite() || q <= 0.0 {
            return Err(CoreError::InvalidArgument("Q must be > 0".into()));
        }
        Ok(())
    }

    /// Second-order high-pass (RBJ cookbook).
    pub fn highpass(sample_rate: u32, cutoff_hz: f64, q: f64) -> Result<Self> {
        Self::check(sample_rate, cutoff_hz, q)?;
        let w0 = 2.0 * PI * cutoff_hz / sample_rate as f64;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Ok(Self::from_coefficients(
            (1.0 + cos_w0) / 2.0 / a0,
            -(1.0 + cos_w0) / a0,
            (1.0 + cos_w0) / 2.0 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// Second-order low-pass (RBJ cookbook).
    pub fn lowpass(sample_rate: u32, cutoff_hz: f64, q: f64) -> Result<Self> {
        Self::check(sample_rate, cutoff_hz, q)?;
        let w0 = 2.0 * PI * cutoff_hz / sample_rate as f64;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Ok(Self::from_coefficients(
            (1.0 - cos_w0) / 2.0 / a0,
            (1.0 - cos_w0) / a0,
            (1.0 - cos_w0) / 2.0 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// Second-order notch, rejecting `centre_hz` (RBJ cookbook).
    pub fn notch(sample_rate: u32, centre_hz: f64, q: f64) -> Result<Self> {
        Self::check(sample_rate, centre_hz, q)?;
        let w0 = 2.0 * PI * centre_hz / sample_rate as f64;
        let (sin_w0, cos_w0) = w0.sin_cos();
        let alpha = sin_w0 / (2.0 * q);
        let a0 = 1.0 + alpha;
        Ok(Self::from_coefficients(
            1.0 / a0,
            -2.0 * cos_w0 / a0,
            1.0 / a0,
            -2.0 * cos_w0 / a0,
            (1.0 - alpha) / a0,
        ))
    }

    /// High-shelf of `gain_db` above `cutoff_hz`.
    ///
    /// Uses the shelving form given in BS.1770 Annex 1 rather than the RBJ
    /// variant, so that the K-weighting stage below reproduces the published
    /// 48 kHz coefficients exactly.
    pub fn high_shelf(sample_rate: u32, cutoff_hz: f64, q: f64, gain_db: f64) -> Result<Self> {
        Self::check(sample_rate, cutoff_hz, q)?;
        let k = (PI * cutoff_hz / sample_rate as f64).tan();
        let vh = 10f64.powf(gain_db / 20.0);
        // The exponent is the one that makes the +4 dB shelf match BS.1770's table.
        let vb = vh.powf(0.499_666_774_154_541_6);
        let k2 = k * k;
        let a0 = 1.0 + k / q + k2;
        Ok(Self::from_coefficients(
            (vh + vb * k / q + k2) / a0,
            2.0 * (k2 - vh) / a0,
            (vh - vb * k / q + k2) / a0,
            2.0 * (k2 - 1.0) / a0,
            (1.0 - k / q + k2) / a0,
        ))
    }

    /// Stage 1 of ITU-R BS.1770 K-weighting: the head-shadow high shelf.
    ///
    /// At 48 kHz this yields the coefficients tabulated in the recommendation
    /// (`b = [1.53512485958697, -2.69169618940638, 1.19839281085285]`,
    /// `a = [1, -1.69065929318241, 0.73248077421585]`).
    pub fn k_weighting_shelf(sample_rate: u32) -> Result<Self> {
        Self::high_shelf(
            sample_rate,
            1_681.974_450_955_533,
            0.707_175_236_955_419_6,
            3.999_843_853_973_347,
        )
    }

    /// Stage 2 of ITU-R BS.1770 K-weighting: the RLB high-pass.
    ///
    /// At 48 kHz this yields `b = [1, -2, 1]`,
    /// `a = [1, -1.99004745483398, 0.99007225036621]`.
    pub fn k_weighting_highpass(sample_rate: u32) -> Result<Self> {
        let q = 0.500_327_037_323_877_3;
        let f0 = 38.135_470_876_024_44;
        Self::check(sample_rate, f0, q)?;
        let k = (PI * f0 / sample_rate as f64).tan();
        let k2 = k * k;
        let denom = 1.0 + k / q + k2;
        Ok(Self::from_coefficients(
            1.0,
            -2.0,
            1.0,
            2.0 * (k2 - 1.0) / denom,
            (1.0 - k / q + k2) / denom,
        ))
    }

    /// Forget the filter's history, so the next sample is treated as the first.
    pub fn reset(&mut self) {
        self.state = BiquadState::default();
    }

    /// Filter one sample, advancing the internal state.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let x = x as f64;
        let s = &mut self.state;
        let y = self.b0 * x + self.b1 * s.x1 + self.b2 * s.x2 - self.a1 * s.y1 - self.a2 * s.y2;
        s.x2 = s.x1;
        s.x1 = x;
        s.y2 = s.y1;
        s.y1 = y;
        y as f32
    }

    /// Filter a contiguous mono slice in place.
    pub fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples {
            *s = self.process_sample(*s);
        }
    }

    /// Magnitude of the filter's frequency response at `freq_hz`, as a linear ratio.
    ///
    /// Handy in tests and for reporting; it does not touch the filter state.
    pub fn magnitude_at(&self, sample_rate: u32, freq_hz: f64) -> f64 {
        let w = 2.0 * PI * freq_hz / sample_rate as f64;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        ((num_re * num_re + num_im * num_im) / (den_re * den_re + den_im * den_im)).sqrt()
    }
}

/// A cascade of biquads, applied independently to each channel of a buffer.
///
/// Each channel keeps its own filter state, which is what makes this correct for
/// interleaved multi-channel audio.
#[derive(Debug, Clone)]
pub struct FilterChain {
    /// `stages[channel][section]`.
    stages: Vec<Vec<Biquad>>,
}

impl FilterChain {
    /// Build a chain that applies `sections` to each of `channels` channels.
    pub fn new(sections: &[Biquad], channels: usize) -> Self {
        Self {
            stages: vec![sections.to_vec(); channels],
        }
    }

    /// The BS.1770 K-weighting chain (shelf then high-pass) for `channels` channels.
    pub fn k_weighting(sample_rate: u32, channels: usize) -> Result<Self> {
        let sections = [
            Biquad::k_weighting_shelf(sample_rate)?,
            Biquad::k_weighting_highpass(sample_rate)?,
        ];
        Ok(Self::new(&sections, channels))
    }

    /// Reset every channel's history.
    pub fn reset(&mut self) {
        for channel in &mut self.stages {
            for section in channel {
                section.reset();
            }
        }
    }

    /// Filter one sample of one channel.
    #[inline]
    pub fn process_sample(&mut self, channel: usize, x: f32) -> f32 {
        let mut y = x;
        for section in &mut self.stages[channel] {
            y = section.process_sample(y);
        }
        y
    }

    /// Filter an interleaved buffer in place.
    pub fn process_buffer(&mut self, buffer: &mut SampleBuffer) -> Result<()> {
        let channels = buffer.spec().channel_count();
        if channels != self.stages.len() {
            return Err(CoreError::InvalidArgument(format!(
                "filter chain built for {} channels, buffer has {channels}",
                self.stages.len()
            )));
        }
        for frame in buffer.samples_mut().chunks_exact_mut(channels) {
            for (channel, sample) in frame.iter_mut().enumerate() {
                *sample = self.process_sample(channel, *sample);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, SPEC_MONO_48K};

    fn rms(samples: &[f32]) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
        (sum / samples.len() as f64).sqrt()
    }

    #[test]
    fn highpass_removes_dc_and_passes_a_kilohertz() {
        let mut hp = Biquad::highpass(48_000, 80.0, BUTTERWORTH_Q).unwrap();
        let mut dc = vec![1.0f32; 48_000];
        hp.process_in_place(&mut dc);
        // After the transient the output has to settle at zero.
        assert!(
            rms(&dc[24_000..]) < 1e-4,
            "dc leaked: {}",
            rms(&dc[24_000..])
        );

        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let mut filtered = tone.samples().to_vec();
        let mut hp = Biquad::highpass(48_000, 80.0, BUTTERWORTH_Q).unwrap();
        hp.process_in_place(&mut filtered);
        let ratio = rms(&filtered[4_800..]) / rms(&tone.samples()[4_800..]);
        assert!((ratio - 1.0).abs() < 0.02, "1 kHz was attenuated: {ratio}");
    }

    #[test]
    fn lowpass_passes_dc_and_rejects_the_top_octave() {
        let mut lp = Biquad::lowpass(48_000, 1_000.0, BUTTERWORTH_Q).unwrap();
        let mut dc = vec![1.0f32; 10_000];
        lp.process_in_place(&mut dc);
        assert!((dc[9_999] - 1.0).abs() < 1e-4);

        let tone = sine(SPEC_MONO_48K, 12_000.0, 0.5, 0.5);
        let mut filtered = tone.samples().to_vec();
        let mut lp = Biquad::lowpass(48_000, 1_000.0, BUTTERWORTH_Q).unwrap();
        lp.process_in_place(&mut filtered);
        assert!(rms(&filtered[4_800..]) < 0.05 * rms(&tone.samples()[4_800..]));
    }

    #[test]
    fn notch_kills_its_own_frequency_but_not_its_neighbours() {
        let mut notch = Biquad::notch(48_000, 1_000.0, 8.0).unwrap();
        let on_target = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let mut filtered = on_target.samples().to_vec();
        notch.process_in_place(&mut filtered);
        assert!(
            rms(&filtered[24_000..]) < 0.02 * rms(on_target.samples()),
            "notch did not reject 1 kHz"
        );

        let mut notch = Biquad::notch(48_000, 1_000.0, 8.0).unwrap();
        let off_target = sine(SPEC_MONO_48K, 4_000.0, 0.5, 1.0);
        let mut filtered = off_target.samples().to_vec();
        notch.process_in_place(&mut filtered);
        let ratio = rms(&filtered[24_000..]) / rms(&off_target.samples()[24_000..]);
        assert!((ratio - 1.0).abs() < 0.05, "notch ate 4 kHz too: {ratio}");
    }

    #[test]
    fn bad_designs_are_rejected() {
        assert!(Biquad::highpass(48_000, 0.0, 0.7).is_err());
        assert!(Biquad::highpass(48_000, 24_000.0, 0.7).is_err());
        assert!(Biquad::lowpass(48_000, 1_000.0, 0.0).is_err());
        assert!(Biquad::notch(0, 1_000.0, 0.7).is_err());
    }

    #[test]
    fn k_weighting_matches_the_published_48k_coefficients() {
        let shelf = Biquad::k_weighting_shelf(48_000).unwrap();
        for (got, want) in [
            (shelf.b0, 1.535_124_859_586_97),
            (shelf.b1, -2.691_696_189_406_38),
            (shelf.b2, 1.198_392_810_852_85),
            (shelf.a1, -1.690_659_293_182_41),
            (shelf.a2, 0.732_480_774_215_85),
        ] {
            assert!(
                (got - want).abs() < 1e-9,
                "shelf coefficient {got} != {want}"
            );
        }

        let hp = Biquad::k_weighting_highpass(48_000).unwrap();
        for (got, want) in [
            (hp.b0, 1.0),
            (hp.b1, -2.0),
            (hp.b2, 1.0),
            (hp.a1, -1.990_047_454_833_98),
            (hp.a2, 0.990_072_250_366_21),
        ] {
            assert!((got - want).abs() < 1e-9, "RLB coefficient {got} != {want}");
        }
    }

    #[test]
    fn k_weighting_shelf_lifts_the_high_end_by_four_decibels() {
        let shelf = Biquad::k_weighting_shelf(48_000).unwrap();
        let low = 20.0 * shelf.magnitude_at(48_000, 100.0).log10();
        let high = 20.0 * shelf.magnitude_at(48_000, 10_000.0).log10();
        assert!(low.abs() < 0.2, "shelf is not flat at 100 Hz: {low} dB");
        assert!(
            (high - 4.0).abs() < 0.2,
            "shelf is not +4 dB at 10 kHz: {high} dB"
        );
    }

    #[test]
    fn filter_chain_keeps_per_channel_state() {
        // A step on one channel must not disturb the other.
        let mut buffer =
            SampleBuffer::from_planes(&[vec![1.0; 2_000], vec![0.0; 2_000]], 48_000).unwrap();
        let mut chain =
            FilterChain::new(&[Biquad::highpass(48_000, 80.0, BUTTERWORTH_Q).unwrap()], 2);
        chain.process_buffer(&mut buffer).unwrap();
        assert!(buffer.channel(1).unwrap().iter().all(|s| *s == 0.0));
    }

    #[test]
    fn filter_chain_rejects_a_channel_count_mismatch() {
        let mut buffer = sine(SPEC_MONO_48K, 440.0, 0.3, 0.01);
        let mut chain = FilterChain::k_weighting(48_000, 2).unwrap();
        assert!(chain.process_buffer(&mut buffer).is_err());
    }
}
