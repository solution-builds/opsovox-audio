//! Loudness measurement to ITU-R BS.1770.
//!
//! Written from the recommendation rather than wrapped around a crate: the
//! K-weighting pre-filter comes from [`crate::filter`], the mean square of each
//! 400 ms gating block is accumulated here, and the two-stage gate (an absolute
//! −70 LUFS floor, then a −10 LU relative gate) produces the integrated
//! loudness.
//!
//! Phase 1 reports integrated and momentary loudness. Short-term (3 s) loudness,
//! loudness range and oversampled true peak are deliberately out of scope.

use crate::buffer::{AudioSpec, SampleBuffer};
use crate::error::{CoreError, Result};
use crate::filter::FilterChain;

/// The offset in the BS.1770 loudness equation, `L = -0.691 + 10 log10(sum G_i z_i)`.
pub const LUFS_OFFSET: f64 = -0.691;
/// Gating block length in seconds.
pub const BLOCK_SECS: f64 = 0.400;
/// Gating block overlap, as a fraction. 75% overlap means a 100 ms step.
pub const BLOCK_OVERLAP: f64 = 0.75;
/// The absolute gate, in LUFS.
pub const ABSOLUTE_GATE_LUFS: f64 = -70.0;
/// The relative gate, in LU below the ungated loudness.
pub const RELATIVE_GATE_LU: f64 = -10.0;

/// Per-channel weighting `G` from BS.1770 Table 3.
///
/// Left, right and centre count fully; the two surround channels are weighted
/// `+1.5 dB`. Channels beyond a 5.x layout, and the LFE, are not weighted into
/// the measurement, matching the recommendation's treatment of the LFE.
fn channel_weight(index: usize, channels: usize) -> f64 {
    const SURROUND: f64 = 1.41;
    match channels {
        // Mono and stereo: every channel counts fully.
        1 | 2 => 1.0,
        // 3.0 / 4.0 layouts: treat the extra channels as surrounds.
        3 => 1.0,
        4 => {
            if index < 2 {
                1.0
            } else {
                SURROUND
            }
        }
        // 5.0 and 5.1: L, R, C full; Ls, Rs weighted; LFE excluded.
        5 => {
            if index < 3 {
                1.0
            } else {
                SURROUND
            }
        }
        6 => match index {
            0..=2 => 1.0,
            3 => 0.0, // LFE
            _ => SURROUND,
        },
        // Anything wider is not specified here; count each channel once.
        _ => 1.0,
    }
}

/// Convert a weighted mean-square value into LKFS/LUFS.
fn power_to_lufs(power: f64) -> f64 {
    if power <= 0.0 {
        f64::NEG_INFINITY
    } else {
        LUFS_OFFSET + 10.0 * power.log10()
    }
}

/// What a finished measurement says about a stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessSummary {
    /// Gated integrated loudness, in LUFS. `None` if every block was gated out.
    pub integrated_lufs: Option<f64>,
    /// The loudest 400 ms block, in LUFS. `None` for silence.
    pub momentary_peak_lufs: Option<f64>,
    /// Largest absolute sample, in dBFS. `None` for digital silence.
    pub sample_peak_dbfs: Option<f64>,
    /// How many 400 ms blocks were measured.
    pub block_count: usize,
    /// How many blocks survived both gates.
    pub gated_block_count: usize,
}

impl LoudnessSummary {
    /// Gain, in dB, that would move this material to `target_lufs`.
    ///
    /// `None` when there is no measurable loudness to move.
    pub fn gain_to_reach(&self, target_lufs: f64) -> Option<f64> {
        self.integrated_lufs.map(|current| target_lufs - current)
    }
}

/// Streaming BS.1770 loudness meter.
///
/// Feed it buffers with [`LoudnessMeter::push`]; the gating blocks are
/// accumulated as samples arrive, so arbitrary buffer boundaries are fine.
#[derive(Debug)]
pub struct LoudnessMeter {
    spec: AudioSpec,
    filters: FilterChain,
    weights: Vec<f64>,
    /// Samples per 400 ms block.
    block_len: usize,
    /// Samples between block starts (100 ms at 75% overlap).
    step_len: usize,
    /// Running weighted sum of squares, one entry per in-flight block.
    partial_sums: std::collections::VecDeque<PartialBlock>,
    /// Frames seen so far.
    frames_seen: usize,
    /// Weighted mean square of each completed block.
    block_powers: Vec<f64>,
    peak: f32,
}

#[derive(Debug, Clone, Copy)]
struct PartialBlock {
    sum: f64,
    remaining: usize,
}

impl LoudnessMeter {
    /// Build a meter for the given stream shape.
    pub fn new(spec: AudioSpec) -> Result<Self> {
        let channels = spec.channel_count();
        let block_len = (spec.sample_rate as f64 * BLOCK_SECS).round() as usize;
        let step_len = (block_len as f64 * (1.0 - BLOCK_OVERLAP)).round() as usize;
        if block_len == 0 || step_len == 0 {
            return Err(CoreError::InvalidArgument(format!(
                "sample rate {} is too low to form a 400 ms gating block",
                spec.sample_rate
            )));
        }
        Ok(Self {
            spec,
            filters: FilterChain::k_weighting(spec.sample_rate, channels)?,
            weights: (0..channels).map(|i| channel_weight(i, channels)).collect(),
            block_len,
            step_len,
            partial_sums: std::collections::VecDeque::new(),
            frames_seen: 0,
            block_powers: Vec::new(),
            peak: 0.0,
        })
    }

    /// Measure a whole buffer in one call.
    pub fn measure(buffer: &SampleBuffer) -> Result<LoudnessSummary> {
        let mut meter = Self::new(buffer.spec())?;
        meter.push(buffer)?;
        Ok(meter.summary())
    }

    /// Integrated loudness of a whole buffer, in LUFS.
    pub fn measure_integrated(buffer: &SampleBuffer) -> Result<Option<f64>> {
        Ok(Self::measure(buffer)?.integrated_lufs)
    }

    /// Feed the meter more audio. The spec must match the one it was built with.
    pub fn push(&mut self, buffer: &SampleBuffer) -> Result<()> {
        if buffer.spec() != self.spec {
            return Err(CoreError::SpecMismatch {
                expected: self.spec,
                found: buffer.spec(),
            });
        }
        let channels = self.spec.channel_count();
        for frame in buffer.samples().chunks_exact(channels) {
            // A new block starts every `step_len` frames.
            if self.frames_seen % self.step_len == 0 {
                self.partial_sums.push_back(PartialBlock {
                    sum: 0.0,
                    remaining: self.block_len,
                });
            }

            let mut weighted = 0.0f64;
            for (channel, sample) in frame.iter().enumerate() {
                self.peak = self.peak.max(sample.abs());
                let filtered = self.filters.process_sample(channel, *sample) as f64;
                weighted += self.weights[channel] * filtered * filtered;
            }

            for block in &mut self.partial_sums {
                block.sum += weighted;
                block.remaining -= 1;
            }
            while self
                .partial_sums
                .front()
                .is_some_and(|block| block.remaining == 0)
            {
                let block = self.partial_sums.pop_front().expect("front was checked");
                self.block_powers.push(block.sum / self.block_len as f64);
            }

            self.frames_seen += 1;
        }
        Ok(())
    }

    /// Loudness of every completed 400 ms block, in LUFS.
    pub fn blocks(&self) -> Vec<f64> {
        self.block_powers
            .iter()
            .copied()
            .map(power_to_lufs)
            .collect()
    }

    /// Gated integrated loudness so far, in LUFS.
    pub fn integrated_lufs(&self) -> Option<f64> {
        let above_absolute: Vec<f64> = self
            .block_powers
            .iter()
            .copied()
            .filter(|p| power_to_lufs(*p) > ABSOLUTE_GATE_LUFS)
            .collect();
        if above_absolute.is_empty() {
            return None;
        }
        let ungated_mean = mean(&above_absolute);
        let relative_gate = power_to_lufs(ungated_mean) + RELATIVE_GATE_LU;
        let gated: Vec<f64> = above_absolute
            .into_iter()
            .filter(|p| power_to_lufs(*p) > relative_gate)
            .collect();
        if gated.is_empty() {
            return None;
        }
        Some(power_to_lufs(mean(&gated)))
    }

    /// The loudest completed 400 ms block so far, in LUFS.
    pub fn momentary_peak_lufs(&self) -> Option<f64> {
        self.block_powers
            .iter()
            .copied()
            .reduce(f64::max)
            .map(power_to_lufs)
            .filter(|l| l.is_finite())
    }

    /// Largest absolute sample seen so far, in dBFS.
    pub fn sample_peak_dbfs(&self) -> Option<f64> {
        if self.peak <= 0.0 {
            None
        } else {
            Some(20.0 * (self.peak as f64).log10())
        }
    }

    /// Everything measured so far, as one struct.
    pub fn summary(&self) -> LoudnessSummary {
        let integrated = self.integrated_lufs();
        LoudnessSummary {
            integrated_lufs: integrated,
            momentary_peak_lufs: self.momentary_peak_lufs(),
            sample_peak_dbfs: self.sample_peak_dbfs(),
            block_count: self.block_powers.len(),
            gated_block_count: self.gated_block_count(),
        }
    }

    fn gated_block_count(&self) -> usize {
        let above_absolute: Vec<f64> = self
            .block_powers
            .iter()
            .copied()
            .filter(|p| power_to_lufs(*p) > ABSOLUTE_GATE_LUFS)
            .collect();
        if above_absolute.is_empty() {
            return 0;
        }
        let relative_gate = power_to_lufs(mean(&above_absolute)) + RELATIVE_GATE_LU;
        above_absolute
            .into_iter()
            .filter(|p| power_to_lufs(*p) > relative_gate)
            .count()
    }

    /// Drop all history, keeping the configuration.
    pub fn reset(&mut self) {
        self.filters.reset();
        self.partial_sums.clear();
        self.frames_seen = 0;
        self.block_powers.clear();
        self.peak = 0.0;
    }
}

fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    /// A −20 dBFS 1 kHz sine measures −20 LUFS: the anchor case in BS.1770,
    /// where K-weighting is flat to within a fraction of a dB at 1 kHz.
    #[test]
    fn a_minus_twenty_dbfs_tone_measures_minus_twenty_lufs() {
        let amplitude = 10f32.powf(-20.0 / 20.0) * 2.0f32.sqrt();
        let buf = sine(SPEC_MONO_48K, 1_000.0, amplitude, 5.0);
        let lufs = LoudnessMeter::measure_integrated(&buf).unwrap().unwrap();
        assert!(
            (lufs - (-20.0)).abs() < 1.0,
            "1 kHz anchor measured {lufs} LUFS"
        );
    }

    #[test]
    fn stereo_is_three_decibels_louder_than_the_same_tone_in_mono() {
        let amplitude = 0.5;
        let mono = sine(SPEC_MONO_48K, 1_000.0, amplitude, 4.0);
        let stereo = sine(SPEC_STEREO_48K, 1_000.0, amplitude, 4.0);
        let mono_lufs = LoudnessMeter::measure_integrated(&mono).unwrap().unwrap();
        let stereo_lufs = LoudnessMeter::measure_integrated(&stereo).unwrap().unwrap();
        assert!(
            (stereo_lufs - mono_lufs - 3.01).abs() < 0.2,
            "mono {mono_lufs} vs stereo {stereo_lufs}"
        );
    }

    #[test]
    fn louder_material_measures_louder() {
        let quiet = sine(SPEC_MONO_48K, 1_000.0, 0.05, 3.0);
        let loud = sine(SPEC_MONO_48K, 1_000.0, 0.5, 3.0);
        let quiet_lufs = LoudnessMeter::measure_integrated(&quiet).unwrap().unwrap();
        let loud_lufs = LoudnessMeter::measure_integrated(&loud).unwrap().unwrap();
        // Ten times the amplitude is twenty decibels.
        assert!(
            (loud_lufs - quiet_lufs - 20.0).abs() < 0.3,
            "{quiet_lufs} -> {loud_lufs}"
        );
    }

    #[test]
    fn silence_is_gated_out_entirely() {
        let buf = SampleBuffer::silence(SPEC_MONO_48K, 48_000 * 2);
        let summary = LoudnessMeter::measure(&buf).unwrap();
        assert_eq!(summary.integrated_lufs, None);
        assert_eq!(summary.sample_peak_dbfs, None);
        assert_eq!(summary.gated_block_count, 0);
        assert!(summary.block_count > 0);
    }

    #[test]
    fn the_relative_gate_ignores_a_quiet_tail() {
        // Three seconds of tone followed by three seconds of near-silence: the
        // integrated value must stay close to the tone alone.
        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.5, 3.0);
        let mut padded = tone.clone();
        padded
            .append(&sine(SPEC_MONO_48K, 1_000.0, 0.0005, 3.0))
            .unwrap();
        let tone_only = LoudnessMeter::measure_integrated(&tone).unwrap().unwrap();
        let with_tail = LoudnessMeter::measure_integrated(&padded).unwrap().unwrap();
        assert!(
            (with_tail - tone_only).abs() < 0.5,
            "gate let the tail in: {tone_only} -> {with_tail}"
        );
    }

    #[test]
    fn pushing_in_pieces_matches_pushing_at_once() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.4, 2.0);
        let whole = LoudnessMeter::measure_integrated(&buf).unwrap().unwrap();

        let mut meter = LoudnessMeter::new(buf.spec()).unwrap();
        let frames = buf.frame_count();
        let mut start = 0;
        // Deliberately awkward chunk sizes that do not line up with blocks.
        for chunk in [777usize, 1_001, 13, 20_000] {
            let end = (start + chunk).min(frames);
            meter.push(&buf.slice_frames(start, end)).unwrap();
            start = end;
        }
        meter.push(&buf.slice_frames(start, frames)).unwrap();
        let in_pieces = meter.integrated_lufs().unwrap();
        assert!(
            (whole - in_pieces).abs() < 1e-6,
            "{whole} != {in_pieces} when fed in pieces"
        );
    }

    #[test]
    fn blocks_are_four_hundred_milliseconds_with_a_hundred_millisecond_step() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        let mut meter = LoudnessMeter::new(buf.spec()).unwrap();
        meter.push(&buf).unwrap();
        // One second of audio yields blocks starting at 0, 100, ..., 600 ms.
        assert_eq!(meter.blocks().len(), 7);
    }

    #[test]
    fn the_summary_reports_sample_peak_and_a_normalisation_gain() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 2.0);
        let summary = LoudnessMeter::measure(&buf).unwrap();
        let peak = summary.sample_peak_dbfs.unwrap();
        assert!((peak - (-6.02)).abs() < 0.1, "sample peak {peak} dBFS");
        let gain = summary.gain_to_reach(-16.0).unwrap();
        assert!(
            (gain - (-16.0 - summary.integrated_lufs.unwrap())).abs() < 1e-9,
            "gain {gain}"
        );
        assert!(summary.momentary_peak_lufs.unwrap() >= summary.integrated_lufs.unwrap() - 0.1);
    }

    #[test]
    fn a_mismatched_spec_is_refused() {
        let mut meter = LoudnessMeter::new(SPEC_MONO_48K).unwrap();
        let stereo = sine(SPEC_STEREO_48K, 1_000.0, 0.3, 0.5);
        assert!(meter.push(&stereo).is_err());
    }

    #[test]
    fn resetting_clears_the_measurement() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        let mut meter = LoudnessMeter::new(buf.spec()).unwrap();
        meter.push(&buf).unwrap();
        assert!(meter.integrated_lufs().is_some());
        meter.reset();
        assert_eq!(meter.integrated_lufs(), None);
        assert!(meter.blocks().is_empty());
    }

    #[test]
    fn surround_channels_carry_extra_weight() {
        assert_eq!(channel_weight(0, 6), 1.0);
        assert_eq!(channel_weight(3, 6), 0.0, "the LFE is excluded");
        assert_eq!(channel_weight(4, 6), 1.41);
        assert_eq!(channel_weight(0, 2), 1.0);
    }
}
