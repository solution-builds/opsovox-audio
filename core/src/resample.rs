//! Sample rate conversion, over `rubato`.

use crate::buffer::{AudioSpec, SampleBuffer};
use crate::error::{CoreError, Result};
use rubato::audioadapter::Adapter;
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};

/// Chunk size handed to the resampler. Any value works; this one keeps the
/// internal buffers small without making the per-chunk overhead matter.
const CHUNK_FRAMES: usize = 1024;

/// Resample `buffer` to `target_rate`, returning a new buffer.
///
/// A buffer already at the target rate is cloned, and an empty buffer simply
/// changes its declared rate.
pub fn resample(buffer: &SampleBuffer, target_rate: u32) -> Result<SampleBuffer> {
    if target_rate == 0 {
        return Err(CoreError::InvalidArgument(
            "target sample rate must be > 0".into(),
        ));
    }
    let spec = buffer.spec();
    if spec.sample_rate == target_rate {
        return Ok(buffer.clone());
    }
    let channels = spec.channel_count();
    let frames = buffer.frame_count();
    let out_spec = AudioSpec::new(target_rate, spec.channels)?;
    if frames == 0 {
        return Ok(SampleBuffer::empty(out_spec));
    }

    let mut resampler = Fft::<f32>::new(
        spec.sample_rate as usize,
        target_rate as usize,
        CHUNK_FRAMES,
        channels,
        FixedSync::Both,
    )
    .map_err(|e| CoreError::Resample(e.to_string()))?;

    let input = InterleavedSlice::new(buffer.samples(), channels, frames)
        .map_err(|e| CoreError::Resample(e.to_string()))?;
    let output = resampler
        .process_all(&input, frames, None)
        .map_err(|e| CoreError::Resample(e.to_string()))?;

    let out_frames = output.frames();
    let mut samples = output.take_data();
    samples.truncate(out_frames * channels);
    SampleBuffer::new(samples, out_spec)
}

/// Resample only if needed, so callers can write one unconditional line.
pub fn resample_if_needed(buffer: &SampleBuffer, target_rate: Option<u32>) -> Result<SampleBuffer> {
    match target_rate {
        Some(rate) if rate != buffer.spec().sample_rate => resample(buffer, rate),
        _ => Ok(buffer.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loudness::LoudnessMeter;
    use crate::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn downsampling_changes_the_rate_and_the_length() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let out = resample(&buf, 24_000).unwrap();
        assert_eq!(out.spec().sample_rate, 24_000);
        assert_eq!(out.spec().channels, 1);
        let frames = out.frame_count() as f64;
        assert!(
            (frames - 24_000.0).abs() < 64.0,
            "expected about 24000 frames, got {frames}"
        );
    }

    #[test]
    fn upsampling_preserves_loudness() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 2.0);
        let before = LoudnessMeter::measure_integrated(&buf).unwrap().unwrap();
        let out = resample(&buf, 96_000).unwrap();
        assert_eq!(out.spec().sample_rate, 96_000);
        let after = LoudnessMeter::measure_integrated(&out).unwrap().unwrap();
        assert!(
            (after - before).abs() < 0.5,
            "loudness drifted: {before} -> {after}"
        );
    }

    #[test]
    fn channels_stay_independent_through_a_rate_change() {
        let buf = SampleBuffer::from_planes(
            &[
                sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.5).into_samples(),
                vec![0.0; 24_000],
            ],
            48_000,
        )
        .unwrap();
        let out = resample(&buf, 44_100).unwrap();
        assert_eq!(out.spec().channels, 2);
        let silent = out.channel(1).unwrap();
        let rms = (silent.iter().map(|s| s * s).sum::<f32>() / silent.len() as f32).sqrt();
        assert!(rms < 1e-4, "the silent channel picked up signal: {rms}");
    }

    #[test]
    fn the_same_rate_is_a_cheap_clone() {
        let buf = sine(SPEC_STEREO_48K, 440.0, 0.3, 0.1);
        assert_eq!(resample(&buf, 48_000).unwrap(), buf);
    }

    #[test]
    fn an_empty_buffer_just_changes_rate() {
        let empty = SampleBuffer::empty(SPEC_MONO_48K);
        let out = resample(&empty, 16_000).unwrap();
        assert!(out.is_empty());
        assert_eq!(out.spec().sample_rate, 16_000);
    }

    #[test]
    fn a_zero_target_rate_is_refused() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.3, 0.01);
        assert!(resample(&buf, 0).is_err());
    }

    #[test]
    fn resample_if_needed_skips_the_work() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.3, 0.01);
        assert_eq!(resample_if_needed(&buf, None).unwrap(), buf);
        assert_eq!(resample_if_needed(&buf, Some(48_000)).unwrap(), buf);
        assert_eq!(
            resample_if_needed(&buf, Some(24_000))
                .unwrap()
                .spec()
                .sample_rate,
            24_000
        );
    }
}
