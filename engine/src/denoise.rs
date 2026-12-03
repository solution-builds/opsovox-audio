//! The denoise stage: STFT spectral subtraction against a measured noise floor.
//!
//! Each channel is transformed with [`opsovox_core::Stft`], the profile's per-bin
//! magnitude is subtracted from each frame's magnitude with an over-subtraction
//! factor, the result is held above a spectral floor so that the residual is
//! shaped noise rather than silence, and magnitudes are smoothed across frames
//! to keep the subtraction from producing "musical noise". Phase is untouched.

use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;
use opsovox_core::noise::{NoiseEstimateOptions, NoiseProfile};
use opsovox_core::stft::Stft;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "denoise";

/// How hard to denoise.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DenoiseOptions {
    /// Over-subtraction factor `alpha`. `1.0` subtracts exactly the measured
    /// floor; higher values cut more noise at the cost of dulling the signal.
    pub over_subtraction: f32,
    /// Spectral floor `beta`, as a fraction of the measured noise magnitude.
    /// What is left where subtraction would have gone negative.
    pub spectral_floor: f32,
    /// How much of the previous frame's magnitude to carry forward, in `[0, 1)`.
    /// Suppresses musical noise.
    pub smoothing: f32,
    /// Analysis window, in samples. Must be even and at least 8.
    pub fft_size: usize,
}

impl Default for DenoiseOptions {
    fn default() -> Self {
        Self {
            over_subtraction: 1.5,
            spectral_floor: 0.05,
            smoothing: 0.5,
            fft_size: 1024,
        }
    }
}

impl DenoiseOptions {
    /// A gentler setting, for music, where dulling the signal is the bigger risk.
    pub fn gentle() -> Self {
        Self {
            over_subtraction: 1.0,
            spectral_floor: 0.2,
            smoothing: 0.6,
            ..Default::default()
        }
    }

    /// A harder setting, for speech recorded in a noisy room.
    pub fn aggressive() -> Self {
        Self {
            over_subtraction: 2.2,
            spectral_floor: 0.02,
            smoothing: 0.4,
            ..Default::default()
        }
    }

    fn validate(&self) -> Result<()> {
        if !self.over_subtraction.is_finite() || self.over_subtraction < 0.0 {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "over-subtraction must be >= 0",
            ));
        }
        if !(0.0..=1.0).contains(&self.spectral_floor) {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "spectral floor must be in [0, 1]",
            ));
        }
        if !(0.0..1.0).contains(&self.smoothing) {
            return Err(EngineError::invalid(
                STAGE_NAME,
                "smoothing must be in [0, 1)",
            ));
        }
        Ok(())
    }
}

/// Subtract `profile` from `buffer` in place.
///
/// Returns what to record in the report. A profile that measured nothing, or a
/// buffer shorter than one analysis window, leaves the audio alone.
pub fn denoise(
    buffer: &mut SampleBuffer,
    profile: &NoiseProfile,
    options: DenoiseOptions,
) -> Result<StageOutcome> {
    options.validate()?;

    if profile.is_empty() {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            "the noise profile is empty, so there is nothing to subtract",
        ));
    }
    if profile.sample_rate() != buffer.spec().sample_rate {
        return Err(EngineError::NotApplicable {
            action: "denoise",
            detail: format!(
                "the profile was measured at {} Hz but the audio is at {} Hz",
                profile.sample_rate(),
                buffer.spec().sample_rate
            ),
        });
    }
    if buffer.frame_count() < profile.fft_size() {
        return Ok(StageOutcome::skipped(
            STAGE_NAME,
            "the audio is shorter than one analysis window",
        ));
    }

    // The profile fixes the window size: its magnitudes are per-bin at that size.
    let stft = Stft::with_fft_size(profile.fft_size())?;
    let noise = profile.band_magnitudes();
    let frames = buffer.frame_count();
    let channels = buffer.spec().channel_count();

    let mut planes = buffer.to_planes();
    for plane in &mut planes {
        let (mut mags, phases) = stft.analyze_polar(plane);
        let mut previous = vec![0.0f32; stft.bin_count()];
        for frame in &mut mags {
            for (bin, magnitude) in frame.iter_mut().enumerate() {
                // Smooth the observed magnitude across frames first, so the
                // decision about how much to subtract is less jumpy.
                let smoothed =
                    options.smoothing * previous[bin] + (1.0 - options.smoothing) * *magnitude;
                previous[bin] = smoothed;

                let subtract = options.over_subtraction * noise[bin];
                let floor = options.spectral_floor * noise[bin];
                *magnitude = (smoothed - subtract).max(floor).min(*magnitude);
            }
        }
        *plane = stft.synthesize_polar(&mags, &phases, frames);
    }

    let mut samples = vec![0.0f32; frames * channels];
    for (channel, plane) in planes.iter().enumerate() {
        for (frame, value) in plane.iter().enumerate() {
            samples[frame * channels + channel] = *value;
        }
    }
    buffer.set_samples(samples)?;

    let floor = profile
        .noise_floor_dbfs()
        .map(|d| format!("{d:.1} dBFS"))
        .unwrap_or_else(|| "an immeasurable".to_string());
    Ok(StageOutcome::applied(
        STAGE_NAME,
        format!(
            "subtracted a {floor} noise floor at {:.1}x over-subtraction",
            options.over_subtraction
        ),
    ))
}

/// Profile the buffer's own quiet stretches and denoise against them.
///
/// This is the convenient one-call form; it reports honestly when no quiet
/// stretch could be found, instead of inventing a floor.
pub fn denoise_auto(
    buffer: &mut SampleBuffer,
    options: DenoiseOptions,
) -> Result<(StageOutcome, Option<NoiseProfile>)> {
    let estimate = NoiseEstimateOptions {
        fft_size: options.fft_size,
        ..Default::default()
    };
    let profile = NoiseProfile::estimate(buffer, estimate)?;
    match profile {
        Some(profile) => {
            let outcome = denoise(buffer, &profile, options)?;
            Ok((outcome, Some(profile)))
        }
        None => Ok((
            StageOutcome::skipped(
                STAGE_NAME,
                "no quiet stretch was found, so no noise floor could be profiled",
            ),
            None,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::test_signals::{
        mix, sine, snr_db, white_noise, SPEC_MONO_48K, SPEC_STEREO_48K,
    };

    /// A tone over a noise floor, with noise-only lead-in and lead-out, plus the
    /// clean reference aligned to it.
    fn noisy_tone(noise_amp: f32) -> (SampleBuffer, SampleBuffer) {
        let tone = sine(SPEC_MONO_48K, 1_000.0, 0.4, 1.0);
        let lead = white_noise(SPEC_MONO_48K, noise_amp, 0.5, 31);
        let body = mix(&tone, &white_noise(SPEC_MONO_48K, noise_amp, 1.0, 32));
        let tail = white_noise(SPEC_MONO_48K, noise_amp, 0.5, 33);

        let mut noisy = lead.clone();
        noisy.append(&body).unwrap();
        noisy.append(&tail).unwrap();

        let mut clean = SampleBuffer::silence(SPEC_MONO_48K, lead.frame_count());
        clean.append(&tone).unwrap();
        clean
            .append(&SampleBuffer::silence(SPEC_MONO_48K, tail.frame_count()))
            .unwrap();
        (noisy, clean)
    }

    #[test]
    fn denoising_improves_the_signal_to_noise_ratio() {
        let (noisy, clean) = noisy_tone(0.05);
        let before = snr_db(&noisy, &clean);
        let mut processed = noisy.clone();
        let (outcome, profile) = denoise_auto(&mut processed, DenoiseOptions::default()).unwrap();
        assert!(outcome.applied, "{}", outcome.detail);
        assert!(profile.is_some());
        let after = snr_db(&processed, &clean);
        assert!(
            after > before + 3.0,
            "snr went from {before:.1} dB to {after:.1} dB"
        );
    }

    #[test]
    fn denoising_lowers_the_floor_in_the_noise_only_stretch() {
        let (noisy, _) = noisy_tone(0.05);
        let mut processed = noisy.clone();
        denoise_auto(&mut processed, DenoiseOptions::default()).unwrap();
        // The first 0.4 s held nothing but noise.
        let before = noisy.slice_frames(2_000, 20_000).rms();
        let after = processed.slice_frames(2_000, 20_000).rms();
        assert!(
            after < before * 0.6,
            "noise-only stretch went from {before} to {after}"
        );
    }

    #[test]
    fn the_tone_survives_denoising() {
        let (noisy, _) = noisy_tone(0.05);
        let mut processed = noisy.clone();
        denoise_auto(&mut processed, DenoiseOptions::default()).unwrap();
        // The middle second held the tone; it must still be most of the energy.
        let body = processed.slice_frames(36_000, 60_000);
        assert!(
            body.rms() > 0.2,
            "the tone was destroyed: rms {}",
            body.rms()
        );
    }

    #[test]
    fn aggressive_settings_cut_more_noise_than_gentle_ones() {
        let (noisy, _) = noisy_tone(0.05);
        let residual = |options| {
            let mut buf = noisy.clone();
            denoise_auto(&mut buf, options).unwrap();
            buf.slice_frames(2_000, 20_000).rms()
        };
        assert!(residual(DenoiseOptions::aggressive()) < residual(DenoiseOptions::gentle()));
    }

    #[test]
    fn frame_count_and_spec_are_preserved() {
        let (noisy, _) = noisy_tone(0.05);
        let mut processed = noisy.clone();
        denoise_auto(&mut processed, DenoiseOptions::default()).unwrap();
        assert_eq!(processed.frame_count(), noisy.frame_count());
        assert_eq!(processed.spec(), noisy.spec());
    }

    #[test]
    fn stereo_is_denoised_channel_by_channel() {
        let noise = white_noise(SPEC_STEREO_48K, 0.05, 1.0, 41);
        let mut buf = noise.clone();
        let profile = NoiseProfile::from_quiet_segment(&noise, 1024).unwrap();
        let outcome = denoise(&mut buf, &profile, DenoiseOptions::default()).unwrap();
        assert!(outcome.applied);
        assert_eq!(buf.spec().channels, 2);
        assert_eq!(buf.frame_count(), noise.frame_count());
        assert!(buf.rms() < noise.rms() * 0.6);
    }

    #[test]
    fn an_empty_profile_is_a_no_op() {
        let mut buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.5);
        let original = buf.clone();
        let profile = NoiseProfile::silent(1024, 48_000);
        let outcome = denoise(&mut buf, &profile, DenoiseOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert_eq!(buf, original);
    }

    #[test]
    fn audio_shorter_than_the_window_is_left_alone() {
        let mut buf = white_noise(SPEC_MONO_48K, 0.05, 0.005, 51);
        let original = buf.clone();
        let profile =
            NoiseProfile::from_quiet_segment(&white_noise(SPEC_MONO_48K, 0.05, 0.5, 51), 1024)
                .unwrap();
        let outcome = denoise(&mut buf, &profile, DenoiseOptions::default()).unwrap();
        assert!(!outcome.applied);
        assert_eq!(buf, original);
    }

    #[test]
    fn a_profile_at_the_wrong_sample_rate_is_refused() {
        let mut buf = white_noise(SPEC_MONO_48K, 0.05, 0.5, 61);
        let profile = NoiseProfile::from_magnitudes(vec![0.01; 513], 1024, 44_100, 100).unwrap();
        let err = denoise(&mut buf, &profile, DenoiseOptions::default()).unwrap_err();
        assert!(matches!(err, EngineError::NotApplicable { .. }), "{err:?}");
    }

    #[test]
    fn nonsensical_options_are_refused() {
        let mut buf = white_noise(SPEC_MONO_48K, 0.05, 0.5, 71);
        let profile = NoiseProfile::from_quiet_segment(&buf.clone(), 1024).unwrap();
        for bad in [
            DenoiseOptions {
                spectral_floor: 1.5,
                ..Default::default()
            },
            DenoiseOptions {
                smoothing: 1.0,
                ..Default::default()
            },
            DenoiseOptions {
                over_subtraction: f32::NAN,
                ..Default::default()
            },
        ] {
            assert!(
                denoise(&mut buf, &profile, bad).is_err(),
                "{bad:?} was accepted"
            );
        }
    }

    #[test]
    fn material_that_never_goes_quiet_reports_why_it_was_skipped() {
        let mut steady = sine(SPEC_MONO_48K, 1_000.0, 0.5, 1.0);
        let (outcome, profile) = denoise_auto(&mut steady, DenoiseOptions::default()).unwrap();
        // A pure tone has an extremely low floor; either way the stage must be
        // honest about what it did.
        if !outcome.applied {
            assert!(outcome.detail.contains("quiet"));
            assert!(profile.is_none());
        }
    }
}
