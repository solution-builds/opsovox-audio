//! The auto-clean flow, composed from the individual stages.
//!
//! The pipeline does not reimplement any processing: it calls the same public
//! functions a caller would, in the order
//! decode → analyze → declip → denoise → trim_silence → normalize_loudness →
//! limit, and collects a [`QualityReport`] as it goes. Encoding is a separate
//! call, so a caller can hand the processed buffer somewhere else instead.

use crate::analyze::{analyze, Analysis};
use crate::declip::{declip, DeclipOptions};
use crate::denoise::{denoise_auto, DenoiseOptions};
use crate::error::Result;
use crate::limit::{limit, LimitOptions};
use crate::normalize::{normalize_loudness, NormalizeOptions};
use crate::report::{QualityReport, Warning};
use crate::trim::{trim_silence, TrimOptions};
use opsovox_core::buffer::SampleBuffer;
use opsovox_core::decode::decode_file;
use opsovox_core::noise::NoiseProfile;
use std::path::Path;
use std::str::FromStr;

/// A gain this large or larger is worth warning about: it lifts the noise floor
/// as much as the signal.
const LARGE_GAIN_WARNING_DB: f64 = 12.0;
/// A noise floor above this is audible after normalisation.
const HIGH_NOISE_FLOOR_DBFS: f64 = -45.0;

/// A named set of defaults for a kind of material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// Spoken word, two or more voices, recorded in a room: denoise firmly,
    /// trim dead air, land at −16 LUFS.
    #[default]
    Podcast,
    /// One voice, read to picture or to a script: as podcast, but trimmed more
    /// closely and denoised harder.
    Voiceover,
    /// Music: denoise gently, never trim, land at −14 LUFS.
    Music,
}

impl Profile {
    /// The profile's name as the CLI spells it.
    pub fn name(self) -> &'static str {
        match self {
            Profile::Podcast => "podcast",
            Profile::Voiceover => "voiceover",
            Profile::Music => "music",
        }
    }

    /// Every profile.
    pub fn all() -> &'static [Profile] {
        &[Profile::Podcast, Profile::Voiceover, Profile::Music]
    }

    /// The loudness target for this profile, in LUFS.
    pub fn target_lufs(self) -> f64 {
        match self {
            Profile::Podcast | Profile::Voiceover => -16.0,
            Profile::Music => -14.0,
        }
    }

    /// The peak ceiling for this profile, in dBFS.
    pub fn ceiling_dbfs(self) -> f64 {
        match self {
            Profile::Podcast | Profile::Voiceover => -1.0,
            Profile::Music => -1.0,
        }
    }

    /// The full settings this profile implies.
    pub fn settings(self) -> PipelineSettings {
        let denoise = match self {
            Profile::Podcast => Some(DenoiseOptions::default()),
            Profile::Voiceover => Some(DenoiseOptions::aggressive()),
            Profile::Music => Some(DenoiseOptions::gentle()),
        };
        let trim = match self {
            Profile::Podcast => Some(TrimOptions::default()),
            Profile::Voiceover => Some(TrimOptions {
                padding_ms: 50.0,
                ..Default::default()
            }),
            Profile::Music => None,
        };
        PipelineSettings {
            denoise,
            declip: Some(DeclipOptions {
                ceiling_dbfs: self.ceiling_dbfs() as f32,
                ..Default::default()
            }),
            trim,
            normalize: Some(NormalizeOptions::targeting(self.target_lufs())),
            limit: Some(LimitOptions::at_ceiling(self.ceiling_dbfs())),
        }
    }
}

impl FromStr for Profile {
    type Err = crate::error::EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "podcast" => Ok(Profile::Podcast),
            "voiceover" | "voice-over" | "voice" => Ok(Profile::Voiceover),
            "music" => Ok(Profile::Music),
            other => Err(crate::error::EngineError::invalid(
                "pipeline",
                format!("unknown profile {other:?}; expected podcast, voiceover or music"),
            )),
        }
    }
}

impl std::fmt::Display for Profile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Which stages to run, and how. A `None` switches a stage off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PipelineSettings {
    /// Spectral subtraction settings, or `None` to leave the noise floor alone.
    pub denoise: Option<DenoiseOptions>,
    /// Clipping repair settings, or `None` to leave clipping alone.
    pub declip: Option<DeclipOptions>,
    /// Silence trimming settings, or `None` to keep every frame.
    pub trim: Option<TrimOptions>,
    /// Loudness target, or `None` to leave the level alone.
    pub normalize: Option<NormalizeOptions>,
    /// Peak ceiling, or `None` to skip limiting.
    pub limit: Option<LimitOptions>,
}

impl Default for PipelineSettings {
    fn default() -> Self {
        Profile::default().settings()
    }
}

/// The processed audio and the account of what happened to it.
#[derive(Debug, Clone)]
pub struct CleanOutcome {
    /// The cleaned audio.
    pub audio: SampleBuffer,
    /// What was detected and what was changed.
    pub report: QualityReport,
    /// The noise profile that was measured, when one could be.
    pub noise_profile: Option<NoiseProfile>,
}

/// The auto-clean pipeline.
#[derive(Debug, Clone)]
pub struct AudioPipeline {
    settings: PipelineSettings,
}

impl Default for AudioPipeline {
    fn default() -> Self {
        Self::new(PipelineSettings::default())
    }
}

impl AudioPipeline {
    /// Build a pipeline from explicit settings.
    pub fn new(settings: PipelineSettings) -> Self {
        Self { settings }
    }

    /// Build a pipeline from a named profile.
    pub fn from_profile(profile: Profile) -> Self {
        Self::new(profile.settings())
    }

    /// The settings this pipeline will use.
    pub fn settings(&self) -> &PipelineSettings {
        &self.settings
    }

    /// Change the settings in place, for callers that tweak one knob.
    pub fn settings_mut(&mut self) -> &mut PipelineSettings {
        &mut self.settings
    }

    /// Decode `path` and clean it.
    pub fn auto_clean_file(&self, path: impl AsRef<Path>) -> Result<CleanOutcome> {
        let decoded = decode_file(path)?;
        self.auto_clean(decoded)
    }

    /// Clean audio that is already decoded.
    ///
    /// Every stage is called through its own public function, so the flow here
    /// is only ordering, reporting and the decision to skip.
    pub fn auto_clean(&self, audio: SampleBuffer) -> Result<CleanOutcome> {
        let mut audio = audio;
        let input = analyze(&audio)?;
        let mut report = QualityReport::new(input.clone());
        warn_about_input(&mut report, &input);

        let mut noise_profile = None;

        // 1. Repair clipping first: denoising lowers the flat tops below the
        //    clip threshold, after which they can no longer be found.
        match self.settings.declip {
            Some(options) => report.push_stage(declip(&mut audio, options)?),
            None => report.push_stage(crate::report::StageOutcome::skipped(
                crate::declip::STAGE_NAME,
                "clip repair is switched off for this profile",
            )),
        }

        // 2. Denoise, profiling the material's own quiet stretches.
        match self.settings.denoise {
            Some(options) => {
                let (outcome, profile) = denoise_auto(&mut audio, options)?;
                if profile.is_none() {
                    report.push_warning(Warning::NoNoiseProfile);
                }
                noise_profile = profile;
                report.push_stage(outcome);
            }
            None => report.push_stage(crate::report::StageOutcome::skipped(
                crate::denoise::STAGE_NAME,
                "denoising is switched off for this profile",
            )),
        }

        // 3. Trim dead air.
        match self.settings.trim {
            Some(options) => report.push_stage(trim_silence(&mut audio, options)?),
            None => report.push_stage(crate::report::StageOutcome::skipped(
                crate::trim::STAGE_NAME,
                "silence trimming is switched off for this profile",
            )),
        }

        // 4. Normalise loudness.
        match self.settings.normalize {
            Some(options) => {
                let (outcome, result) = normalize_loudness(&mut audio, options)?;
                if result.gain_db >= LARGE_GAIN_WARNING_DB {
                    report.push_warning(Warning::LargeGainRequired {
                        gain_db: result.gain_db,
                    });
                }
                report.push_stage(outcome);
            }
            None => report.push_stage(crate::report::StageOutcome::skipped(
                crate::normalize::STAGE_NAME,
                "loudness normalisation is switched off for this profile",
            )),
        }

        // 5. Hold the peaks.
        match self.settings.limit {
            Some(options) => {
                report.push_stage(limit(&mut audio, options)?);
                let peak = audio.peak_dbfs() as f64;
                if peak > options.ceiling_dbfs + 0.01 {
                    report.push_warning(Warning::OutputAboveCeiling {
                        peak_dbfs: peak,
                        ceiling_dbfs: options.ceiling_dbfs,
                    });
                }
            }
            None => report.push_stage(crate::report::StageOutcome::skipped(
                crate::limit::STAGE_NAME,
                "limiting is switched off for this profile",
            )),
        }

        report.output = analyze(&audio)?;
        Ok(CleanOutcome {
            audio,
            report,
            noise_profile,
        })
    }
}

fn warn_about_input(report: &mut QualityReport, input: &Analysis) {
    if input.clip_runs > 0 {
        report.push_warning(Warning::InputClipped {
            samples: input.clipped_samples,
            runs: input.clip_runs,
        });
    }
    if let Some(floor) = input.noise_floor_dbfs {
        if floor > HIGH_NOISE_FLOOR_DBFS {
            report.push_warning(Warning::HighNoiseFloor { floor_dbfs: floor });
        }
    }
    if !input.measurable {
        report.push_warning(Warning::TooShortToMeasure {
            duration_secs: input.duration_secs,
        });
    }
}

/// Clean a file with a named profile, the shortest useful call.
pub fn auto_clean_file(path: impl AsRef<Path>, profile: Profile) -> Result<CleanOutcome> {
    AudioPipeline::from_profile(profile).auto_clean_file(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::loudness::LoudnessMeter;
    use opsovox_core::test_signals::{
        clipped_sine, mix, sine, white_noise, with_leading_silence, SPEC_MONO_48K, SPEC_STEREO_48K,
    };

    /// A deliberately messy recording: lead-in noise, a noisy tone, dead air at
    /// the end, and a level well below any target.
    fn messy_recording() -> SampleBuffer {
        let noise_amp = 0.01;
        let tone = sine(SPEC_MONO_48K, 440.0, 0.08, 2.0);
        let mut buf = white_noise(SPEC_MONO_48K, noise_amp, 0.8, 101);
        buf.append(&mix(
            &tone,
            &white_noise(SPEC_MONO_48K, noise_amp, 2.0, 102),
        ))
        .unwrap();
        buf.append(&white_noise(SPEC_MONO_48K, noise_amp, 0.8, 103))
            .unwrap();
        buf
    }

    #[test]
    fn the_report_names_every_stage_in_order() {
        let outcome = AudioPipeline::default()
            .auto_clean(messy_recording())
            .unwrap();
        let names: Vec<_> = outcome.report.stages.iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            vec![
                "declip",
                "denoise",
                "trim_silence",
                "normalize_loudness",
                "limit"
            ]
        );
    }

    #[test]
    fn auto_clean_reaches_the_profiles_loudness_target() {
        for profile in Profile::all() {
            let outcome = AudioPipeline::from_profile(*profile)
                .auto_clean(messy_recording())
                .unwrap();
            let measured = LoudnessMeter::measure_integrated(&outcome.audio)
                .unwrap()
                .expect("the output is measurable");
            assert!(
                (measured - profile.target_lufs()).abs() < 1.5,
                "{profile}: wanted {} LUFS, got {measured} LUFS",
                profile.target_lufs()
            );
        }
    }

    #[test]
    fn auto_clean_keeps_the_peaks_under_the_ceiling() {
        let outcome = AudioPipeline::default()
            .auto_clean(messy_recording())
            .unwrap();
        let ceiling = Profile::Podcast.ceiling_dbfs();
        assert!(
            (outcome.audio.peak_dbfs() as f64) <= ceiling + 0.01,
            "peak {} dBFS exceeds {ceiling} dBFS",
            outcome.audio.peak_dbfs()
        );
    }

    #[test]
    fn auto_clean_lowers_the_noise_floor_relative_to_the_signal() {
        let outcome = AudioPipeline::default()
            .auto_clean(messy_recording())
            .unwrap();
        let before = outcome.report.input.noise_margin_db();
        let after = outcome.report.output.noise_margin_db();
        match (before, after) {
            (Some(before), Some(after)) => assert!(
                after > before,
                "the noise margin did not improve: {before} -> {after}"
            ),
            _ => panic!("both analyses should have found a noise floor"),
        }
    }

    #[test]
    fn a_noise_profile_is_reported_when_one_was_found() {
        let outcome = AudioPipeline::default()
            .auto_clean(messy_recording())
            .unwrap();
        let profile = outcome.noise_profile.expect("a profile should be measured");
        assert!(profile.frames_observed() > 0);
        assert!(profile.noise_floor_dbfs().is_some());
    }

    #[test]
    fn the_music_profile_does_not_trim_silence() {
        let tone = sine(SPEC_MONO_48K, 440.0, 0.2, 2.0);
        let padded = with_leading_silence(&tone, 1.0);
        let frames = padded.frame_count();
        let outcome = AudioPipeline::from_profile(Profile::Music)
            .auto_clean(padded)
            .unwrap();
        assert_eq!(outcome.audio.frame_count(), frames);
        assert!(!outcome.report.stage_applied("trim_silence"));
    }

    #[test]
    fn the_podcast_profile_does_trim_silence() {
        let tone = sine(SPEC_MONO_48K, 440.0, 0.2, 2.0);
        let padded = with_leading_silence(&tone, 1.0);
        let frames = padded.frame_count();
        let outcome = AudioPipeline::from_profile(Profile::Podcast)
            .auto_clean(padded)
            .unwrap();
        assert!(outcome.audio.frame_count() < frames);
        assert!(outcome.report.stage_applied("trim_silence"));
    }

    #[test]
    fn a_clipped_input_is_both_repaired_and_warned_about() {
        let clipped = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 2.0, 1.0);
        let outcome = AudioPipeline::default().auto_clean(clipped).unwrap();
        assert!(outcome.report.input.is_clipped());
        assert_eq!(outcome.report.output.clipped_samples, 0);
        assert!(outcome
            .report
            .warnings
            .iter()
            .any(|w| matches!(w, Warning::InputClipped { .. })));
    }

    #[test]
    fn clipping_in_noisy_material_is_repaired_before_denoise_can_hide_it() {
        let clipped = clipped_sine(SPEC_MONO_48K, 200.0, 2.0, 2.0, 1.0);
        let noisy = mix(&clipped, &white_noise(SPEC_MONO_48K, 0.02, 2.0, 104));
        let outcome = AudioPipeline::from_profile(Profile::Voiceover)
            .auto_clean(noisy)
            .unwrap();
        assert!(outcome.report.input.is_clipped());
        assert!(
            outcome.report.stage_applied("declip"),
            "declip found nothing to repair"
        );
    }

    #[test]
    fn switching_every_stage_off_leaves_the_audio_alone() {
        let settings = PipelineSettings {
            denoise: None,
            declip: None,
            trim: None,
            normalize: None,
            limit: None,
        };
        let input = messy_recording();
        let outcome = AudioPipeline::new(settings)
            .auto_clean(input.clone())
            .unwrap();
        assert_eq!(outcome.audio, input);
        assert_eq!(outcome.report.stages.len(), 5);
        assert_eq!(outcome.report.applied_stages().count(), 0);
    }

    #[test]
    fn material_too_short_to_measure_is_still_processed_and_warned_about() {
        let short = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1);
        let outcome = AudioPipeline::default().auto_clean(short).unwrap();
        assert!(outcome
            .report
            .warnings
            .iter()
            .any(|w| matches!(w, Warning::TooShortToMeasure { .. })));
        assert!(!outcome.audio.is_empty());
    }

    #[test]
    fn silence_survives_the_pipeline_without_panicking() {
        let silence = SampleBuffer::silence(SPEC_MONO_48K, 48_000 * 2);
        let outcome = AudioPipeline::default().auto_clean(silence).unwrap();
        assert_eq!(outcome.report.output.integrated_lufs, None);
        assert!(!outcome.audio.is_empty(), "silence was not deleted");
    }

    #[test]
    fn stereo_goes_through_intact() {
        let tone = sine(SPEC_STEREO_48K, 440.0, 0.1, 2.0);
        let outcome = AudioPipeline::default().auto_clean(tone).unwrap();
        assert_eq!(outcome.audio.spec().channels, 2);
        assert_eq!(outcome.audio.spec().sample_rate, 48_000);
    }

    #[test]
    fn cleaning_a_file_matches_cleaning_the_decoded_buffer() {
        let dir = std::env::temp_dir().join(format!("opsovox-pipeline-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("messy.wav");
        let input = messy_recording();
        opsovox_core::write_wav(&path, &input, opsovox_core::WavSampleFormat::Float32).unwrap();

        let from_file = auto_clean_file(&path, Profile::Podcast).unwrap();
        let from_buffer = AudioPipeline::from_profile(Profile::Podcast)
            .auto_clean(input)
            .unwrap();
        assert_eq!(
            from_file.audio.frame_count(),
            from_buffer.audio.frame_count()
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn profile_names_parse_the_way_a_user_would_type_them() {
        assert_eq!("podcast".parse::<Profile>().unwrap(), Profile::Podcast);
        assert_eq!("VoiceOver".parse::<Profile>().unwrap(), Profile::Voiceover);
        assert_eq!(" music ".parse::<Profile>().unwrap(), Profile::Music);
        assert!("broadcast".parse::<Profile>().is_err());
        assert_eq!(Profile::Music.to_string(), "music");
    }

    #[test]
    fn profiles_differ_in_the_ways_they_are_meant_to() {
        assert!(Profile::Music.settings().trim.is_none());
        assert!(Profile::Podcast.settings().trim.is_some());
        assert_eq!(Profile::Music.target_lufs(), -14.0);
        assert_eq!(Profile::Podcast.target_lufs(), -16.0);
        let voiceover = Profile::Voiceover.settings().denoise.unwrap();
        let music = Profile::Music.settings().denoise.unwrap();
        assert!(voiceover.over_subtraction > music.over_subtraction);
    }

    #[test]
    fn the_report_renders_as_text_a_user_could_read() {
        let outcome = AudioPipeline::default()
            .auto_clean(messy_recording())
            .unwrap();
        let text = outcome.report.to_string();
        for expected in ["Quality report", "loudness", "Stages", "normalize_loudness"] {
            assert!(text.contains(expected), "report is missing {expected:?}");
        }
    }
}
