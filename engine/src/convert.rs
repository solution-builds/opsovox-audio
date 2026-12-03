//! The convert stage: sample rate, bit depth and container.
//!
//! Phase 1 encodes WAV. The other formats are named here, and return
//! [`crate::EngineError::UnsupportedFormat`], so the CLI's surface and the
//! engine's API are already the shape they need to be when an encoder arrives.

use crate::error::{EngineError, Result};
use crate::report::StageOutcome;
use opsovox_core::buffer::SampleBuffer;
use opsovox_core::encode::{encode_wav, write_wav, WavSampleFormat};
use opsovox_core::resample::resample_if_needed;
use std::path::Path;
use std::str::FromStr;

/// This stage's name, as it appears in the report.
pub const STAGE_NAME: &str = "convert";

/// A container to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TargetFormat {
    /// RIFF WAVE. The only format phase 1 writes.
    #[default]
    Wav,
    /// MPEG-1 Layer III. Not implemented yet.
    Mp3,
    /// AAC in an MP4 container. Not implemented yet.
    Aac,
    /// FLAC. Not implemented yet.
    Flac,
    /// Opus in an Ogg container. Not implemented yet.
    Opus,
}

impl TargetFormat {
    /// The usual file extension, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            TargetFormat::Wav => "wav",
            TargetFormat::Mp3 => "mp3",
            TargetFormat::Aac => "m4a",
            TargetFormat::Flac => "flac",
            TargetFormat::Opus => "opus",
        }
    }

    /// The format's name, for messages.
    pub fn label(self) -> &'static str {
        match self {
            TargetFormat::Wav => "WAV",
            TargetFormat::Mp3 => "MP3",
            TargetFormat::Aac => "AAC",
            TargetFormat::Flac => "FLAC",
            TargetFormat::Opus => "Opus",
        }
    }

    /// Whether this phase can write the format.
    pub fn is_supported(self) -> bool {
        matches!(self, TargetFormat::Wav)
    }

    /// Every format the type knows about, supported or not.
    pub fn all() -> &'static [TargetFormat] {
        &[
            TargetFormat::Wav,
            TargetFormat::Mp3,
            TargetFormat::Aac,
            TargetFormat::Flac,
            TargetFormat::Opus,
        ]
    }

    fn ensure_supported(self) -> Result<()> {
        if self.is_supported() {
            Ok(())
        } else {
            Err(EngineError::UnsupportedFormat(self.label()))
        }
    }
}

impl FromStr for TargetFormat {
    type Err = EngineError;

    fn from_str(s: &str) -> Result<Self> {
        match s
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "wav" | "wave" => Ok(TargetFormat::Wav),
            "mp3" => Ok(TargetFormat::Mp3),
            "aac" | "m4a" | "mp4" => Ok(TargetFormat::Aac),
            "flac" => Ok(TargetFormat::Flac),
            "opus" => Ok(TargetFormat::Opus),
            other => Err(EngineError::invalid(
                STAGE_NAME,
                format!("unknown output format {other:?}"),
            )),
        }
    }
}

impl std::fmt::Display for TargetFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.extension())
    }
}

/// What to convert to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ConvertOptions {
    /// The container to write.
    pub format: TargetFormat,
    /// Resample to this rate first. `None` keeps the input's rate.
    pub sample_rate: Option<u32>,
    /// Sample format for WAV output.
    pub wav_format: WavSampleFormat,
}

impl ConvertOptions {
    /// Options that write the given format at the input's own rate.
    pub fn to(format: TargetFormat) -> Self {
        Self {
            format,
            ..Default::default()
        }
    }

    /// Also resample to `rate`.
    pub fn at_rate(mut self, rate: u32) -> Self {
        self.sample_rate = Some(rate);
        self
    }

    /// Also choose the WAV sample format.
    pub fn as_wav(mut self, wav_format: WavSampleFormat) -> Self {
        self.wav_format = wav_format;
        self
    }
}

/// Encode `buffer` to bytes.
pub fn convert(buffer: &SampleBuffer, options: ConvertOptions) -> Result<Vec<u8>> {
    options.format.ensure_supported()?;
    let resampled = resample_if_needed(buffer, options.sample_rate)?;
    Ok(encode_wav(&resampled, options.wav_format)?)
}

/// Encode `buffer` straight to a file, and report what was done.
pub fn convert_to_file(
    buffer: &SampleBuffer,
    path: impl AsRef<Path>,
    options: ConvertOptions,
) -> Result<StageOutcome> {
    options.format.ensure_supported()?;
    let resampled = resample_if_needed(buffer, options.sample_rate)?;
    write_wav(path.as_ref(), &resampled, options.wav_format)?;

    let rate_note = match options.sample_rate {
        Some(rate) if rate != buffer.spec().sample_rate => {
            format!(", resampled {} Hz -> {rate} Hz", buffer.spec().sample_rate)
        }
        _ => String::new(),
    };
    Ok(StageOutcome::applied(
        STAGE_NAME,
        format!(
            "wrote {} as {:?}{rate_note}",
            options.format.label(),
            options.wav_format
        ),
    ))
}

/// The output path a conversion should use, given the input path.
///
/// `suffix` is inserted before the extension, so `clean` turns `talk.mp3` into
/// `talk.clean.wav`.
pub fn default_output_path(
    input: &Path,
    format: TargetFormat,
    suffix: Option<&str>,
) -> std::path::PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".to_string());
    let name = match suffix {
        Some(suffix) => format!("{stem}.{suffix}.{}", format.extension()),
        None => format!("{stem}.{}", format.extension()),
    };
    input.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opsovox_core::encode::read_wav_bytes;
    use opsovox_core::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn wav_output_round_trips() {
        let buf = sine(SPEC_STEREO_48K, 1_000.0, 0.5, 0.1);
        let bytes = convert(&buf, ConvertOptions::to(TargetFormat::Wav)).unwrap();
        let back = read_wav_bytes(&bytes).unwrap();
        assert_eq!(back.spec(), buf.spec());
        assert_eq!(back.frame_count(), buf.frame_count());
    }

    #[test]
    fn converting_can_resample_on_the_way_out() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.5);
        let bytes = convert(&buf, ConvertOptions::to(TargetFormat::Wav).at_rate(24_000)).unwrap();
        let back = read_wav_bytes(&bytes).unwrap();
        assert_eq!(back.spec().sample_rate, 24_000);
        assert!((back.duration_secs() - 0.5).abs() < 0.01);
    }

    #[test]
    fn the_wav_sample_format_is_honoured() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.05);
        let float = convert(
            &buf,
            ConvertOptions::to(TargetFormat::Wav).as_wav(WavSampleFormat::Float32),
        )
        .unwrap();
        let int16 = convert(
            &buf,
            ConvertOptions::to(TargetFormat::Wav).as_wav(WavSampleFormat::Int16),
        )
        .unwrap();
        assert!(float.len() > int16.len(), "float output should be larger");
        assert_eq!(read_wav_bytes(&float).unwrap().samples(), buf.samples());
    }

    #[test]
    fn formats_that_are_not_implemented_say_so_rather_than_failing_oddly() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.05);
        for format in [
            TargetFormat::Mp3,
            TargetFormat::Aac,
            TargetFormat::Flac,
            TargetFormat::Opus,
        ] {
            let err = convert(&buf, ConvertOptions::to(format)).unwrap_err();
            assert!(
                matches!(err, EngineError::UnsupportedFormat(_)),
                "{format:?} gave {err:?}"
            );
            assert!(err.to_string().contains("not supported yet"));
        }
    }

    #[test]
    fn format_names_parse_the_way_a_user_would_type_them() {
        assert_eq!("wav".parse::<TargetFormat>().unwrap(), TargetFormat::Wav);
        assert_eq!(".WAV".parse::<TargetFormat>().unwrap(), TargetFormat::Wav);
        assert_eq!(" mp3 ".parse::<TargetFormat>().unwrap(), TargetFormat::Mp3);
        assert_eq!("m4a".parse::<TargetFormat>().unwrap(), TargetFormat::Aac);
        assert!("ogg-vorbis-maybe".parse::<TargetFormat>().is_err());
    }

    #[test]
    fn only_wav_reports_itself_as_supported() {
        let supported: Vec<_> = TargetFormat::all()
            .iter()
            .filter(|f| f.is_supported())
            .collect();
        assert_eq!(supported, vec![&TargetFormat::Wav]);
    }

    #[test]
    fn default_output_paths_sit_beside_the_input() {
        let input = Path::new("/tmp/talk.mp3");
        assert_eq!(
            default_output_path(input, TargetFormat::Wav, Some("clean")),
            Path::new("/tmp/talk.clean.wav")
        );
        assert_eq!(
            default_output_path(input, TargetFormat::Wav, None),
            Path::new("/tmp/talk.wav")
        );
    }

    #[test]
    fn writing_a_file_reports_what_it_did() {
        let dir = std::env::temp_dir().join(format!("opsovox-convert-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.wav");
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1);
        let outcome = convert_to_file(
            &buf,
            &path,
            ConvertOptions::to(TargetFormat::Wav).at_rate(24_000),
        )
        .unwrap();
        assert!(outcome.applied);
        assert!(outcome.detail.contains("resampled"));
        assert!(path.exists());
        assert_eq!(
            opsovox_core::read_wav(&path).unwrap().spec().sample_rate,
            24_000
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}
