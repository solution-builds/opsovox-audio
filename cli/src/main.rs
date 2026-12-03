//! `opsovox-audio` — the command line front end for Opsovox Audio.
//!
//! This binary is deliberately thin: it parses arguments, calls into
//! `opsovox-audio-engine`, and prints what came back. No audio logic lives here.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use opsovox_audio_engine::convert::default_output_path;
use opsovox_audio_engine::opsovox_core::WavSampleFormat;
use opsovox_audio_engine::{convert_to_file, AudioPipeline, ConvertOptions, Profile, TargetFormat};
use std::path::{Path, PathBuf};

/// Clean up and convert audio.
#[derive(Debug, Parser)]
#[command(
    name = "opsovox-audio",
    version,
    about = "Clean up and convert audio: denoise, declip, trim, normalise and limit in one pass.",
    propagate_version = true
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the auto-clean pipeline over a recording and print a quality report.
    Clean {
        /// The file to clean. Any container symphonia can decode.
        input: PathBuf,

        /// Where to write the result. Defaults to `<input>.clean.wav` beside the input.
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Which set of defaults to use.
        #[arg(short, long, value_enum, default_value_t = ProfileArg::Podcast)]
        profile: ProfileArg,

        /// Sample format for the WAV that is written.
        #[arg(long, value_enum, default_value_t = WavFormatArg::Int24)]
        wav_format: WavFormatArg,

        /// Resample the output to this rate, in Hz. Defaults to the input's rate.
        #[arg(long, value_name = "HZ")]
        sample_rate: Option<u32>,

        /// Print the report only; do not write an output file.
        #[arg(long)]
        dry_run: bool,
    },

    /// Convert a recording to another format without cleaning it.
    Convert {
        /// The file to convert.
        input: PathBuf,

        /// The format to write.
        #[arg(long = "to", value_enum)]
        to: FormatArg,

        /// Where to write the result. Defaults to the input's name with the new extension.
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Resample the output to this rate, in Hz.
        #[arg(long, value_name = "HZ")]
        sample_rate: Option<u32>,

        /// Sample format, for WAV output.
        #[arg(long, value_enum, default_value_t = WavFormatArg::Int24)]
        wav_format: WavFormatArg,
    },
}

/// The clean-up profiles, as clap sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ProfileArg {
    /// Spoken word, several voices: denoise firmly, trim dead air, -16 LUFS.
    Podcast,
    /// A single voice: denoise hard, trim closely, -16 LUFS.
    Voiceover,
    /// Music: denoise gently, never trim, -14 LUFS.
    Music,
}

impl From<ProfileArg> for Profile {
    fn from(arg: ProfileArg) -> Self {
        match arg {
            ProfileArg::Podcast => Profile::Podcast,
            ProfileArg::Voiceover => Profile::Voiceover,
            ProfileArg::Music => Profile::Music,
        }
    }
}

/// The output containers, as clap sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum FormatArg {
    /// RIFF WAVE.
    Wav,
    /// MPEG-1 Layer III. Not implemented yet.
    Mp3,
    /// AAC in MP4. Not implemented yet.
    Aac,
    /// FLAC. Not implemented yet.
    Flac,
    /// Opus in Ogg. Not implemented yet.
    Opus,
}

impl From<FormatArg> for TargetFormat {
    fn from(arg: FormatArg) -> Self {
        match arg {
            FormatArg::Wav => TargetFormat::Wav,
            FormatArg::Mp3 => TargetFormat::Mp3,
            FormatArg::Aac => TargetFormat::Aac,
            FormatArg::Flac => TargetFormat::Flac,
            FormatArg::Opus => TargetFormat::Opus,
        }
    }
}

/// WAV sample formats, as clap sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum WavFormatArg {
    /// 16-bit signed integer.
    Int16,
    /// 24-bit signed integer.
    Int24,
    /// 32-bit float.
    Float32,
}

impl From<WavFormatArg> for WavSampleFormat {
    fn from(arg: WavFormatArg) -> Self {
        match arg {
            WavFormatArg::Int16 => WavSampleFormat::Int16,
            WavFormatArg::Int24 => WavSampleFormat::Int24,
            WavFormatArg::Float32 => WavSampleFormat::Float32,
        }
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Clean {
            input,
            output,
            profile,
            wav_format,
            sample_rate,
            dry_run,
        } => clean(
            &input,
            output.as_deref(),
            profile.into(),
            wav_format.into(),
            sample_rate,
            dry_run,
        ),
        Command::Convert {
            input,
            to,
            output,
            sample_rate,
            wav_format,
        } => convert(
            &input,
            to.into(),
            output.as_deref(),
            sample_rate,
            wav_format.into(),
        ),
    }
}

fn clean(
    input: &Path,
    output: Option<&Path>,
    profile: Profile,
    wav_format: WavSampleFormat,
    sample_rate: Option<u32>,
    dry_run: bool,
) -> Result<()> {
    let outcome = AudioPipeline::from_profile(profile)
        .auto_clean_file(input)
        .with_context(|| format!("cleaning {}", input.display()))?;

    println!("{}: {} profile", input.display(), profile);
    println!();
    print!("{}", outcome.report);

    if dry_run {
        println!();
        println!("Dry run: no output was written.");
        return Ok(());
    }

    let path = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_output_path(input, TargetFormat::Wav, Some("clean")));
    let mut options = ConvertOptions::to(TargetFormat::Wav).as_wav(wav_format);
    options.sample_rate = sample_rate;
    convert_to_file(&outcome.audio, &path, options)
        .with_context(|| format!("writing {}", path.display()))?;

    println!();
    println!("Wrote {}", path.display());
    Ok(())
}

fn convert(
    input: &Path,
    format: TargetFormat,
    output: Option<&Path>,
    sample_rate: Option<u32>,
    wav_format: WavSampleFormat,
) -> Result<()> {
    // Fail on an unimplemented format before touching the input, so the error
    // is about the format rather than about a file that was never written.
    anyhow::ensure!(
        format.is_supported(),
        "{} output is not supported yet; this phase writes WAV only",
        format.label()
    );

    let audio = opsovox_audio_engine::opsovox_core::decode_file(input)
        .with_context(|| format!("decoding {}", input.display()))?;

    let path = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| default_output_path(input, format, None));
    let mut options = ConvertOptions::to(format).as_wav(wav_format);
    options.sample_rate = sample_rate;

    let outcome = convert_to_file(&audio, &path, options)
        .with_context(|| format!("writing {}", path.display()))?;

    println!("{}", outcome.detail);
    println!("Wrote {}", path.display());
    Ok(())
}
