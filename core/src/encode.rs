//! Writing PCM back out. WAV only in phase 1.

use crate::buffer::SampleBuffer;
use crate::error::{CoreError, Result};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Sample formats a WAV file can be written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WavSampleFormat {
    /// 16-bit signed integer. The safe default for interchange.
    #[default]
    Int16,
    /// 24-bit signed integer.
    Int24,
    /// 32-bit float, for lossless hand-off between tools.
    Float32,
}

impl WavSampleFormat {
    fn bits(self) -> u16 {
        match self {
            WavSampleFormat::Int16 => 16,
            WavSampleFormat::Int24 => 24,
            WavSampleFormat::Float32 => 32,
        }
    }

    fn hound_format(self) -> hound::SampleFormat {
        match self {
            WavSampleFormat::Float32 => hound::SampleFormat::Float,
            _ => hound::SampleFormat::Int,
        }
    }

    /// Parse a bit depth, as a CLI flag would supply it.
    pub fn from_bits(bits: u16, float: bool) -> Result<Self> {
        match (bits, float) {
            (32, true) => Ok(WavSampleFormat::Float32),
            (16, false) => Ok(WavSampleFormat::Int16),
            (24, false) => Ok(WavSampleFormat::Int24),
            _ => Err(CoreError::InvalidArgument(format!(
                "unsupported wav format: {bits} bits, float={float}"
            ))),
        }
    }
}

fn spec_for(buffer: &SampleBuffer, format: WavSampleFormat) -> hound::WavSpec {
    hound::WavSpec {
        channels: buffer.spec().channels,
        sample_rate: buffer.spec().sample_rate,
        bits_per_sample: format.bits(),
        sample_format: format.hound_format(),
    }
}

fn write_samples<W: Write + std::io::Seek>(
    writer: &mut hound::WavWriter<W>,
    buffer: &SampleBuffer,
    format: WavSampleFormat,
) -> Result<()> {
    match format {
        WavSampleFormat::Float32 => {
            for sample in buffer.samples() {
                writer.write_sample(*sample)?;
            }
        }
        WavSampleFormat::Int16 => {
            for sample in buffer.samples() {
                writer.write_sample(quantize(*sample, 15) as i16)?;
            }
        }
        WavSampleFormat::Int24 => {
            for sample in buffer.samples() {
                writer.write_sample(quantize(*sample, 23))?;
            }
        }
    }
    Ok(())
}

/// Clamp to `[-1, 1)` and scale to an integer of `bits` magnitude bits.
fn quantize(sample: f32, bits: u32) -> i32 {
    let scale = (1i64 << bits) as f32;
    let scaled = (sample * scale).round();
    let max = (scale - 1.0) as i64;
    (scaled as i64).clamp(-(scale as i64), max) as i32
}

/// Write `buffer` to `path` as a WAV file.
pub fn write_wav(
    path: impl AsRef<Path>,
    buffer: &SampleBuffer,
    format: WavSampleFormat,
) -> Result<()> {
    let file = std::fs::File::create(path.as_ref())?;
    let mut writer = hound::WavWriter::new(BufWriter::new(file), spec_for(buffer, format))?;
    write_samples(&mut writer, buffer, format)?;
    writer.finalize()?;
    Ok(())
}

/// Encode `buffer` as a WAV file in memory.
pub fn encode_wav(buffer: &SampleBuffer, format: WavSampleFormat) -> Result<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut cursor, spec_for(buffer, format))?;
        write_samples(&mut writer, buffer, format)?;
        writer.finalize()?;
    }
    Ok(cursor.into_inner())
}

/// Read a WAV file into a [`SampleBuffer`].
///
/// [`crate::decode`] handles every supported container; this is the direct path
/// for the WAV files this crate writes, and the one the tests use.
pub fn read_wav(path: impl AsRef<Path>) -> Result<SampleBuffer> {
    let reader = hound::WavReader::open(path.as_ref())?;
    read_wav_from(reader)
}

/// Read a WAV file from anything readable.
pub fn read_wav_bytes(bytes: &[u8]) -> Result<SampleBuffer> {
    read_wav_from(hound::WavReader::new(std::io::Cursor::new(bytes))?)
}

fn read_wav_from<R: std::io::Read>(mut reader: hound::WavReader<R>) -> Result<SampleBuffer> {
    let spec = reader.spec();
    let out_spec = crate::buffer::AudioSpec::new(spec.sample_rate, spec.channels)?;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect::<std::result::Result<_, _>>()?
        }
    };
    SampleBuffer::new(samples, out_spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn float_wav_round_trips_exactly() {
        let buf = sine(SPEC_STEREO_48K, 1_000.0, 0.5, 0.05);
        let bytes = encode_wav(&buf, WavSampleFormat::Float32).unwrap();
        let back = read_wav_bytes(&bytes).unwrap();
        assert_eq!(back.spec(), buf.spec());
        assert_eq!(back.samples(), buf.samples());
    }

    #[test]
    fn sixteen_bit_wav_round_trips_within_a_quantisation_step() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.05);
        let bytes = encode_wav(&buf, WavSampleFormat::Int16).unwrap();
        let back = read_wav_bytes(&bytes).unwrap();
        assert_eq!(back.frame_count(), buf.frame_count());
        let worst = back
            .samples()
            .iter()
            .zip(buf.samples())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 2.0 / 32_768.0, "worst error {worst}");
    }

    #[test]
    fn twenty_four_bit_wav_round_trips_more_closely_than_sixteen() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.02);
        let err = |format| {
            let back = read_wav_bytes(&encode_wav(&buf, format).unwrap()).unwrap();
            back.samples()
                .iter()
                .zip(buf.samples())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
        };
        assert!(err(WavSampleFormat::Int24) < err(WavSampleFormat::Int16));
    }

    #[test]
    fn samples_past_full_scale_are_clamped_not_wrapped() {
        let spec = SPEC_MONO_48K;
        let buf = SampleBuffer::new(vec![2.0, -2.0, 0.0], spec).unwrap();
        let back = read_wav_bytes(&encode_wav(&buf, WavSampleFormat::Int16).unwrap()).unwrap();
        assert!(back.samples()[0] > 0.99, "positive clip wrapped");
        assert!(back.samples()[1] < -0.99, "negative clip wrapped");
    }

    #[test]
    fn writing_and_reading_a_file_round_trips() {
        let dir = std::env::temp_dir().join(format!("opsovox-core-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("round-trip.wav");
        let buf = sine(SPEC_MONO_48K, 440.0, 0.4, 0.05);
        write_wav(&path, &buf, WavSampleFormat::Float32).unwrap();
        let back = read_wav(&path).unwrap();
        assert_eq!(back.samples(), buf.samples());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unsupported_formats_are_named_as_such() {
        assert!(WavSampleFormat::from_bits(8, false).is_err());
        assert!(WavSampleFormat::from_bits(32, false).is_err());
        assert_eq!(
            WavSampleFormat::from_bits(24, false).unwrap(),
            WavSampleFormat::Int24
        );
    }
}
