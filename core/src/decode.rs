//! Decoding media into PCM, over `symphonia`.
//!
//! The [`Decoder`] trait is the only thing the rest of the workspace sees, so
//! symphonia's types stay behind this module. That is also what lets a video
//! container be handled later without touching the pipeline.

use crate::buffer::{AudioSpec, SampleBuffer};
use crate::error::{CoreError, Result};
use std::path::{Path, PathBuf};
use symphonia::core::audio::Channels;
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::{MediaSourceStream, MediaSourceStreamOptions};
use symphonia::core::meta::MetadataOptions;

/// A source of PCM buffers, whatever the container and codec were.
pub trait Decoder {
    /// The shape of the audio this decoder produces.
    fn spec(&self) -> AudioSpec;

    /// The next buffer of PCM, or `None` once the stream is exhausted.
    ///
    /// Buffer sizes follow the codec's packets and are not expected to be equal.
    fn next_buffer(&mut self) -> Result<Option<SampleBuffer>>;

    /// Playing time of the whole stream, if the container declares one.
    fn duration_secs(&self) -> Option<f64> {
        None
    }

    /// Drain the decoder into a single buffer.
    fn decode_all(&mut self) -> Result<SampleBuffer> {
        let mut out = SampleBuffer::empty(self.spec());
        while let Some(next) = self.next_buffer()? {
            out.append(&next)?;
        }
        Ok(out)
    }
}

/// A [`Decoder`] backed by symphonia's probe, demuxers and codecs.
pub struct SymphoniaDecoder {
    reader: Box<dyn FormatReader + 'static>,
    decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    spec: AudioSpec,
    duration_secs: Option<f64>,
    scratch: Vec<f32>,
}

impl std::fmt::Debug for SymphoniaDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SymphoniaDecoder")
            .field("spec", &self.spec)
            .field("track_id", &self.track_id)
            .field("duration_secs", &self.duration_secs)
            .finish_non_exhaustive()
    }
}

impl SymphoniaDecoder {
    /// Open a media file, using its extension as a hint to the probe.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)?;
        let mss = MediaSourceStream::new(Box::new(file), MediaSourceStreamOptions::default());
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        Self::from_stream(mss, hint, Some(path.to_path_buf()))
    }

    /// Decode from bytes already in memory.
    pub fn from_bytes(bytes: Vec<u8>, extension_hint: Option<&str>) -> Result<Self> {
        let source = std::io::Cursor::new(bytes);
        let mss = MediaSourceStream::new(Box::new(source), MediaSourceStreamOptions::default());
        let mut hint = Hint::new();
        if let Some(ext) = extension_hint {
            hint.with_extension(ext);
        }
        Self::from_stream(mss, hint, None)
    }

    fn from_stream(
        mss: MediaSourceStream<'static>,
        hint: Hint,
        origin: Option<PathBuf>,
    ) -> Result<Self> {
        let reader = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(to_core_error)?;

        let track = reader
            .default_track(TrackType::Audio)
            .or_else(|| {
                reader
                    .tracks()
                    .iter()
                    .find(|t| t.codec_params.as_ref().and_then(|p| p.audio()).is_some())
            })
            .ok_or_else(|| CoreError::NoAudioTrack(origin.unwrap_or_default()))?;

        let track_id = track.id;
        let time_base = track.time_base;
        let duration = track.duration;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .ok_or_else(|| CoreError::Decode("audio track has no codec parameters".into()))?
            .clone();

        let sample_rate = params
            .sample_rate
            .ok_or_else(|| CoreError::Decode("track does not declare a sample rate".into()))?;
        let channels = params
            .channels
            .as_ref()
            .map(Channels::count)
            .ok_or_else(|| CoreError::Decode("track does not declare a channel layout".into()))?;
        let spec = AudioSpec::new(
            sample_rate,
            u16::try_from(channels)
                .map_err(|_| CoreError::Decode("implausible channel count".into()))?,
        )?;

        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .map_err(to_core_error)?;

        let duration_secs = match (time_base, duration) {
            (Some(tb), Some(d)) => tb.calc_duration(d).map(|t| t.as_secs_f64()),
            _ => None,
        };

        Ok(Self {
            reader,
            decoder,
            track_id,
            spec,
            duration_secs,
            scratch: Vec::new(),
        })
    }
}

fn to_core_error(err: SymphoniaError) -> CoreError {
    match err {
        SymphoniaError::IoError(io) => CoreError::Io(io),
        other => CoreError::Decode(other.to_string()),
    }
}

impl Decoder for SymphoniaDecoder {
    fn spec(&self) -> AudioSpec {
        self.spec
    }

    fn duration_secs(&self) -> Option<f64> {
        self.duration_secs
    }

    fn next_buffer(&mut self) -> Result<Option<SampleBuffer>> {
        loop {
            let packet = match self.reader.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => return Ok(None),
                Err(SymphoniaError::IoError(ref io))
                    if io.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    return Ok(None)
                }
                Err(err) => return Err(to_core_error(err)),
            };

            if packet.track_id != self.track_id {
                continue;
            }

            match self.decoder.decode(&packet) {
                Ok(decoded) => {
                    let channels = decoded.spec().channels().count();
                    let frames = decoded.frames();
                    if frames == 0 {
                        continue;
                    }
                    self.scratch.clear();
                    self.scratch.resize(frames * channels, 0.0);
                    decoded.copy_to_slice_interleaved(&mut self.scratch);
                    let spec = AudioSpec::new(
                        decoded.spec().rate(),
                        u16::try_from(channels)
                            .map_err(|_| CoreError::Decode("implausible channel count".into()))?,
                    )?;
                    return Ok(Some(SampleBuffer::new(
                        std::mem::take(&mut self.scratch),
                        spec,
                    )?));
                }
                // A decoder may ask to be reset at a stream discontinuity, and
                // may report a single corrupt packet. Neither ends the stream.
                Err(SymphoniaError::ResetRequired) => continue,
                Err(SymphoniaError::DecodeError(_)) => continue,
                Err(err) => return Err(to_core_error(err)),
            }
        }
    }
}

/// Decode a whole media file into one buffer.
pub fn decode_file(path: impl AsRef<Path>) -> Result<SampleBuffer> {
    SymphoniaDecoder::open(path)?.decode_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::{encode_wav, WavSampleFormat};
    use crate::test_signals::{sine, SPEC_MONO_48K, SPEC_STEREO_48K};

    #[test]
    fn decodes_a_wav_it_wrote_itself() {
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1);
        let bytes = encode_wav(&buf, WavSampleFormat::Float32).unwrap();
        let mut decoder = SymphoniaDecoder::from_bytes(bytes, Some("wav")).unwrap();
        assert_eq!(decoder.spec(), SPEC_MONO_48K);
        let decoded = decoder.decode_all().unwrap();
        assert_eq!(decoded.frame_count(), buf.frame_count());
        let worst = decoded
            .samples()
            .iter()
            .zip(buf.samples())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "worst sample error {worst}");
    }

    #[test]
    fn decodes_stereo_sixteen_bit() {
        let buf = sine(SPEC_STEREO_48K, 440.0, 0.4, 0.1);
        let bytes = encode_wav(&buf, WavSampleFormat::Int16).unwrap();
        let mut decoder = SymphoniaDecoder::from_bytes(bytes, Some("wav")).unwrap();
        assert_eq!(decoder.spec().channels, 2);
        let decoded = decoder.decode_all().unwrap();
        assert_eq!(decoded.frame_count(), buf.frame_count());
        assert!((decoded.rms() - buf.rms()).abs() < 1e-3);
    }

    #[test]
    fn next_buffer_eventually_returns_none() {
        let buf = sine(SPEC_MONO_48K, 440.0, 0.3, 0.05);
        let bytes = encode_wav(&buf, WavSampleFormat::Int16).unwrap();
        let mut decoder = SymphoniaDecoder::from_bytes(bytes, Some("wav")).unwrap();
        let mut frames = 0;
        let mut buffers = 0;
        while let Some(chunk) = decoder.next_buffer().unwrap() {
            frames += chunk.frame_count();
            buffers += 1;
            assert!(buffers < 10_000, "decoder did not terminate");
        }
        assert_eq!(frames, buf.frame_count());
        assert!(decoder.next_buffer().unwrap().is_none());
    }

    #[test]
    fn decoding_a_file_matches_what_was_written() {
        let dir = std::env::temp_dir().join(format!("opsovox-decode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tone.wav");
        let buf = sine(SPEC_MONO_48K, 1_000.0, 0.5, 0.1);
        crate::encode::write_wav(&path, &buf, WavSampleFormat::Float32).unwrap();
        let decoded = decode_file(&path).unwrap();
        assert_eq!(decoded.spec(), buf.spec());
        assert_eq!(decoded.frame_count(), buf.frame_count());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn garbage_is_rejected_rather_than_guessed_at() {
        let err = SymphoniaDecoder::from_bytes(vec![0u8; 4096], Some("wav"));
        assert!(err.is_err());
    }

    #[test]
    fn a_missing_file_reports_io_not_decode() {
        let err = SymphoniaDecoder::open("/nonexistent/opsovox/none.wav").unwrap_err();
        assert!(matches!(err, CoreError::Io(_)), "got {err:?}");
    }
}
