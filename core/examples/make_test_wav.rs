//! Write a deliberately messy WAV file, for trying the CLI by hand.
//!
//! The file holds a noise-only lead-in, a quiet tone over the same noise floor,
//! and a noise-only lead-out: enough for the pipeline's noise profiling,
//! normalisation and reporting to all have something to do.
//!
//! ```text
//! cargo run -p opsovox-core --example make_test_wav -- /tmp/messy.wav
//! cargo run -p opsovox-audio-cli -- clean /tmp/messy.wav --profile podcast
//! ```

use opsovox_core::test_signals::{mix, sine, white_noise, SPEC_STEREO_48K};
use opsovox_core::{write_wav, Result, WavSampleFormat};

fn main() -> Result<()> {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "messy.wav".to_string());

    let noise_amplitude = 0.012;
    let tone = sine(SPEC_STEREO_48K, 440.0, 0.06, 2.0);

    let mut audio = white_noise(SPEC_STEREO_48K, noise_amplitude, 0.8, 1);
    audio.append(&mix(
        &tone,
        &white_noise(SPEC_STEREO_48K, noise_amplitude, 2.0, 2),
    ))?;
    audio.append(&white_noise(SPEC_STEREO_48K, noise_amplitude, 0.8, 3))?;

    write_wav(&path, &audio, WavSampleFormat::Int24)?;
    println!(
        "wrote {path}: {:.1} s, {} Hz, {} channels",
        audio.duration_secs(),
        audio.spec().sample_rate,
        audio.spec().channels
    );
    Ok(())
}
