# Opsovox Audio

One-pass audio clean-up: decode anything, work out what is wrong with it,
fix it, and say what was fixed.

```
opsovox-audio clean interview.m4a --profile podcast
```

```text
Quality report
──────────────
  duration        3.60 s -> 3.60 s
  loudness        -25.4 LUFS -> -16.0 LUFS
  true peak       -22.9 dBFS -> -13.8 dBFS
  noise floor     -49.4 dBFS -> -50.4 dBFS
  clipped samples 0 -> 0

Stages
──────
  ✓ denoise            subtracted a -49.4 dBFS noise floor at 1.5x over-subtraction
  · declip             nothing was clipped
  · trim_silence       there was no silence beyond the padding to trim
  ✓ normalize_loudness applied +9.8 dB to move -25.8 LUFS to the -16.0 LUFS target
  · limit              the peak is already -13.85 dBFS, under the -1.00 dBFS ceiling
```

This is **phase 1**: the two crates below, and nothing else. There is no
`mcp`, `api` or `web` crate yet.

## Workspace layout

| Crate | Directory | What it is |
| --- | --- | --- |
| `opsovox-audio-engine` | `engine/` | The audio pipeline. Pure library: buffers in, buffers plus a report out. |
| `opsovox-audio-cli` | `cli/` | The `opsovox-audio` binary. Argument parsing and printing, nothing more. |

The split is deliberate and load-bearing:

- **`opsovox-core` lives in its own repository.** It holds the format-agnostic
  media primitives — decoding, loudness, noise profiling, filters, STFT,
  resampling, WAV output — and its types speak of *media*, *samples* and
  *specs*, not of podcasts or voice. `opsovox-video` depends on that crate
  unchanged, so the audio track of an MP4 goes through the same `Decoder`, the
  same `LoudnessMeter` and the same filters. It is checked out as a sibling of
  this repository and depended on by relative path:

  ```
  ~/dev/solution/opsovox/
    opsovox-audio/     # this repository
    opsovox-core/      # https://github.com/solution-builds/opsovox-core
  ```

  That becomes a crates.io version dependency once its API is stable and it is
  published.
- **`opsovox-audio-engine` holds everything audio-specific, and no I/O
  concerns.** No command lines, no servers, no config files. The CLI today, and
  an API or MCP server later, all sit on the same functions.
- **`opsovox-audio-cli` duplicates no logic.** Every subcommand is a parse, one
  engine call, and a print.

## Build and test

```bash
cargo build --workspace            # or --release
cargo test --workspace             # 90 tests, no fixture files needed
cargo clippy --workspace --all-targets
cargo fmt --all
```

Every test builds its own input from the synthetic generators in
`opsovox_core::test_signals` — sine waves, white noise, clipped tones — so there
are no audio fixtures in the repository and nothing to download.

## Running the CLI

```bash
# Clean a recording. Writes <input>.clean.wav beside the input by default.
cargo run -p opsovox-audio-cli -- clean interview.m4a

# Pick a profile, an output path, a sample format and a rate.
cargo run -p opsovox-audio-cli -- clean talk.wav \
    --profile voiceover \
    --output talk.master.wav \
    --wav-format float32 \
    --sample-rate 44100

# Print the report without writing anything.
cargo run -p opsovox-audio-cli -- clean talk.wav --dry-run

# Convert without cleaning.
cargo run -p opsovox-audio-cli -- convert talk.flac --to wav --sample-rate 48000
```

Installed, the binary is called `opsovox-audio`:

```bash
cargo install --path cli
opsovox-audio clean interview.m4a --profile podcast
```

To try it without a recording to hand, generate one:

```bash
cargo run --manifest-path ../opsovox-core/Cargo.toml \
    --example make_test_wav -- /tmp/messy.wav
cargo run -p opsovox-audio-cli -- clean /tmp/messy.wav --profile podcast
```

### Profiles

| Profile | Loudness target | Denoise | Trim silence |
| --- | --- | --- | --- |
| `podcast` (default) | −16 LUFS | firm | yes, 100 ms padding |
| `voiceover` | −16 LUFS | aggressive | yes, 50 ms padding |
| `music` | −14 LUFS | gentle | no |

All three limit peaks to −1.0 dBFS.

## The pipeline

`AudioPipeline::auto_clean` runs:

```
decode -> analyze -> denoise -> declip -> trim_silence -> normalize_loudness -> limit
```

and `convert` encodes the result. **Every stage is a free function that can be
called on its own** — the pipeline only orders them, decides what to skip, and
collects the report:

```rust
use opsovox_audio_engine::{analyze, normalize_loudness, limit, NormalizeOptions, LimitOptions};

let report = analyze(&audio)?;
if report.integrated_lufs.is_some() {
    normalize_loudness(&mut audio, NormalizeOptions::targeting(-16.0))?;
    limit(&mut audio, LimitOptions::at_ceiling(-1.0))?;
}
```

The quality report is a first-class output, not a log: `QualityReport` carries
the input and output `Analysis`, a `StageOutcome` for every stage including the
skipped ones and why, and a list of `Warning`s about the material itself
(clipped on the way in, a noise floor too high to hide, a gain so large it will
lift that floor into the open).

## What is actually implemented

Written from the specifications rather than wrapped around a crate:

- **ITU-R BS.1770 loudness.** K-weighting as two biquad sections — the
  head-shadow high shelf and the RLB high-pass — reproducing the
  recommendation's published 48 kHz coefficients exactly, mean square over
  400 ms blocks at 75% overlap, and the two-stage gate: a −70 LUFS absolute
  floor then a −10 LU relative gate. Integrated and momentary loudness.
- **Spectral-subtraction denoising.** A Hann-window STFT at 75% overlap with
  weighted overlap-add, the measured per-bin noise magnitude subtracted with an
  over-subtraction factor, a spectral floor so the residual is shaped noise
  rather than holes, and magnitude smoothing across frames against musical
  noise. Phase is untouched.
- **Noise profiling.** Short windows ranked by energy, the quietest fraction
  kept as noise, adjacent keepers merged. Material that never drops to its floor
  yields no profile and says so, instead of inventing one.
- **Declipping.** Flat-topped runs replaced by a Catmull-Rom cubic through the
  samples either side, then attenuated so the reconstructed peaks fit back under
  the ceiling. Runs longer than a few milliseconds are saturation, not clipping,
  and are left alone.
- **Look-ahead limiting.** A running minimum over the look-ahead window, instant
  attack, exponential release, one gain envelope shared across channels so the
  stereo image does not shift.

### Phase-1 limits, stated plainly

- **WAV is the only output format.** `TargetFormat::Mp3`, `Aac`, `Flac` and
  `Opus` are defined and return `EngineError::UnsupportedFormat`, so the API and
  the CLI surface are already the right shape. Input decoding is as wide as
  symphonia: WAV, MP3, AAC/MP4, FLAC, Ogg Vorbis.
- **Loudness is integrated and momentary only.** Short-term (3 s) loudness,
  loudness range (LRA) and oversampled true peak are not implemented; the
  "true peak" the report prints is a sample peak.
- **`declip` runs after `denoise`**, following the stage order above. Spectral
  subtraction only lowers magnitudes, so on badly clipped material the peaks can
  fall below the clipping threshold before `declip` sees them, and it reports
  that it found nothing to repair. The input analysis still detects the clipping
  and the report warns about it. Call `declip` directly, before denoising, to
  repair such material; reordering the pipeline is a phase-2 decision.
- **No conformance suite.** The BS.1770 implementation is checked against the
  published coefficients and the 1 kHz anchor tone, not against the EBU
  compliance vectors.

## Licence

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
