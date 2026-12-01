# DubMe Carbon (`CARBON-1`)

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) is a complete, from-scratch AI video dubbing architecture and inference framework built for **studio-grade Japanese Anime $\rightarrow$ Hindi/Hinglish dubbing**.

It pairs a full **Python (`PyTorch`)** multimodal training & video dubbing framework with a high-efficiency native **Rust (`dubme-carbon-rs`)** inference and forensic watermarking engine designed to run rapidly even on **low-end GPUs and CPUs**.

---

## Key Capabilities

1. **Natural Spoken Hindi + English Code-Switching (`HinglishScriptAdapterLM` & `HinglishProcessor`)**:
   - Adapts Japanese dialogue into punchy, conversational Hindi naturally blended with everyday English words (*"Ruko! Yeh bilkul impossible hai, captain!"*) rather than stiff bookish translations.
   - Built-in **Hindi Schwa-Deletion G2P** (`/k ə r n aː/`, never robotic `/k ə r ə n aː/`) + English dubbing lexicon + syllable-budget rescoring.
2. **Expressive Seiyuu Prosody Transfer & Persistent `CharacterVoiceVault`**:
   - Disentangles vocal-tract timbre from acting emotion (shouts, gasps, whispers, sighs) via Gradient Reversal + Orthogonality constraints.
   - **Remembers & reuses voices automatically across scenes and episodes** via EMA speaker centroids, cosine re-identification, and lockable studio voice profiles shared between Python and Rust.
3. **Dual-Stage 2D Anime Lip-Sync (`AnimeFlapVisionEncoder` + `FlapLockedDurationProsodyPlanner` + `AnimeLipRetargeter2D`)**:
   - Aligns open Hindi/English vowels to `OPEN/WIDE` 2D anime mouth flaps and bilabials (`/p, b, m/`) to `CLOSED` frames, while refining 2D cel mouth frames using character-specific scene references and Sobel ink-line preservation.
4. **High-Efficiency Synthesis (`ExpressiveOTCFMAcousticDecoder` + `CarbonVocos`)**:
   - 4-step Prior-Anchored Optimal-Transport Flow Matching + Harmonic-Excited ConvNeXt Fourier Vocoder (`24,000 Hz` iSTFT reconstruction with zero transposed-convolution aliasing).
5. **Mandatory Imperceptible & Cut-Resistant Vocal Signature (`CarbonSign`)**:
   - Automatically embeds an inaudible (`>32.5–36 dB SNR`, `0.0` in silence) 40-bit CRC-8 vocal signature into **every generated dubbed vocal**.
   - Powered by **PHAT-Whitened Coherent Circular-FFT (`P = 9,600` / `0.40s`)** in the upward-masked `2,850–5,850 Hz` band — survives loud anime SFX, BGM mixing, dynamic compression, resampling, and **cutting/splicing vocals at arbitrary sample offsets**.

---

## Quick Start

### 1. Train CARBON-1 From Scratch & Export Rust Safetensors Bundle
```bash
# Runs end-to-end training from scratch (auto-generates a synthetic multi-character anime dataset if --manifest is omitted)
python3 -m scripts.train \
  --preset nano_cpu \
  --epochs 6 \
  --checkpoint-dir checkpoints \
  --export-rust-dir checkpoints/rust_bundle
```

### 2. Dub an Anime Video (`.mp4`) & Verify `CarbonSign` Watermark (Python)
```bash
python3 -m scripts.dub_video dub \
  --bundle checkpoints/rust_bundle \
  --input-video synthetic_demo_data/demo_japanese_anime.mp4 \
  --output-video artifacts_out/dubbed_hinglish_anime.mp4 \
  --ja-text "待って！それは絶対に無理だ、隊長！" \
  --hinglish-script "Ruko! Yeh bilkul impossible hai, captain!" \
  --character-id char_ren \
  --signature-id 0x7A3

python3 -m scripts.dub_video verify \
  --bundle checkpoints/rust_bundle \
  --audio artifacts_out/dubbed_hinglish_anime_master_mix.wav
```

### 3. Build & Run High-Speed Native Rust Inference (`carbon-infer`)
```bash
cargo build --release --manifest-path rust_inference/Cargo.toml

# Synthesize watermarked 24kHz Hinglish studio vocals in pure Rust
./rust_inference/target/release/carbon-infer dub \
  --bundle checkpoints/rust_bundle \
  --ja-wav synthetic_demo_data/ja_vocals/ep01_sc01_turn000.wav \
  --script "Ruko! Yeh bilkul impossible hai, captain!" \
  --char-id char_ren \
  --sig-id 0x7A3 \
  --out artifacts_out/rust_dubbed_vocal.wav

# Verify CarbonSign signature on ANY edited, cut, or SFX-mixed WAV in <5ms
./rust_inference/target/release/carbon-infer verify \
  --bundle checkpoints/rust_bundle \
  --audio artifacts_out/rust_dubbed_vocal.wav

# Benchmark CPU Real-Time Factor (RTF)
./rust_inference/target/release/carbon-infer benchmark \
  --bundle checkpoints/rust_bundle \
  --duration-sec 5.0
```

---

## Documentation

- [Architecture & Mathematical Specification](docs/ARCHITECTURE.md)
- [500-Hour Studio Dataset Creation Guide & Segment Rules](docs/DATASET_GUIDE_500H.md)
