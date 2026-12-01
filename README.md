# DubMe Carbon (`CARBON-1`)

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) is a complete, from-scratch AI video dubbing architecture and inference framework built for **studio-grade Japanese Anime $\rightarrow$ Hindi/Hinglish dubbing**.

It pairs a complete **Python (`PyTorch`)** multimodal training, full-episode ingestion, and video dubbing framework with a high-efficiency native **Rust (`dubme-carbon-rs`)** inference and forensic vocal-signature engine designed to run rapidly on **low-end GPUs and CPUs**.

---

## Key Capabilities

1. **True Voice Cloning, Persistent Voice Memory & Multi-Voice Differentiation**:
   - Disentangles vocal-tract timbre from acting emotion via `SeiyuuTimbreEmotionEncoder` (ECAPA-ConvNeXt + Physical Mel-Formant Skip + Gradient Reversal + Inter-Speaker Repulsion Margin).
   - Preserves each character's exact fundamental pitch register ($F_0$) and vocal-tract formants via `CharacterVoiceVault` + **AdaLN-Zero Speaker-Conditioned NSF-Fourier `CarbonVocos`** (`24,000 Hz` glottal harmonic source-filter + ConvNeXt iSTFT), remembering voices across scenes & episodes while cleanly differentiating distinct characters.
2. **Natural Spoken Hindi + English Code-Switching (`HinglishScriptAdapterLM` & `HinglishProcessor`)**:
   - Generates punchy conversational Hindi blended organically with everyday English words (*"Ruko! Yeh bilkul impossible hai, captain!"*) locked to anime lip-flap syllable budgets, with authentic **Hindi Schwa-Deletion G2P**.
3. **Automatic Anime OP / ED / Insert-Song Detection & Bypass (`AnimeSongDetector`)**:
   - Automatically detects opening, ending, and insert songs in both Python video dubbing and Rust (`--skip-songs`), skipping dubbing on song intervals so original anime songs remain 100% untouched.
4. **Full-Length Multi-Vocal Dual-Episode Ingestion (`carbon-ingest-episodes`)**:
   - Accepts full 20–24 minute episode pairs (`ja_vocals.wav` + `hi_vocals.wav` with multiple characters), auto-aligns broadcast offsets, strips any remaining songs, splits mid-turn speaker changes, clusters speakers across episodes, and slices optimal `3.0s – 12.0s` training segments.
5. **Dual-Stage 2D Anime Lip-Sync (`AnimeFlapVisionEncoder` + `FlapLockedDurationProsodyPlanner` + `AnimeLipRetargeter2D`)**:
   - Locks open Hindi/English vowels onto `OPEN/WIDE` 2D anime mouth flaps and bilabials (`/p, b, m/`) onto `CLOSED` frames, plus scene-reference 2D cel mouth retargeting with Sobel ink-line preservation.
6. **Mandatory Imperceptible & Cut-Resistant Vocal Signature (`CarbonSign`)**:
   - Automatically embeds an inaudible (`>31–35 dB` SNR, `0.0` in silence) 40-bit CRC-8 vocal signature into **every generated dubbed vocal**, surviving loud anime SFX, BGM, compression, resampling, and `< 1s` vocal cutting at arbitrary sample offsets across Python and Rust.

---

## Quick Start

### 1. Ingest Full-Length Dual Episode Tracks (`ja_vocals.wav` + `hi_vocals.wav`)
```bash
# Place each episode's full clean Japanese & Hindi vocal tracks under raw_episodes/<ep_id>/{ja_vocals.wav,hi_vocals.wav}
python3 -m scripts.ingest_episodes \
  --raw-episodes-dir raw_episodes \
  --output-dataset-dir processed_500h_dataset \
  --series-prefix anime_dub
```

### 2. Train CARBON-1 From Scratch & Export Rust Safetensors Bundle
```bash
# Pass --manifest processed_500h_dataset/train_manifest.jsonl (or omit --manifest to run a synthetic multi-character smoke test)
python3 -m scripts.train \
  --preset nano_cpu \
  --epochs 6 \
  --checkpoint-dir checkpoints \
  --export-rust-dir checkpoints/rust_bundle
```

### 3. Dub an Anime Video (`.mp4`) & Verify `CarbonSign` Watermark (Python)
```bash
# Automatically skips OP/ED/insert songs, recalls persistent character voices, retargets 2D mouth flaps, and embeds CarbonSign!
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

### 4. Build & Run High-Speed Native Rust Inference (`carbon-infer`)
```bash
cargo build --release --manifest-path rust_inference/Cargo.toml

# Synthesize speaker-cloned, watermarked 24kHz Hinglish vocals in pure Rust (with --skip-songs protection)
./rust_inference/target/release/carbon-infer dub \
  --bundle checkpoints/rust_bundle \
  --ja-wav synthetic_demo_data/ja_vocals/ep01_sc01_turn000.wav \
  --script "Ruko! Yeh bilkul impossible hai, captain!" \
  --char-id char_ren \
  --sig-id 0x7A3 \
  --skip-songs \
  --out artifacts_out/rust_dubbed_vocal.wav

# Verify CarbonSign signature on ANY edited, cut, or SFX-mixed WAV
./rust_inference/target/release/carbon-infer verify \
  --bundle checkpoints/rust_bundle \
  --audio artifacts_out/rust_dubbed_vocal.wav
```

---

## Documentation

- [Architecture & Mathematical Specification](docs/ARCHITECTURE.md)
- [500-Hour Full-Episode & Segment Dataset Guide](docs/DATASET_GUIDE_500H.md)
