# DubMe Carbon (`CARBON-1` Unified Omni-Dubbing Model)

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) is a complete, from-scratch, state-of-the-art AI dubbing model built for **studio-grade Japanese Anime $\rightarrow$ Hindi/Hinglish dubbing**.

It fuses **8 specialist neural experts into a SINGLE unified main model** (`CarbonDubbingSystem`, exported into a single `carbon_model.safetensors` bundle), pairing a **Python (`PyTorch`)** multimodal training & 100h–500h ingestion framework with a zero-dependency **Native Rust (`dubme-carbon-rs`)** inference and 3-hour streaming engine optimized for **low-end GPUs and CPUs**.

---

## Key Capabilities (All Inside One Unified Model)

1. **Streaming Neural Noise, BGM & SFX Removal up to 3+ Hours (`StudioNeuralStemDenoiser` / `RustVocalDenoiser`)**:
   - Automatically removes background music, sound effects, and hiss in O(1) constant memory (`< 150 MB` RAM) across **up to 3+ hour anime movies & long audio tracks**, isolating clean vocals for dubbing and clean BGM/SFX for sidechain remixing.
2. **Automatic Voice Recognition & Persistent Multi-Voice Cloning (`SeiyuuTimbreEmotionEncoder` + `CharacterVoiceVault` + `CarbonVocos`)**:
   - Automatically recognizes which character is speaking (pitch-register + vocal-tract formant cosine memory, zero `--char-id` hint needed), remembers voices across 3-hour streams & episodes, and clones each speaker's exact pitch register & timbre via **AdaLN-Zero Speaker-Conditioned 24 kHz NSF-Fourier `CarbonVocos`**.
3. **Automatic Bilingual Speech Transcription (`BilingualConformerASR` / `RustConformerASR`)**:
   - Built-in Macaron **Conformer-CTC** speech recognizer (`50 Hz` RoPE Self-Attention + Depthwise-GLU Convolutions) automatically transcribes raw Japanese vocals AND learns directly from paired Japanese + Hindi episode audio tracks (including Cross-Lingual Audio-Semantic Bridge alignment).
4. **Autonomous Professional Hindi/Hinglish Dubbing Script Creation (`HinglishScriptAdapterLM` / `RustScriptAdapterLM`)**:
   - Autonomously writes punchy, natural conversational Hindi blended with everyday English words (*"Ruko! Yeh bilkul impossible hai, captain!"*) by fusing live Conformer speech semantics, transcribed Japanese dialogue, speaker persona, acting emotion, rolling scene context, and anime lip-flap syllable budgets—with authentic **Hindi Schwa-Deletion G2P**.
5. **Automatic Anime OP / ED / Insert-Song Bypass (`AnimeSongDetector`)**:
   - Detects opening, ending, and insert songs automatically and passes original songs 100% untouched.
6. **Dual-Stage 2D Anime Lip-Sync & Mandatory Cut-Resistant Vocal Signature (`CarbonSign`)**:
   - Aligns open vowels and bilabial closures to 2D cel mouth flaps (`AnimeLipRetargeter2D`, chapter-streamed for 3-hour movies) and embeds an inaudible (`>31–35 dB` SNR, `0.0` in silence) 40-bit CRC-8 vocal signature surviving loud SFX, editing, and `< 1s` vocal cutting.

---

## Quick Start

### 1. Ingest Your 100h–500h Dual-Version Episode/Movie Audio (`ja` + `hi`, up to 3+ Hours per Track)
```bash
# Automatically aligns JA & HI timelines, strips residual noise/BGM, skips OP/ED songs,
# splits multi-character turns, clusters speakers, and slices optimal 3.0s-12.0s segments!
python3 -m scripts.ingest_episodes \
  --raw-episodes-dir /path/to/raw_100h_episodes \
  --output-dataset-dir /path/to/processed_dataset \
  --series-prefix studio_dub
```

### 2. Train the Unified 8-Expert CARBON-1 Model From Scratch & Export Rust Bundle
```bash
python3 -m scripts.train \
  --manifest /path/to/processed_dataset/train_manifest.jsonl \
  --preset studio_500h \
  --epochs 50 \
  --checkpoint-dir checkpoints \
  --export-rust-dir checkpoints/rust_bundle
```

### 3. Autonomous Video or 3-Hour Long-Audio Dubbing (Python)
```bash
# A) Dub a Japanese Anime Video (.mp4, short clip or 3-hour movie — zero manual script/text needed!)
python3 -m scripts.dub_video dub \
  --bundle checkpoints/rust_bundle \
  --input-video raw_anime_episode.mp4 \
  --output-video artifacts_out/dubbed_hinglish_anime.mp4

# B) Stream-dub a Long Audio Track up to 3+ Hours (auto-denoises BGM/noise, skips songs, writes .srt!)
python3 -m scripts.dub_video dub-audio \
  --bundle checkpoints/rust_bundle \
  --input-audio raw_3hour_movie_audio.wav \
  --output-audio artifacts_out/dubbed_3hour_master.wav
```

### 4. High-Speed Native Rust Autonomous Inference & 3-Hour Streaming (`carbon-infer`)
```bash
cargo build --release --manifest-path rust_inference/Cargo.toml

# A) Autonomous single-clip dubbing in pure Rust (auto voice recognition + Japanese ASR + Hinglish script!)
./rust_inference/target/release/carbon-infer dub \
  --bundle checkpoints/rust_bundle \
  --ja-wav sample_japanese.wav \
  --denoise \
  --skip-songs \
  --out artifacts_out/rust_dubbed_vocal.wav

# B) Constant-RAM 3-Hour Long-Audio Streaming Dubber in pure Rust
./rust_inference/target/release/carbon-infer dub-long \
  --bundle checkpoints/rust_bundle \
  --in raw_3hour_movie_audio.wav \
  --out artifacts_out/rust_3hour_master.wav

# C) Verify CarbonSign signature on ANY edited, cut, or SFX-mixed WAV
./rust_inference/target/release/carbon-infer verify \
  --bundle checkpoints/rust_bundle \
  --audio artifacts_out/rust_dubbed_vocal.wav
```

---

## Documentation

- [Unified 8-Expert Architecture Specification](docs/ARCHITECTURE.md)
- [100h–500h Dual-Track Episode & Long-Audio Dataset Guide](docs/DATASET_GUIDE_500H.md)
