# 100h–500h Japanese-to-Hindi/Hinglish Dual-Track Dataset & Long-Audio Guide

**CARBON-1** is engineered to learn directly from your **100-hour (scalable to 500+ hour) real dual-version anime audio dataset**—supporting full 20-minute episodes **as well as full 1.5–3+ hour anime feature films**!

---

## 1. Folder Structure for Your 100h–500h Dual Episode / Movie Tracks

Place each episode or movie (up to **3+ hours** long) in its own subfolder:

```text
raw_100h_episodes/
├── episode_001/
│   ├── ja_vocals.wav        # REQUIRED: Full episode/movie Japanese track (clean OR noisy/BGM — auto-denoised!)
│   ├── hi_vocals.wav        # REQUIRED: Full episode/movie Hindi dubbed track (same timeline, multi-character)
│   ├── hi_subs.srt          # OPTIONAL / RECOMMENDED: Hindi/Hinglish timed subtitles (.srt, .ass, or .vtt)
│   ├── ja_subs.srt          # OPTIONAL: Japanese timed subtitles (.srt, .ass, or .vtt)
│   ├── bgm_sfx.wav          # OPTIONAL: Isolated Music & Effects stem (auto-extracted if noisy mix is given!)
│   └── video.mp4            # OPTIONAL: Matching episode/movie video for 2D anime mouth-flap ROIs
│
├── movie_01_2hr45m/
│   ├── ja_vocals.wav        # Supports up to 3+ hour continuous tracks!
│   └── hi_vocals.wav
...
```

*(Flexible filenames `ja_vocals.wav`, `ja_audio.wav`, `ja.wav`, `.mp3`, `.flac` and `hi_vocals.wav`, `hi_audio.wav`, `hi.wav`, `.mp3`, `.flac` are all auto-detected.)*

### Key Preparation Guidelines
1. **Same Timeline When Cutting OP/ED**: If you pre-cut Opening/Ending songs, cut the **exact same timestamp range** on both Japanese and Hindi tracks (and mute non-dialogue sections in-place rather than collapsing silence independently). Even if songs or background music/noise remain, **CARBON-1 automatically removes BGM/noise and skips songs**!
2. **Works With OR Without Manual `.srt` Subtitles**:
   - **If you have `.srt`/`.ass` files**: Drop them in as `hi_subs.srt` and `ja_subs.srt`—they are matched automatically to every sliced segment!
   - **If you only have the 100 hours of raw dual audio (`ja_vocals.wav` + `hi_vocals.wav`)**:
     - Pass `--auto-whisper` (uses `faster-whisper` if installed on your training machine to auto-transcribe all sliced Japanese & Hindi clips!), **OR** pass `--bundle <trained_bundle>` to transcribe with CARBON-1's own `BilingualConformerASR`, **OR** run `carbon-ingest-episodes` directly!
     - Even on segments with empty text (`""`), `CarbonTrainer` trains **Speaker Cloning, Neural Denoising, Cross-Lingual Conformer Speech Semantics, Prosody, OT-CFM, Vocoder, and CarbonSign** on 100% of your real audio using acoustic syllable scaffolds without corrupting the Script LM!

---

## 2. One-Command Automated Ingestion (`carbon-ingest-episodes`)

```bash
carbon-ingest-episodes \
  --raw-episodes-dir /path/to/raw_100h_episodes \
  --output-dataset-dir /path/to/processed_100h_dataset \
  --series-prefix studio_dub \
  --speaker-threshold 0.84
```

What `EpisodeDualTrackIngestor` performs automatically on every 20-min episode or 3-hour movie:
1. **Streaming Neural Noise & BGM Stripping**: Cleans residual background music/noise in 20s overlap-add windows if a noise floor is detected.
2. **Global Millisecond Sync Alignment**: Cross-correlates speech envelopes to fix broadcast offset drift (`±1.5s`).
3. **60s Chunked OP / ED / Insert-Song Exclusion**: Masks out any singing/theme songs on both tracks in constant RAM.
4. **Joint Dual-Track VAD + Intra-Turn Speaker Handoff Splitting**: Slices ONLY on shared pauses (`>= 240ms`), splits mid-turn speaker changes into **single-speaker** clips, and targets the **`3.0s – 12.0s`** sweet spot within **`[1.2s, 15.0s]`** bounds.
5. **Cross-Episode Multi-Speaker Clustering**: Assigns consistent `character_id`s across episodes so `CharacterVoiceVault` learns reusable character voices.

---

## 3. Training & Autonomous 3-Hour Inference Commands

```bash
# 1. Validate ingested 100h-500h dataset
carbon-validate-dataset /path/to/processed_100h_dataset/train_manifest.jsonl

# 2. Train the unified 8-expert CARBON-1 model from scratch & export Rust bundle
carbon-train \
  --manifest /path/to/processed_100h_dataset/train_manifest.jsonl \
  --preset studio_500h \
  --epochs 50 \
  --batch-size 16 \
  --lr 3e-4 \
  --checkpoint-dir checkpoints/studio_100h \
  --export-rust-dir checkpoints/studio_100h/rust_bundle

# 3. Stream-dub up to 3+ hour audio/movie tracks (Python or Native Rust!)
carbon-dub dub-audio \
  --bundle checkpoints/studio_100h/rust_bundle \
  --input-audio full_3hour_japanese_movie.wav \
  --output-audio dubbed_3hour_hindi_master.wav

./rust_inference/target/release/carbon-infer dub-long \
  --bundle checkpoints/studio_100h/rust_bundle \
  --in full_3hour_japanese_movie.wav \
  --out rust_dubbed_3hour_hindi_master.wav
```
