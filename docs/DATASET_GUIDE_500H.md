# 500-Hour Japanese-to-Hindi/Hinglish Studio Dubbing Dataset Guide

This guide covers **both** ways to supply your 500-hour parallel anime dataset to **CARBON-1**:
1. **Workflow A (Recommended — Full-Length Episode Dual-Track Ingestion)**: Provide your complete episode-length (~20–24 min) clean Japanese vocal track and clean Hindi dubbed vocal track (with multiple characters per episode), and let `carbon-ingest-episodes` automatically align, strip any remaining songs, diarize/cluster the multiple voices, and slice into optimal `3.0s – 12.0s` training segments!
2. **Workflow B (Pre-Sliced Segment Layout)**: Direct JSONL manifest schema if you ever add pre-segmented studio takes.

---

## 1. Workflow A: Providing Full-Length Dual Episode Tracks (Multi-Character)

Since you have **full episode-length clean original Japanese vocal tracks** and **full episode-length clean Hindi dubbed vocal tracks** (with background music/noise and OP/ED songs cut out, and multiple characters speaking throughout the episode), organize each episode in a simple folder like this:

```text
raw_500h_episodes/
├── naruto_ep001/
│   ├── ja_vocals.wav        # REQUIRED: Full episode (~20m) clean Japanese vocals (all characters, BGM/OP/ED removed)
│   ├── hi_vocals.wav        # REQUIRED: Full episode (~20m) clean Hindi dubbed vocals (same timeline, all characters)
│   ├── hi_subs.srt          # RECOMMENDED: Hindi/Hinglish timed subtitles (.srt or .ass)
│   ├── ja_subs.srt          # OPTIONAL: Japanese timed subtitles (.srt or .ass)
│   ├── bgm_sfx.wav          # OPTIONAL: Isolated Music & Sound Effects (M&E) track if available
│   └── video.mp4            # OPTIONAL: Full episode video (OP/ED trimmed to match audio) for 2D anime lip-flap ROIs
│
├── naruto_ep002/
│   ├── ja_vocals.wav
│   ├── hi_vocals.wav
│   ├── hi_subs.srt
│   └── video.mp4
│
└── jujutsu_ep001/
    ├── ja_vocals.wav
    ├── hi_vocals.wav
    └── hi_subs.srt
```

### Important Rules When Preparing `ja_vocals.wav` & `hi_vocals.wav` per Episode

1. **Keep Both Tracks on the Same Episode Timeline!**:
   - When you cut the **Opening Song (OP)** and **Ending Song (ED)** (or eyecatch commercial bumpers), cut the **exact same timestamp range** from both the Japanese episode and the Hindi episode (and from `video.mp4` / `.srt` if provided) so dialogue turns happen at the same second in both files!
   - *Don't worry about small millisecond drift*: Our ingestor automatically runs envelope cross-correlation (`±1.5s` window) to snap `ja_vocals.wav` and `hi_vocals.wav` into exact millisecond sync!
   - *Safety Net for Songs*: Even if an insert song or a short piece of OP/ED remains inside an episode track, `AnimeSongDetector` automatically detects sustained musical singing and **excludes it** from speech training segments (and during inference, our dubbing pipeline also **automatically skips OP/ED/insert songs** so songs are never dubbed over!).
2. **How Background Removal Should Be Done**:
   - Mute/zero out pure non-dialogue regions rather than deleting/collapsing silent gaps in one language independently—keeping silent gaps in place preserves the exact timestamp alignment between Japanese and Hindi across all 20 minutes!
   - Export as `24,000 Hz` or `48,000 Hz` uncompressed WAV (`16-bit` or `24-bit` PCM, mono or stereo).
3. **What If You Don't Have `.srt` Transcripts Yet?**:
   - If you already have `.srt` or `.ass` subtitle files, drop them in as `ja_subs.srt` and `hi_subs.srt`.
   - If you only have the raw audio tracks (`ja_vocals.wav` and `hi_vocals.wav`), run `carbon-ingest-episodes` first to slice all clean aligned `3–12s` segments, and then batch-transcribe `hi_vocals/` + `ja_vocals/` with Whisper Large-v3 (keeping everyday English words in Hinglish as spoken, e.g., *"Ruko! Plan abhi ready hai!"*) to populate `ja_transcript` and `hi_hinglish_transcript` in `train_manifest.jsonl`!

### One-Command Automated Episode Processing (`carbon-ingest-episodes`)

Run the built-in ingestor on your `raw_500h_episodes/` folder:

```bash
carbon-ingest-episodes \
  --raw-episodes-dir /path/to/raw_500h_episodes \
  --output-dataset-dir /path/to/processed_500h_dataset \
  --series-prefix studio_dub \
  --speaker-threshold 0.84
```

**What `carbon-ingest-episodes` (`EpisodeDualTrackIngestor`) does automatically:**
1. **Global Sync Correction**: Aligns sub-second lead/lag offset between `ja_vocals.wav` and `hi_vocals.wav`.
2. **OP / ED / Insert-Song Safety Filter**: Detects and masks out any singing/musical intervals on either track.
3. **Joint Dual-Track VAD Slicing**: Cuts ONLY at shared pauses (`>= 240ms`) where both Japanese and Hindi actors are silent, targeting **3.0s – 12.0s** segments within hard bounds **[1.2s, 15.0s]**.
4. **Mid-Scene Speaker Handoff Splitting & Multi-Speaker Diarization**:
   - Detects mid-island speaker changes (using sliding pitch + 80-band vocal-tract cepstral formant cosine distance) so two characters talking back-to-back are split into clean **single-speaker** clips!
   - Clusters all voices across episodes into consistent `character_id`s (`studio_dub_spk_001`, `studio_dub_spk_002`, ...) so `CharacterVoiceVault` learns persistent character voices!
5. **Scene Context & LUFS Normalization**: Normalizes every vocal clip to studio `-18 LUFS` equivalent (`-1.2 dBFS` peak ceiling), links consecutive turns (`gap < 4.0s`) into shared `scene_id` chains, extracts 24fps anime mouth ROIs if `video.mp4` is present, and validates `train_manifest.jsonl` + `val_manifest.jsonl`!

---

## 2. Segment Duration Specification (Why `3.0s – 12.0s` Is Optimal)

| Metric | Exact Specification | Technical Reason |
| :--- | :--- | :--- |
| **Optimal Target Range** | **3.0 sec – 12.0 sec** | Gives `SeiyuuTimbreEmotionEncoder` enough voiced frames for speaker/emotion disentanglement while keeping monotonic lip-flap alignment razor-sharp. |
| **Ideal Mean Duration** | **5.5 sec – 7.5 sec** | ~**280,000 – 320,000 segments** across **500 hours** (1–2 complete anime sentences per segment). |
| **Hard Minimum** | **1.2 sec** | Supports short anime reactions (*"Nani?!"* $\rightarrow$ *"Kya?!"*, *"Ruko!"*) while spanning $3\times$ `CarbonSign`'s `0.40s` watermark period. |
| **Hard Maximum** | **15.0 sec** | Keeps training VRAM $\le$ 6–8 GB on low-end GPUs and prevents duration drift. |
| **JA vs. HI Duration Match** | **$|\Delta T| \le 0.25\text{ sec}$** | Guaranteed automatically when sliced by `carbon-ingest-episodes` on joint dual-track pauses! |

---

## 3. Workflow B: Output / Pre-Sliced Dataset Structure & `train_manifest.jsonl`

After running `carbon-ingest-episodes` (or if adding studio takes manually), your dataset has this exact layout:

```text
processed_500h_dataset/
├── ingestion_report.json         # Summary of episodes, speaker clusters, sync offsets, and excluded songs
├── train_manifest.jsonl          # Training split (~95% of episodes)
├── val_manifest.jsonl            # Validation split (~5% unseen episodes)
├── ja_vocals/
│   └── naruto_ep001/
│       └── naruto_ep001_sc001_turn000_0000.wav
├── hi_vocals/
│   └── naruto_ep001/
│       └── naruto_ep001_sc001_turn000_0000.wav
├── bgm_sfx/                      # Present if bgm_sfx.wav was supplied
└── anime_rois/                   # Present if video.mp4 was supplied ([T_frames, 3, 64, 64] .pt tensors)
```

Each line of `train_manifest.jsonl` is a JSON object:
```json
{
  "segment_id": "naruto_ep001_sc001_turn000_0000",
  "episode_id": "naruto_ep001",
  "scene_id": "naruto_ep001_sc001",
  "turn_index": 0,
  "character_id": "studio_dub_spk_001",
  "ja_audio_path": "ja_vocals/naruto_ep001/naruto_ep001_sc001_turn000_0000.wav",
  "hi_audio_path": "hi_vocals/naruto_ep001/naruto_ep001_sc001_turn000_0000.wav",
  "duration_sec": 4.35,
  "ja_transcript": "待って！それは絶対に無理だ、隊長！",
  "hi_hinglish_transcript": "Ruko! Yeh bilkul impossible hai, captain!",
  "emotion": "angry",
  "style": "natural_hinglish",
  "scene_context": "",
  "bgm_sfx_path": null,
  "anime_roi_video_path": "anime_rois/naruto_ep001/naruto_ep001_sc001_turn000_0000.pt",
  "mouth_flap_states": null
}
```

---

## 4. Validating, Training From Scratch & Running Rust Inference

```bash
# 1. Validate dataset integrity & segment statistics
carbon-validate-dataset /path/to/processed_500h_dataset/train_manifest.jsonl

# 2. Train CARBON-1 from scratch & export Safetensors bundle for Rust
carbon-train \
  --manifest /path/to/processed_500h_dataset/train_manifest.jsonl \
  --preset studio_500h \
  --epochs 50 \
  --batch-size 16 \
  --lr 3e-4 \
  --checkpoint-dir checkpoints/studio_500h \
  --export-rust-dir checkpoints/studio_500h/rust_bundle

# 3. Dub full anime videos in Python (automatically skips OP/ED/insert songs!)
carbon-dub dub \
  --bundle checkpoints/studio_500h/rust_bundle \
  --input-video raw_episode.mp4 \
  --output-video dubbed_episode_hinglish.mp4

# 4. Run high-speed CPU / Low-End GPU inference in Rust (with --skip-songs & voice recall!)
./rust_inference/target/release/carbon-infer dub \
  --bundle checkpoints/studio_500h/rust_bundle \
  --ja-wav sample_ja.wav \
  --script "Ruko! Yeh bilkul impossible hai, captain!" \
  --skip-songs \
  --out dubbed_hindi.wav
```
