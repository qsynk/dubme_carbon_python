# 500-Hour Japanese-to-Hindi/Hinglish Studio Dubbing Dataset Guide

This guide answers:
1. **What open-source datasets exist today** (and how to use them for Stage-0 pretraining).
2. **Exact single-segment duration rules** (`3.0s – 12.0s` sweet spot; `1.2s – 15.0s` hard bounds) and why they matter.
3. **Exact directory layout, audio/video technical specs, Hinglish script guidelines, and JSONL manifest schema** for building your **500-hour custom parallel anime dubbing dataset**.

---

## 1. Audit of Existing Public Datasets (Why Your 500h Dataset Is a Huge Advantage)

There is **no existing public open-source dataset** that provides aligned **Japanese Anime Vocals + Studio Expressive Hindi/Hinglish Dubbed Vocals + 2D Anime Mouth-Flap Timelines**.

However, you can optionally bootstrap **Stage-0 Pretraining** (phoneme pronunciation + emotional priors) before training on your 500h parallel anime dataset using these public corpora:
- **Japanese Expressive & Anime Speech**:
  - **JVNV** (*Japanese Versatile Emotional Voice Corpus*) & **JVS** (*Japanese Versatile Speech*, 100 speakers with parallel normal/whisper/falsetto) — trains `SeiyuuTimbreEmotionEncoder` on authentic Japanese emotional acting.
  - **SpeechBSD** (Japanese dialogue corpus with speaker/emotion metadata).
- **Hindi Studio TTS & Expressive Speech**:
  - **AI4Bharat Rasa / IndicTTS** — studio-grade expressive Hindi recordings across 6–8 emotions (*happy, sad, angry, fear, surprise, neutral*).
  - **BhasaAnuvaad** (44,000+ hours Indic speech translation ecosystem).
- **Hindi–English Code-Switching (Hinglish)**:
  - **COMI-LINGUA** & **Hinglish-Audio Dataset** — authentic conversational Hindi–English code-switched transcripts and speech for pretraining `HinglishScriptAdapterLM`.

For **true studio-grade anime dubbing** (natural Hinglish timing, battle shouts, whispers, persistent multi-episode character voices, and lip-flap isochrony), your **500-hour parallel Japanese $\leftrightarrow$ Hindi/Hinglish dataset** is the gold standard.

---

## 2. How Long Should Each Single Segment Be? (Exact Duration Rules)

| Metric | Exact Specification | Technical Reason |
| :--- | :--- | :--- |
| **Optimal Target Range** | **3.0 sec – 12.0 sec** | Gives `SeiyuuTimbreEmotionEncoder` enough voiced frames for rock-solid speaker/emotion disentanglement while keeping monotonic duration & lip-flap alignment razor-sharp. |
| **Ideal Mean Duration** | **5.5 sec – 7.5 sec** | Roughly **300,000 segments** for **500 hours** (~1–2 complete anime sentences per segment). |
| **Hard Minimum** | **1.2 sec** | Needed for short anime reactions (*"Nani?!"* $\rightarrow$ *"Kya?!"*, *"Matte!"* $\rightarrow$ *"Ruko, wait!"*). Pad 150ms of room-tone silence on start/end if a gasp is ~0.9s so it reaches $\ge 1.2\text{s}$ (and exceeds `CarbonSign`'s 0.40s watermark period by $3\times$). |
| **Hard Maximum** | **15.0 sec** | Never exceed 15 seconds in a single clip! Clips $>15\text{s}$ spike GPU VRAM during training and degrade attention precision. Split long monologues at natural breath pauses (`.`, `।`, `?`, `!`) of $\ge 250\text{ ms}$. |
| **JA vs. HI Duration Match** | **$|\Delta T| \le 0.25\text{ sec}$** | Each Hindi dubbed segment should have the **same start/end timeline** as the corresponding Japanese segment (within $\pm 0.25\text{s}$) so the Hindi dub locks onto the exact anime scene cut and mouth-flap count! |

> **Important — Preserve Scene Turn Order!**
> Do **not** shuffle utterances into isolated nameless files. Name and group segments by `episode_id`, `scene_id`, and `turn_index` (4–12 consecutive turns per scene) so `HinglishScriptAdapterLM` learns contextual pronoun/honorific continuity (*tu / tum / aap*) and `CharacterVoiceVault` learns cross-scene speaker persistence!

---

## 3. Recommended 500-Hour Dataset Composition

To ensure CARBON-1 handles shonen action, slice-of-life comedy, suspense, and sci-fi without sounding flat:

1. **Characters & Voice Actors (80 – 150 distinct speakers)**:
   - Minimum **3 – 6 hours per core recurring character** across multiple episodes (trains rock-solid `CharacterVoiceVault` recall).
   - Balanced vocal registers: young male shonen hero, high/mid female leads, deep adult/villain bass, elderly/mentor, comic-relief energetic voices.
2. **Acting Emotion Balance**:
   - `35%` Conversational / Natural (`neutral`)
   - `20%` Energetic / Happy / Comedy (`happy`, `smug`)
   - `20%` High-Intensity Action / Shouts / Battle Cries (`angry`, `panic`)
   - `15%` Emotional / Sad / Trembling / Shock Gasps (`sad`, `shock`)
   - `10%` Intimate / Cold / Dramatic Whispers (`whisper`)
3. **Hinglish Code-Switching Style Balance**:
   - `70%` **`natural_hinglish`** — Everyday spoken Hindi where natural English nouns/verbs/adjectives appear organically (*"Ruko! Plan abhi ready nahi hai!"*, *"Uska power level bahut high hai!"*, *"Mujhe tumpe full trust hai"*).
   - `20%` **`urban_hinglish`** — Modern/school/sci-fi dialogue with heavier English phrasing (*"System overload ho raha hai, backup bulao!"*).
   - `10%` **`pure_hindi`** — Historical/mythological/samurai anime arcs where pure dramatic Hindi fits the worldbuilding (*"मेरी तलवार कभी पीछे नहीं हटती!"*).

---

## 4. Exact Folder Structure & File Specifications

Organize your 500-hour dataset cleanly as follows:

```text
my_500h_anime_dataset/
├── train_manifest.jsonl          # 485 hours (~290,000 JSONL lines)
├── val_manifest.jsonl            # 10 hours  (~6,000 JSONL lines, unseen episodes!)
├── test_manifest.jsonl           # 5 hours   (~3,000 JSONL lines)
├── ja_vocals/                    # Clean isolated Japanese vocals (24kHz or 48kHz WAV, mono, 24-bit/16-bit PCM)
│   └── ep001/
│       ├── ep001_sc01_turn000.wav
│       └── ep001_sc01_turn001.wav
├── hi_vocals/                    # Clean studio Hindi/Hinglish dubbed vocals (24kHz/48kHz WAV, mono, -18 LUFS, ZERO BGM/reverb!)
│   └── ep001/
│       ├── ep001_sc01_turn000.wav
│       └── ep001_sc01_turn001.wav
├── bgm_sfx/                      # (Optional but recommended) Isolated M&E (Music & Effects) stem per segment
│   └── ep001/
│       └── ep001_sc01_turn000.wav
└── anime_rois/                   # (Optional, for Stage-2 Lip-Sync training) 24fps cropped mouth ROI tensors (.pt) or MP4s
    └── ep001/
        └── ep001_sc01_turn000.pt # Float/UInt8 tensor [T_frames, 3, 64, 64]
```

### Audio Quality Checklist (Critical for Non-Robotic Studio Sound!)
- **Sample Rate**: Record at `48,000 Hz` 24-bit WAV and resample cleanly (or store directly at `24,000 Hz` PCM WAV — `AnimeDubbingDataset` resamples automatically to `24,000 Hz`).
- **Clean Dry Vocals (`hi_vocals/` & `ja_vocals/`)**: Must contain **zero background music and zero heavy room echo** (SNR $> 35\text{ dB}$). If extracting from existing broadcast masters, use studio DME (Dialogue-Music-Effects) stems whenever available; if separating from a stereo mix, keep only segments where vocal isolation has zero musical bleed.
- **Peak & Loudness**: Normalize dialogue to **-18 LUFS** with true peaks below **-1.5 dBFS** (never hard-clipped, especially on anime battle shouts!).
- **Lead-in / Lead-out Padding**: Keep **80ms – 150ms** of clean silence at the start and end of each segment.

---

## 5. Exact `train_manifest.jsonl` Schema

Each line in `train_manifest.jsonl` is a single UTF-8 JSON object:

```json
{
  "segment_id": "ep001_sc01_turn000",
  "episode_id": "seriesA_ep001",
  "scene_id": "seriesA_ep001_sc01",
  "turn_index": 0,
  "character_id": "char_ren",
  "ja_audio_path": "ja_vocals/ep001/ep001_sc01_turn000.wav",
  "hi_audio_path": "hi_vocals/ep001/ep001_sc01_turn000.wav",
  "duration_sec": 4.25,
  "ja_transcript": "待って！それは絶対に無理だ、隊長！",
  "hi_hinglish_transcript": "Ruko! Yeh bilkul impossible hai, captain!",
  "emotion": "angry",
  "style": "natural_hinglish",
  "scene_context": "Humein abhi aage badhna hoga!",
  "bgm_sfx_path": "bgm_sfx/ep001/ep001_sc01_turn000.wav",
  "anime_roi_video_path": "anime_rois/ep001/ep001_sc01_turn000.pt",
  "mouth_flap_states": [0, 0, 2, 2, 1, 1, 0, 0, 3, 3, 2, 2]
}
```

### Transcript Writing Rules for Best Hinglish Quality
- You may write `hi_hinglish_transcript` in **Romanized Hinglish** (`"Ruko! Yeh bilkul impossible hai, captain!"`) **OR** **Devanagari Hindi + Latin English words** (`"रुको! यह बिल्कुल impossible है, captain!"`). `HinglishProcessor` natively supports both and applies Hindi schwa deletion automatically!
- Always include expressive punctuation (`!`, `?`, `...`, `,`) because CARBON-1 maps `!` to `WIDE_SHOUT` anime mouth flaps and `,` / `...` to `<pause>` lip closures!

---

## 6. Validating & Training on Your 500-Hour Dataset

1. **Validate your manifest before training** (checks every file, duration bound `1.2s–15.0s`, JA/HI sync drift, character count, and Hinglish ratio):
   ```bash
   carbon-validate-dataset /path/to/my_500h_anime_dataset/train_manifest.jsonl
   ```
2. **Train CARBON-1 from scratch**:
   ```bash
   carbon-train \
     --manifest /path/to/my_500h_anime_dataset/train_manifest.jsonl \
     --preset studio_500h \
     --epochs 50 \
     --batch-size 16 \
     --lr 3e-4 \
     --checkpoint-dir checkpoints/studio_500h \
     --export-rust-dir checkpoints/studio_500h/rust_bundle
   ```
3. **Run blazing-fast CPU / Low-End Edge Inference in Rust**:
   ```bash
   ./rust_inference/target/release/carbon-infer dub \
     --bundle checkpoints/studio_500h/rust_bundle \
     --ja-wav sample_ja.wav \
     --script "Ruko! Yeh bilkul impossible hai, captain!" \
     --char-id char_ren \
     --out dubbed_hindi.wav
   ```
