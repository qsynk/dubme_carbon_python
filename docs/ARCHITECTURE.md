# CARBON-1 Unified 8-Expert Omni-Dubbing Architecture

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) fuses **8 specialist neural experts into a single unified end-to-end model** (`CarbonDubbingSystem`, serialized as one `carbon_model.safetensors` bundle), shared 1:1 between **PyTorch** training and native **Rust (`dubme-carbon-rs`)** CPU/low-GPU streaming inference.

---

## 1. Unified Single-Model Multi-Expert Topology (Supports up to 3+ Hours)

```
Raw Japanese Anime Video / 3-Hour Long Audio Track
 │
 ├──► [Expert 0] StudioNeuralStemDenoiser / RustVocalDenoiser (O(1) RAM 20s Overlap-Add Streaming)
 │     ├──► Clean Isolated Japanese Vocals (24 kHz, Noise & BGM Stripped)
 │     └──► Clean Isolated BGM / SFX Accompaniment Stem (Preserved for Sidechain Remixing)
 │
 ├──► [AnimeSongDetector] Automatic OP / ED / Insert-Song Bypass (200ms Note-Hold + Voicing + Envelope CV)
 │     ├──► IF SONG: Skip Dubbing -> Pass 100% Untouched Original Song & Video!
 │     └──► IF DIALOGUE: Multi-Speaker VAD + Intra-Turn Speaker-Change Diarizer ▼
 │
 ├──► [Expert 1] SeiyuuTimbreEmotionEncoder + Persistent CharacterVoiceVault
 │     ├──► Automatic Voice Recognition (Vocal-Tract Formant Cosine + Pitch-Register Gate, Zero Hint Needed!)
 │     └──► Canonical Speaker Timbre e_spk + Base-F0 Register + 8-Archetype Emotion Vector e_emo
 │
 ├──► [Expert 2] BilingualConformerASR / RustConformerASR (Macaron SwiGLU + RoPE MHA + Depthwise-GLU Conv)
 │     ├──► Automatic Japanese Speech Transcription (`ja_ctc_head` -> Kana/Kanji/UTF-8 text)
 │     ├──► Bilingual Hindi Audio Learning (`hi_ctc_head` + Cross-Lingual Audio-Semantic Bridge on 100h-500h pairs)
 │     └──► 12.5 Hz Continuous Audio-Semantic Memory Tokens (`audio_mem`)
 │
 ├──► [Expert 3A] AnimeFlapVisionEncoder (24fps Mouth ROI -> 5-State Cel Flap Classifier + Syllable Budget K)
 │
 ├──► [Expert 4] HinglishScriptAdapterLM / RustScriptAdapterLM (Multimodal RoPE + SwiGLU Encoder-Decoder)
 │     ├──► Fuses [e_emo, e_spk, <syl:K>, Conformer audio_mem, Transcribed ja_text, Rolling scene_context]
 │     └──► Autonomously Creates Natural Spoken Hindi + Everyday English Code-Switched Script + Schwa-Deleted IPA
 │
 ├──► [Expert 5] FlapLockedDurationProsodyPlanner
 │     └──► Exact-Sum Lip-Flap Duration Allocator + Speaker-F0-Anchored Cross-Lingual Pitch/Energy Transfer
 │
 ├──► [Expert 6] ExpressiveOTCFMAcousticDecoder (Speaker-Formant-Biased Prior + 4-Step Optimal-Transport ODE)
 │
 ├──► [Expert 7] CarbonVocos (AdaLN-Zero Speaker-Conditioned ConvNeXt + 24kHz NSF Glottal Source-Filter + iSTFT)
 │     └──► Studio-Realistic Speaker-Cloned 24,000 Hz Hindi/Hinglish Vocal Waveform
 │
 ├──► [Expert 8] CarbonSignWatermarker (MANDATORY on every generated dubbed vocal!)
 │     └──► PHAT-Whitened Circular-FFT (P=9,600 / 0.40s) 40-bit CRC-8 Imperceptible Cut-Resistant Signature
 │
 └──► [Expert 3B] AnimeLipRetargeter2D (60s Chapter-Streamed Cel Mouth Compositor) + Sidechain BGM Ducking
       └──► Final Lip-Synced Master (.mp4 / 3h .wav) + Timestamped Character & Hinglish Script (.srt)
```

---

## 2. Key Technical Mechanisms

1. **Constant-RAM 3+ Hour Streaming (`StudioNeuralStemDenoiser` & Chapter Pipeline)**:
   - Both Python (`dub_long_audio`, `dub_video`) and Rust (`dub-long`) stream disk-to-disk in 20–60s windows so a **3-hour anime film (`10,800 seconds`)** executes in `< 150–400 MB` RAM without full-file STFT or PNG frame explosions.
2. **Joint Bilingual Speech & Script Learning from Real Dual-Track Audio (`100h–500h`)**:
   - `BilingualConformerASR` trains simultaneously on Japanese vocals (`ja_ctc_head`), Hindi dubbed vocals (`hi_ctc_head`), and a **Cross-Lingual Audio-Semantic Bridge** (`1 - cos(z_ja, z_hi)`), while `HinglishScriptAdapterLM` trains with **30% text modality dropout** so it understands unspoken vocal tone, urgency, and phrasing directly from speech as well as ASR transcripts.
3. **4-Layer Voice Cloning & Automatic Speaker Recognition**:
   - Combines voiced Mel-formant skip connections, supervised contrastive + inter-speaker repulsion margin, pitch-register-gated `CharacterVoiceVault` recall, speaker-$F_0$-anchored prosody transfer, and `AdaLN-Zero` + 24 kHz NSF glottal harmonic vocoding.
4. **`CarbonSign` Forensic Vocal Signature**:
   - Inaudible (`>31–35 dB` SNR, `0.0` in silence) 40-bit cyclic CRC-8 watermark in `2,850–5,850 Hz` surviving loud SFX, dynamic compression, resampling, and `< 1s` vocal cutting at arbitrary sample offsets.

---

## 3. Unified Omni-Model Presets

| Preset | Config File | Parameters | Target Hardware | ODE Steps |
| :--- | :--- | :---: | :--- | :---: |
| `carbon_nano_cpu` | `configs/carbon_nano_cpu.yaml` | ~3.39M | 2-core CPU / Edge / CI (`~3–4x` faster than real-time on CPU!) | 4 |
| `carbon_base_lowgpu` | `configs/carbon_base_lowgpu.yaml` | ~16.50M | 4 GB – 8 GB Low-End GPU & Modern CPU | 4 |
| `carbon_studio_500h` | `configs/carbon_studio_500h.yaml` | ~118.13M | 12 GB – 24 GB Training GPU for 100h–500h Studio Corpora | 6 |
