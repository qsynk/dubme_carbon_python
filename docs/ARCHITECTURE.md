# CARBON-1 Architecture Specification

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) is a complete, from-scratch multimodal dubbing architecture engineered specifically for **Japanese Anime $\rightarrow$ Hindi/Hinglish Studio Video Dubbing**, combining **PyTorch** model training & episode ingestion with a zero-overhead **Rust (`dubme-carbon-rs`)** inference and forensic watermark engine.

---

## 1. End-to-End System Topology

```
Japanese Anime Episode (.mp4 / Full Audio)
 ├──► Audio Demux + Spectral Vocal / BGM-SFX Separation (24 kHz)
 │     └──► [AnimeSongDetector] Automatic OP / ED / Insert-Song Detection
 │             ├──► IF SONG (OP/ED/Insert): Skip Dubbing -> Pass 100% Untouched Original Song & Video!
 │             └──► IF DIALOGUE: Proceed to Multimodal Speaker-Cloned Dubbing Pipeline ▼
 │
 ├──► [Module 1] SeiyuuTimbreEmotionEncoder (ECAPA-ConvNeXt + Physical Mel-Formant Skip + GRL Disentanglement)
 │     ├──► Persistent CharacterVoiceVault (Cosine Recall, EMA Centroid, Speaker Base-F0 Register, Voice Lock)
 │     └──► 8-Archetype Anime Emotion Vector e_emo + Speaker-Normalized Pitch/Energy Contour
 │
 ├──► [Module 2A] AnimeFlapVisionEncoder (24fps Mouth ROI -> 5-State Cel Flap Classifier + Syllable Budget K)
 │
 ├──► [Module 3] HinglishScriptAdapterLM (RoPE + SwiGLU Seq2Seq conditioned on <syl:K>, <style>, e_emo, Scene Context)
 │     └──► Natural Spoken Hindi + Everyday English Code-Switching + Hindi Schwa-Deletion G2P + 12 Anime Visemes
 │
 ├──► [Module 4] FlapLockedDurationProsodyPlanner
 │     └──► Exact-Sum Duration Allocator + Lip-Flap Boundary Optimizer + Speaker-F0-Anchored Pitch/Energy Transfer
 │
 ├──► [Module 5] ExpressiveOTCFMAcousticDecoder (Speaker-Formant-Biased Prior + 4-Step Optimal-Transport Flow Matching)
 │     └──► 80-Band Studio Log-Mel Spectrogram
 │
 ├──► [Module 6] CarbonVocos (AdaLN-Zero Speaker-Conditioned ConvNeXt + 24kHz NSF Glottal Harmonic Source-Filter + iSTFT)
 │     └──► Crisp Speaker-Cloned 24,000 Hz Studio Vocal Waveform (Preserves exact voice timbre & differentiates characters!)
 │
 ├──► [Module 7] CarbonSignWatermarker (MANDATORY on every generated dubbed vocal!)
 │     └──► PHAT-Whitened Coherent Circular-FFT (P=9,600 / 0.40s) + Neural Psychoacoustic Gain Shaper
 │           (Inaudible >31-35 dB SNR, 0.0 in silence, 40-bit CRC-8 signature surviving cuts & loud SFX)
 │
 └──► [Module 2B] AnimeLipRetargeter2D (Scene-Reference 2D Cel Mouth Compositor + Sobel Ink-Line Preservation)
       └──► Sidechain-Ducked BGM/SFX + Untouched OP/ED Songs -> Final Lip-Synced Hindi/Hinglish Master (.mp4)
```

---

## 2. Core Architectural Innovations

### 2.1 High-Fidelity Voice Cloning & Multi-Speaker Differentiation (4-Layer Timbre + Pitch Lock)
To guarantee that every character is dubbed with the **exact same vocal identity as the original** while **cleanly differentiating distinct voices** (e.g., deep villain bass vs. shonen hero baritone vs. female heroine soprano):
1. **Physical Vocal-Tract Formant Skip + ECAPA-ConvNeXt (`SeiyuuTimbreEmotionEncoder`)**: Extracts voiced Mel-cepstral mean/variance resonances alongside multi-scale ConvNeXt attentive statistics pooling, trained with **Supervised Cross-Lingual Contrastive Loss + Explicit Inter-Speaker Repulsion Margin ($\cos < 0.10$)** and **Gradient Reversal ($\text{GRL}$)** emotion disentanglement.
2. **Persistent `CharacterVoiceVault` with Baseline $F_0$ Memory**: Remembers each character's canonical embedding $\mathbf{c}_k$ AND fundamental pitch register $F_{0,k}$ across scenes and episodes.
3. **Speaker-F0-Anchored Prosody Transfer (`FlapLockedDurationProsodyPlanner`)**: Anchors predicted Hindi $\log F_0(t)$ on the speaker's true vocal register $\log F_{0,k}$ plus the Japanese seiyuu's live emotional pitch inflections $\Delta \log F_{0,\text{ja}}(t)$.
4. **Speaker-Conditioned NSF-Fourier Vocoding (`CarbonVocos`)**: Injects $\mathbf{e}_{\text{spk}}$ into **every ConvNeXt spectral block via `AdaLN-Zero`** AND excites a phase-continuous **24,000 Hz Neural Source-Filter (NSF) glottal harmonic pulse train** filtered by the speaker's vocal-tract spectral envelope—eliminating robotic phase buzz and preserving crisp speaker-specific harmonics in both Python and Rust!

### 2.2 Automatic OP / ED / Insert-Song Detection & Bypass (`AnimeSongDetector`)
Singing holds discrete musical pitches over 200ms spans ($|\log F_0(t) - \log F_0(t-20)| < 0.025$) with high continuous voicing duty cycle ($>80\%$) and low syllable-envelope coefficient of variation ($\text{std}/\text{mean} < 0.32$). Both `AnimeVideoDubbingPipeline` (Python) and `RustCarbonEngine` (`--skip-songs`) automatically detect OP, ED, and insert songs and **pass the untouched original song straight through** without dubbing over music.

### 2.3 Full-Episode Multi-Vocal Dual-Track Ingestion (`EpisodeDualTrackIngestor`)
Processes full 20–24 minute clean Japanese + Hindi episode vocal pairs (`ja_vocals.wav` + `hi_vocals.wav`) by correcting global sync drift, masking out songs, slicing on shared dual-track pauses (`3.0s – 12.0s` sweet spot), splitting mid-turn speaker handoffs, and clustering multiple voices across episodes into consistent `character_id`s.

### 2.4 Dual-Stage 2D Anime Lip-Sync & Natural Hinglish Code-Switching
- **`HinglishScriptAdapterLM` & `HinglishProcessor`**: Generates conversational Hindi naturally blended with everyday English words (*"Ruko! Yeh bilkul impossible hai, captain!"*) locked to the anime mouth-flap syllable budget `<syl:K>`, with proper **Hindi word-final and medial `VC_CV` schwa deletion**.
- **`FlapLockedDurationProsodyPlanner` + `AnimeLipRetargeter2D`**: Locks open vowels onto `OPEN/WIDE` anime flaps and bilabials (`/p, b, m/`) onto `CLOSED` frames, while refining 2D cel mouth sprites using scene-specific closed/open character references and Sobel ink-line regularization.

### 2.5 `CarbonSign`: Imperceptible, SFX-Immune, Cut-Resistant Vocal Signature
Embeds a 40-bit cyclic CRC-8 payload (`8-bit Preamble` + `0xCB Magic` + `4-bit Version` + `12-bit Signature ID` + `8-bit CRC-8`) in the upward-masked `2,850–5,850 Hz` band (`P = 9,600` samples = `0.40s`). **PHAT-Whitened Circular FFT Cross-Correlation** recovers the exact 1-sample cut offset $\hat{\tau}_0 \in [0, 9599]$ with $+39.8\text{ dB}$ processing gain—surviving loud anime SFX, BGM, compression, 16 kHz resampling, and `< 1s` vocal cutting across Python and Rust.

---

## 3. Model Capacity Presets

| Preset | Config File | Parameters | Target Hardware | ODE Steps |
| :--- | :--- | :---: | :--- | :---: |
| `carbon_nano_cpu` | `configs/carbon_nano_cpu.yaml` | ~2.6M | 2-core CPU / Edge / CI (`~4x` faster than real-time on CPU!) | 4 |
| `carbon_base_lowgpu` | `configs/carbon_base_lowgpu.yaml` | ~11.8M | 4 GB – 8 GB Low-End GPU & Modern CPU | 4 |
| `carbon_studio_500h` | `configs/carbon_studio_500h.yaml` | ~79.5M | 12 GB – 24 GB Training GPU (fast CPU/Low-GPU Rust inference) | 6 |
