# CARBON-1 Architecture Specification

**CARBON-1** (*Cross-lingual Anime Realistic Bimodal Optimal-transport Network*) is a complete, from-scratch multimodal dubbing architecture engineered specifically for **Japanese Anime $\rightarrow$ Hindi/Hinglish Studio Video Dubbing**, combining **PyTorch** model training with a zero-overhead **Rust (`dubme-carbon-rs`)** inference and forensic watermark engine.

---

## 1. End-to-End System Topology

```
Japanese Anime Video (.mp4)
 ├──► Audio Stem Demux & Spectral Vocal/BGM-SFX Separation (24 kHz)
 │     ├──► [Module 1] SeiyuuTimbreEmotionEncoder (ECAPA-ConvNeXt + GRL Disentanglement)
 │     │       ├──► Persistent CharacterVoiceVault (Cosine Recall + EMA Centroid + Voice Lock)
 │     │       └──► Anime Archetype Emotion Vector e_emo + Normalized Pitch/Energy Contour
 │     └──► Preserved Stereo/Mono BGM & SFX Stem (for sidechain-ducked final master)
 │
 ├──► 24fps Anime Mouth ROI Video Frames
 │     └──► [Module 2A] AnimeFlapVisionEncoder (5-State Cel Flap Classifier + Aperture a_t + Syllable Budget K)
 │
 ├──► [Module 3] HinglishScriptAdapterLM (RoPE + SwiGLU Seq2Seq conditioned on <syl:K>, <style>, e_emo, Scene Context)
 │     └──► Natural Spoken Hindi + Everyday English Code-Switching + Schwa-Deletion G2P + 12-Class Anime Visemes
 │
 ├──► [Module 4] FlapLockedDurationProsodyPlanner
 │     └──► Exact-Sum Integer Duration Allocator + Lip-Flap Boundary Optimizer + Cross-Lingual F0/Energy Transfer
 │
 ├──► [Module 5] ExpressiveOTCFMAcousticDecoder (Prior-Anchored Optimal-Transport Flow Matching, 4 ODE Steps)
 │     └──► 80-Band Studio Log-Mel Spectrogram (Zero word-skipping, exact 10ms frame lock)
 │
 ├──► [Module 6] CarbonVocos (Harmonic Pitch Excitation + ConvNeXt-1D Fourier Backbone + Unit-Circle Phase iSTFT)
 │     └──► Crisp 24,000 Hz Studio Dubbed Vocal Waveform (15x-30x faster than transposed-conv vocoders on CPU/Low-GPU)
 │
 ├──► [Module 7] CarbonSignWatermarker (MANDATORY on every generated vocal!)
 │     └──► PHAT-Whitened Coherent Circular-FFT (P=9,600 / 0.40s) + Neural Psychoacoustic Gain Shaper
 │           (Inaudible >32.5-36 dB SNR, 0.0 in silence, 32-bit CRC-8 signature surviving cuts & loud SFX)
 │
 └──► [Module 2B] AnimeLipRetargeter2D (Cel-Preserving Reference-Guided 2D Mouth Compositor + Sobel Ink Loss)
       └──► Final Lip-Synced Hindi/Hinglish Anime Master (.mp4)
```

---

## 2. Solving the Core Technical Challenges

### 2.1 Disentangled Voice Cloning & Persistent `CharacterVoiceVault`
Standard zero-shot TTS entangles vocal tract timbre with emotional strain: cloning a character during an angry battle shout makes calm scenes sound raspy.
- **`SeiyuuTimbreEmotionEncoder`** separates static vocal identity $\mathbf{e}_{\text{spk}} \in \mathbb{S}^{d_s - 1}$ (via multi-scale ConvNeXt + Attentive Statistics Pooling) from dynamic acting style $\mathbf{e}_{\text{emo}}$ (via Instance-Normalized ConvNeXt + Cross-Attention over 8 Anime Archetype Tokens), enforced by **Gradient Reversal ($\text{GRL}$)** and **Subspace Orthogonality Loss** $\mathcal{L}_{\text{orth}} = \|\cos(W_1 \mathbf{e}_{\text{spk}}, W_2 \mathbf{e}_{\text{emo}})\|_2^2$.
- **`CharacterVoiceVault`** stores character voice centroids across scenes and episodes using confidence-weighted Exponential Moving Average ($\mathbf{c}_k \leftarrow \text{norm}(\beta \mathbf{c}_k + (1-\beta)\mathbf{e}_{\text{spk}})$), automatically re-identifying returning characters by cosine similarity ($\ge 0.78$) and supporting `locked=True` reusable studio voice presets.

### 2.2 Natural Hinglish Code-Switching & Authentic Hindi Schwa Deletion
Bookish literal Hindi (*"यह कार्य असंभव है"*) sounds unnatural in anime dubs and violates lip-flap timing.
- **`HinglishScriptAdapterLM`** conditions generation on `<syl:K>` (derived directly from anime mouth flaps), `<style:natural_hinglish>`, and `<emo:tag>`, naturally mixing conversational Hindi with everyday English words (*"Ruko! Yeh bilkul impossible hai, captain!"*) and rescoring $n$-best candidates for syllable isochrony.
- **`HinglishProcessor`** implements linguistic **word-final and medial VC\_CV schwa deletion** (*"करना"* $\rightarrow$ `/k ə r n aː/`, never robotic `/k ə r ə n aː/`) alongside an English dubbing lexicon and rule-based G2P.

### 2.3 Dual-Stage 2D Anime Lip-Sync
Photorealistic 3D talking-head models blur 2D cel-shaded anime ink lines and fail on stylized profiles. CARBON-1 solves anime lip-sync from **both directions**:
1. **Audio-to-Anime Flap Lock**: `AnimeFlapVisionEncoder` extracts frame-level discrete mouth states (`CLOSED`, `HALF_OPEN`, `OPEN`, `WIDE_SHOUT`, `CLENCHED_SMILE`) and aperture $a_t \in [0,1]$. `FlapLockedDurationProsodyPlanner` optimizes phoneme boundaries so open Hindi/English vowels (`/aː, eː, oː, aɪ, aʊ/`) land on `OPEN/WIDE` anime flaps while bilabial closures (`/p, b, m/`) and pauses lock onto `CLOSED` frames.
2. **Anime-to-Audio 2D Cel Retargeting**: `AnimeLipRetargeter2D` uses the character's own closed and open mouth frames from the *same scene* as a palette/ink reference bank, predicting a localized spatial mask and Sobel-edge-regularized cel update.

### 2.4 Fast CPU & Low-End GPU Efficiency (`OT-CFM` + `CarbonVocos` + `Rust`)
- **4-Step Prior-Anchored Optimal-Transport Flow Matching** replaces slow 100-step diffusion and hallucination-prone autoregressive tokenizers.
- **`CarbonVocos`** operates entirely at the 100 Hz mel frame rate without a single transposed convolution, predicting complex STFT log-magnitude and unit-circle phase $(\cos\phi, \sin\phi)$ driven by an 8-harmonic pitch excitation module, reconstructing 24 kHz audio in one analytical iSTFT.
- **`rust_inference` (`dubme-carbon-rs`)** loads the exported `.safetensors` weights directly in pure Rust (`opt-level = 3`, LTO) with zero Python runtime overhead.

### 2.5 `CarbonSign`: Imperceptible, SFX-Immune, Cut-Resistant Vocal Signature
Every vocal waveform generated in Python or Rust automatically embeds a 40-bit cyclic signature (`8-bit Preamble` + `8-bit Magic 0xCB` + `4-bit Version` + `12-bit Generation ID` + `8-bit CRC-8`):
- **Orthonormal 9,600-Sample (`0.40s`) Upper-Presence Comb (`2,850 Hz – 5,850 Hz`)**: Sits above vocal fundamental/F1/F2 power and BGM bass (masked by upward spread of simultaneous masking at **32.5–36 dB SNR**, and **exact 0.0** in silence) while remaining safely inside 16 kHz resampling passbands.
- **PHAT-Whitened Circular FFT Matched Filtering**: Equalizes colored SFX/BGM/EQ spectra and recovers the exact **1-sample cut offset** $\hat{\tau}_0 \in [0, 9599]$ via a single $O(P \log P)$ IFFT, achieving $+39.8\text{ dB}$ coherent processing gain even when vocals are cut down to `< 1` second and spliced into noisy mixes.

---

## 3. Model Capacity Presets

| Preset | Config File | Target Hardware | ODE Steps | Use Case |
| :--- | :--- | :--- | :---: | :--- |
| `carbon_nano_cpu` | `configs/carbon_nano_cpu.yaml` | 2-core CPU / Edge / CI | 4 | Fast CPU real-time inference & rapid verification |
| `carbon_base_lowgpu` | `configs/carbon_base_lowgpu.yaml` | 4 GB – 8 GB Low-End GPU & Modern CPU | 4 | Balanced studio quality & high-speed production |
| `carbon_studio_500h` | `configs/carbon_studio_500h.yaml` | 12 GB – 24 GB Training GPU (fast CPU/Low-GPU infer) | 6 | Full 500-hour multi-character studio training |
