"""
Unified CARBON-1 End-to-End Anime Dubbing Model & Rust Safetensors Exporter
===========================================================================
Integrates all 7 custom modules into one cohesive, trainable, production-ready system:
  1. SeiyuuTimbreEmotionEncoder + Persistent CharacterVoiceVault
  2. AnimeFlapVisionEncoder + AnimeLipRetargeter2D
  3. HinglishScriptAdapterLM (Japanese -> Natural Hindi/English Code-Switching with Lip-Flap Budget)
  4. FlapLockedDurationProsodyPlanner (Millisecond lip-flap alignment + Seiyuu Pitch/Energy transfer)
  5. ExpressiveOTCFMAcousticDecoder (4-step Optimal-Transport Conditional Flow Matching)
  6. CarbonVocos (Harmonic-Excited ConvNeXt Fourier 24kHz Studio Vocoder)
  7. CarbonSignWatermarker (Automatic, imperceptible, cut-resistant 32-bit CRC vocal signature)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from dubme_carbon.config import CarbonModelConfig
from dubme_carbon.dsp.audio_mel import AudioDSP
from dubme_carbon.models.acoustic_cfm import ExpressiveOTCFMAcousticDecoder
from dubme_carbon.models.anime_vision import AnimeFlapVisionEncoder, AnimeLipRetargeter2D
from dubme_carbon.models.prosody_planner import FlapLockedDurationProsodyPlanner
from dubme_carbon.models.script_adapter import HinglishScriptAdapterLM
from dubme_carbon.models.speaker_vault import CharacterVoiceVault, SeiyuuTimbreEmotionEncoder
from dubme_carbon.models.vocos_vocoder import CarbonVocos
from dubme_carbon.models.watermark import CarbonSignWatermarker, WatermarkDetectionResult
from dubme_carbon.text.hinglish_processor import EMOTION_TAGS, HinglishProcessor


@dataclass
class DubbedSegmentOutput:
    character_id: str
    voice_similarity: float
    speaker_f0_hz: float
    detected_emotion: str
    syllable_budget: int
    hinglish_script: str
    english_code_switch_ratio: float
    dubbed_vocals_24k: torch.Tensor         # [N_samples] ALWAYS watermarked with CarbonSign!
    clean_pre_watermark_24k: torch.Tensor   # [N_samples] internal diagnostic comparison only
    watermark_snr_db: float
    signature_id: int
    retargeted_roi_frames: Optional[torch.Tensor]  # [T_v, 3, H, W]
    aligned_durations: torch.Tensor


class CarbonDubbingSystem(nn.Module):
    """Complete CARBON-1 Multimodal Anime Dubbing Architecture."""

    def __init__(self, cfg: CarbonModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or CarbonModelConfig.base_lowgpu()
        self.processor = HinglishProcessor(
            src_vocab_size=self.cfg.script_adapter.src_vocab_size,
            tgt_vocab_size=self.cfg.script_adapter.tgt_vocab_size,
        )
        self.dsp = AudioDSP(self.cfg.dsp)

        spk_dim = self.cfg.speaker_vault.speaker_dim
        emo_dim = self.cfg.speaker_vault.emotion_dim

        self.speaker_encoder = SeiyuuTimbreEmotionEncoder(self.cfg.speaker_vault)
        self.vision_encoder = AnimeFlapVisionEncoder(self.cfg.anime_vision)
        self.lip_retargeter = AnimeLipRetargeter2D(
            self.cfg.anime_vision, num_visemes=self.cfg.prosody_planner.num_visemes
        )
        self.script_lm = HinglishScriptAdapterLM(self.cfg.script_adapter, emotion_dim=emo_dim)
        self.prosody_planner = FlapLockedDurationProsodyPlanner(
            self.cfg.prosody_planner, speaker_dim=spk_dim, emotion_dim=emo_dim
        )
        self.acoustic_cfm = ExpressiveOTCFMAcousticDecoder(
            self.cfg.acoustic_cfm, speaker_dim=spk_dim, emotion_dim=emo_dim
        )
        self.vocoder = CarbonVocos(self.cfg.vocos, dsp=self.dsp)
        self.watermarker = CarbonSignWatermarker(self.cfg.watermark, dsp=self.dsp)

        # Persistent in-memory CharacterVoiceVault (can be saved/loaded across episodes!)
        self.voice_vault = CharacterVoiceVault(
            speaker_dim=spk_dim,
            ema_momentum=self.cfg.speaker_vault.ema_momentum,
            similarity_threshold=self.cfg.speaker_vault.similarity_threshold,
        )

    def count_parameters(self) -> Dict[str, int]:
        modules = {
            "speaker_encoder": self.speaker_encoder,
            "vision_encoder": self.vision_encoder,
            "lip_retargeter": self.lip_retargeter,
            "script_lm": self.script_lm,
            "prosody_planner": self.prosody_planner,
            "acoustic_cfm": self.acoustic_cfm,
            "vocoder": self.vocoder,
            "watermarker": self.watermarker,
        }
        counts = {name: sum(p.numel() for p in mod.parameters()) for name, mod in modules.items()}
        counts["total"] = sum(counts.values())
        return counts

    def extract_normalized_ja_prosody(self, ja_wav: torch.Tensor) -> torch.Tensor:
        """
        Extract speaker-normalized dynamic prosody [B, 3, T_ja] from Japanese vocals:
          ch 0: delta_log_f0 (relative pitch inflection around speaker mean!)
          ch 1: voiced flag
          ch 2: utterance-normalized log energy
        """
        log_f0, voiced, log_energy = self.dsp.extract_f0_and_energy(ja_wav)
        voiced_count = voiced.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mean_f0 = (log_f0 * voiced).sum(dim=-1, keepdim=True) / voiced_count
        delta_f0 = (log_f0 - mean_f0) * voiced
        norm_energy = (log_energy - log_energy.mean(dim=-1, keepdim=True)) / (
            log_energy.std(dim=-1, keepdim=True) + 1e-4
        )
        return torch.stack([delta_f0, voiced, norm_energy], dim=1)

    @torch.no_grad()
    def dub_segment(
        self,
        ja_vocals_24k: torch.Tensor,
        ja_transcript: Optional[str] = None,
        override_hinglish_script: Optional[str] = None,
        anime_roi_frames: Optional[torch.Tensor] = None,
        character_id_hint: Optional[str] = None,
        style: str = "natural_hinglish",
        scene_context: str = "",
        signature_id: Optional[int] = None,
        ode_steps: Optional[int] = None,
        retarget_video_lips: bool = True,
    ) -> DubbedSegmentOutput:
        """
        Full end-to-end studio dubbing inference for a single segment:
          Japanese Vocal + Anime Video ROI -> Persistent Voice Recall -> Hinglish Script ->
          Flap-Locked Acoustic Synthesis -> CarbonVocos 24kHz -> Mandatory CarbonSign Watermark ->
          2D Anime Lip-Flap Retargeting!
        """
        self.eval()
        device = next(self.parameters()).device
        if ja_vocals_24k.dim() == 1:
            ja_wav = ja_vocals_24k.unsqueeze(0).to(device)
        else:
            ja_wav = ja_vocals_24k[:1].to(device)

        target_samples = ja_wav.shape[-1]
        ja_mel = self.dsp.wav_to_mel(ja_wav)  # [1, 80, T_mel]
        target_mel_len = torch.tensor([ja_mel.shape[-1]], dtype=torch.long, device=device)

        # 1. Extract disentangled Seiyuu Timbre & Acting Emotion + query/update Persistent Voice Vault!
        spk_out = self.speaker_encoder(ja_mel)
        raw_e_spk = spk_out["e_spk"]  # [1, spk_dim]
        e_emo = spk_out["e_emo"]      # [1, emo_dim]
        emo_idx = int(torch.argmax(spk_out["emo_logits"][0]).item())
        emo_tag = EMOTION_TAGS[emo_idx % len(EMOTION_TAGS)]

        ja_f0, ja_voiced, _ = self.dsp.extract_f0_and_energy(ja_wav)
        mean_f0_hz = (
            float(torch.exp(ja_f0[ja_voiced > 0.5].mean()).item())
            if (ja_voiced > 0.5).any()
            else 190.0
        )

        matched_char_id, vault_spk_vec, voice_sim = self.voice_vault.match_or_remember(
            raw_e_spk[0],
            hint_character_id=character_id_hint,
            emotion_tag=emo_tag,
            e_emo=e_emo[0],
            f0_hz=mean_f0_hz,
        )
        canonical_e_spk = vault_spk_vec.unsqueeze(0).to(device)
        char_f0_hz = self.voice_vault.profiles[matched_char_id].base_f0_hz
        spk_base_log_f0 = torch.tensor([math.log(max(65.0, char_f0_hz))], dtype=torch.float32, device=device)

        # 2. Extract 2D Anime Mouth-Flap Timeline & Isochronous Syllable Budget
        video_aperture = None
        if anime_roi_frames is not None:
            roi_in = anime_roi_frames.to(device)
            if roi_in.dim() == 4:
                roi_in = roi_in.unsqueeze(0)  # [1, Tv, 3, H, W]
            vis_out = self.vision_encoder(roi_in)
            video_aperture = vis_out["aperture"]  # [1, Tv]
            syllable_budget = int(vis_out["estimated_syllable_budget"][0].item())
        else:
            # Estimate syllable budget from Japanese mora count or duration (~4.2 syllables/sec)
            if ja_transcript:
                syllable_budget = max(2, int(round(self.processor.estimate_japanese_moras(ja_transcript) * 0.82)))
            else:
                dur_sec = float(target_samples) / float(self.cfg.dsp.sample_rate)
                syllable_budget = max(2, int(round(dur_sec * 4.2)))
            roi_in = None

        # 3. Generate or Parse Natural Hindi + English Code-Switched Dubbing Script
        if override_hinglish_script is not None and override_hinglish_script.strip():
            hinglish_text = override_hinglish_script.strip()
            pv_seq = self.processor.text_to_phonemes_and_visemes(hinglish_text)
        else:
            hinglish_text, pv_seq = self.script_lm.generate_dub_script(
                processor=self.processor,
                ja_text=ja_transcript or "待って！",
                e_emo=e_emo,
                syllable_budget=syllable_budget,
                style=style,
                emotion_tag=emo_tag,
                scene_context=scene_context,
            )

        # 4. Flap-Locked Duration & Cross-Lingual Expressive Prosody Planning
        ph_ids = torch.tensor([pv_seq.phoneme_ids], dtype=torch.long, device=device)
        vis_ids = torch.tensor([pv_seq.viseme_ids], dtype=torch.long, device=device)
        ap_targets = torch.tensor([pv_seq.aperture_targets], dtype=torch.float32, device=device)
        ja_prosody_3ch = self.extract_normalized_ja_prosody(ja_wav)

        plan_out = self.prosody_planner(
            phoneme_ids=ph_ids,
            viseme_ids=vis_ids,
            aperture_targets=ap_targets,
            e_spk=canonical_e_spk,
            e_emo=e_emo,
            target_mel_lengths=target_mel_len,
            ja_prosody_3ch=ja_prosody_3ch,
            spk_base_log_f0=spk_base_log_f0,
            video_aperture_frames=video_aperture,
        )

        # 5. Synthesize Expressive Studio Mel via 4-step Optimal-Transport Flow Matching
        synth_mel = self.acoustic_cfm.synthesize(
            acoustic_cond=plan_out["acoustic_cond"],
            e_spk=canonical_e_spk,
            e_emo=e_emo,
            frame_mask=plan_out["frame_mask"],
            n_steps=ode_steps or self.cfg.acoustic_cfm.default_ode_steps,
            seed=2026,
        )

        # 6. Reconstruct Speaker-Cloned 24kHz Studio Vocals via CarbonVocos NSF-Fourier Vocoder
        clean_wav = self.vocoder(
            mel=synth_mel,
            log_f0=plan_out["pred_log_f0"],
            e_spk=canonical_e_spk,
            target_samples=target_samples,
        )  # [1, N_samples]
        # Ensure healthy studio vocal RMS normalization (~ -16 dBFS peak-safe) so quiet untrained priors
        # or loud shouts both sit cleanly in the mix
        rms = torch.sqrt(torch.mean(clean_wav.pow(2)) + 1e-8)
        if float(rms.item()) > 1e-5:
            clean_wav = (clean_wav * (0.14 / rms)).clamp(-0.98, 0.98)

        # 7. MANDATORY CarbonSign Imperceptible Vocal Signature Embedding in EVERY Generation!
        sig_val = (signature_id if signature_id is not None else self.cfg.watermark.default_signature_id) & 0xFFF
        sig_tensor = torch.tensor([sig_val], dtype=torch.long, device=device)
        wm_out = self.watermarker.embed(clean_wav, signature_ids=sig_tensor)
        watermarked_wav = wm_out["watermarked_wav"]

        noise_power = torch.mean((watermarked_wav - clean_wav).pow(2)).clamp(min=1e-12)
        sig_power = torch.mean(clean_wav.pow(2)).clamp(min=1e-12)
        snr_db = float(10.0 * torch.log10(sig_power / noise_power).item())

        # 8. 2D Anime Lip-Flap Visual Retargeting (synchronizes cel-animated mouth flaps to Hindi visemes!)
        retargeted_frames = None
        if retarget_video_lips and roi_in is not None:
            Tv = roi_in.shape[1]
            # Find the character's most-closed and most-open frames in this clip as authentic cel style references!
            ap_curve = video_aperture[0]  # [Tv]
            closed_idx = int(torch.argmin(ap_curve).item())
            open_idx = int(torch.argmax(ap_curve).item())
            ref_closed = roi_in[0, closed_idx : closed_idx + 1].expand(Tv, -1, -1, -1)
            ref_open = roi_in[0, open_idx : open_idx + 1].expand(Tv, -1, -1, -1)

            # Resample Hindi aligned viseme IDs & target apertures from mel rate (100Hz) to video FPS (24Hz)
            mel_ap = plan_out["aligned_aperture"]  # [1, T_mel]
            vid_target_ap = F.interpolate(
                mel_ap.unsqueeze(1), size=Tv, mode="linear", align_corners=False
            ).view(Tv, 1)
            mel_vis = plan_out["aligned_viseme_ids"].float().unsqueeze(1)
            vid_target_vis = F.interpolate(mel_vis, size=Tv, mode="nearest").view(Tv).long()

            ret_out = self.lip_retargeter(
                current_roi=roi_in[0],
                ref_closed_roi=ref_closed,
                ref_open_roi=ref_open,
                target_viseme_id=vid_target_vis,
                target_aperture=vid_target_ap,
            )
            retargeted_frames = ret_out["retargeted_roi"].cpu()

        return DubbedSegmentOutput(
            character_id=matched_char_id,
            voice_similarity=round(voice_sim, 4),
            speaker_f0_hz=round(char_f0_hz, 2),
            detected_emotion=emo_tag,
            syllable_budget=syllable_budget,
            hinglish_script=hinglish_text,
            english_code_switch_ratio=round(pv_seq.english_word_ratio, 3),
            dubbed_vocals_24k=watermarked_wav[0].cpu(),
            clean_pre_watermark_24k=clean_wav[0].cpu(),
            watermark_snr_db=round(snr_db, 2),
            signature_id=sig_val,
            retargeted_roi_frames=retargeted_frames,
            aligned_durations=plan_out["aligned_durations"][0].cpu(),
        )

    def verify_vocal_signature(self, audio_24k: torch.Tensor) -> WatermarkDetectionResult:
        """Detect & verify CarbonSign vocal signature on any edited, cut, or SFX-mixed audio."""
        device = next(self.parameters()).device
        return self.watermarker.detect(audio_24k.to(device))

    def export_rust_bundle(self, export_dir: str | Path) -> Path:
        """
        Export complete trained CARBON-1 weights, config, tokenizer/G2P lexicon,
        and persistent CharacterVoiceVault into a self-contained directory ready for
        zero-Python high-speed Rust inference (`rust_inference/`)!
        """
        out_dir = Path(export_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save all model parameters + persistent buffers (mel_basis, bit_carrier, presence_beacon)
        tensors: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            tensors[k] = v.detach().cpu().float().contiguous().clone()
        save_file(tensors, str(out_dir / "carbon_model.safetensors"))

        # Save JSON model config + tokenizer/G2P tables + Voice Vault
        with (out_dir / "carbon_config.json").open("w", encoding="utf-8") as f:
            cfg_dict = self.cfg.to_dict()
            cfg_dict["watermark"]["preamble_bits"] = list(self.cfg.watermark.preamble_bits)
            json.dump(cfg_dict, f, indent=2)

        self.processor.export_metadata_json(out_dir / "tokenizer_g2p.json")
        self.voice_vault.save(out_dir / "voice_vault")
        return out_dir

    @classmethod
    def from_rust_bundle(cls, export_dir: str | Path, device: str = "cpu") -> "CarbonDubbingSystem":
        in_dir = Path(export_dir)
        with (in_dir / "carbon_config.json").open("r", encoding="utf-8") as f:
            raw = json.load(f)
        # Rehydrate via YAML-compatible structure
        from dubme_carbon.config import (
            AcousticCFMConfig,
            AnimeVisionConfig,
            AudioDSPConfig,
            CarbonSignConfig,
            ProsodyPlannerConfig,
            ScriptAdapterConfig,
            SpeakerVaultConfig,
            VocosConfig,
        )

        wm_raw = dict(raw["watermark"])
        wm_raw["preamble_bits"] = tuple(wm_raw["preamble_bits"])
        cfg = CarbonModelConfig(
            preset_name=raw.get("preset_name", "loaded"),
            dsp=AudioDSPConfig(**raw["dsp"]),
            speaker_vault=SpeakerVaultConfig(**raw["speaker_vault"]),
            anime_vision=AnimeVisionConfig(**raw["anime_vision"]),
            script_adapter=ScriptAdapterConfig(**raw["script_adapter"]),
            prosody_planner=ProsodyPlannerConfig(**raw["prosody_planner"]),
            acoustic_cfm=AcousticCFMConfig(**raw["acoustic_cfm"]),
            vocos=VocosConfig(**raw["vocos"]),
            watermark=CarbonSignConfig(**wm_raw),
        )
        system = cls(cfg).to(device)
        state = load_file(str(in_dir / "carbon_model.safetensors"), device=device)
        system.load_state_dict(state, strict=True)
        if (in_dir / "voice_vault" / "vault_meta.json").exists():
            system.voice_vault = CharacterVoiceVault.load(in_dir / "voice_vault")
        return system
