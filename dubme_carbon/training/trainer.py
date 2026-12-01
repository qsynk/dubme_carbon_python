"""
CARBON-1 Unified 8-Expert End-to-End From-Scratch Trainer
=========================================================
Jointly trains ALL 8 neural experts inside `CarbonDubbingSystem` from random initialization:
  0. StudioNeuralStemDenoiser (Self-supervised BGM + SFX + noise separation loss)
  1. SeiyuuTimbreEmotionEncoder (Cross-lingual speaker contrastive + repulsion + emotion CE + GRL)
  2. BilingualConformerASR (Japanese CTC + Hindi/Hinglish CTC + Cross-Lingual Audio-Semantic Bridge!)
  3. AnimeFlapVisionEncoder & AnimeLipRetargeter2D (Flap CE + L1 + Sobel sharp ink-line loss)
  4. HinglishScriptAdapterLM (Multimodal Audio+Text+Persona CE + 30% Text Modality Dropout + Isochrony)
  5. FlapLockedDurationProsodyPlanner (Duration + Speaker-F0 Pitch + Voiced + Energy loss)
  6. ExpressiveOTCFMAcousticDecoder (Optimal-Transport Flow Matching + Formant-Biased Prior Mel loss)
  7. CarbonVocos + CarbonSign Watermarker (Multi-Res STFT + Bark Psychoacoustic Cut/SFX Attack loss)

Supports BOTH fully transcribed parallel studio datasets AND raw/semi-supervised 100h-500h dual-track
anime episode audio (`ja_vocals.wav` + `hi_vocals.wav`)!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dubme_carbon.config import TrainingConfig
from dubme_carbon.models.anime_vision import sobel_edge_loss
from dubme_carbon.models.carbon_system import CarbonDubbingSystem
from dubme_carbon.models.prosody_planner import allocate_integer_durations
from dubme_carbon.models.watermark import DifferentiableWatermarkAttackSuite
from dubme_carbon.text.hinglish_processor import EMOTION_TAGS
from dubme_carbon.training.losses import (
    BarkPsychoacousticWatermarkLoss,
    MultiResolutionSTFTLoss,
    SupervisedSpeakerContrastiveLoss,
)


class CarbonTrainer:
    def __init__(
        self,
        system: CarbonDubbingSystem,
        train_cfg: TrainingConfig | None = None,
        device: str = "cpu",
    ) -> None:
        self.cfg = train_cfg or TrainingConfig()
        self.device = torch.device(device)
        self.system = system.to(self.device)

        self.mr_stft_loss = MultiResolutionSTFTLoss().to(self.device)
        self.spk_con_loss = SupervisedSpeakerContrastiveLoss().to(self.device)
        self.wm_loss_fn = BarkPsychoacousticWatermarkLoss().to(self.device)
        self.ctc_loss_fn = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
        self.attack_suite = DifferentiableWatermarkAttackSuite(
            sample_rate=self.system.cfg.dsp.sample_rate,
            step_samples=1200,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.system.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            betas=(0.9, 0.98),
        )

    def _masked_ctc_loss(
        self,
        log_probs_btc: torch.Tensor,
        input_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        valid_idx = torch.nonzero(valid_mask & (input_lengths >= target_lengths), as_tuple=False).view(-1)
        if valid_idx.numel() == 0:
            return log_probs_btc.sum() * 0.0
        lp = log_probs_btc[valid_idx].transpose(0, 1)  # [T, B_v, V]
        in_l = input_lengths[valid_idx]
        tgt_l = target_lengths[valid_idx]
        flat_targets = torch.cat([targets[i, : tgt_l[k]] for k, i in enumerate(valid_idx.tolist())], dim=0)
        return self.ctc_loss_fn(lp, flat_targets, in_l, tgt_l)

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.system.train()
        self.optimizer.zero_grad(set_to_none=True)

        ja_wav = batch["ja_wav"].to(self.device)
        hi_wav = batch["hi_wav"].to(self.device)
        src_ids = batch["src_ids"].to(self.device)
        tgt_ids = batch["tgt_ids"].to(self.device)
        ja_ctc_ids = batch["ja_ctc_ids"].to(self.device)
        ja_ctc_lengths = batch["ja_ctc_lengths"].to(self.device)
        hi_ctc_ids = batch["hi_ctc_ids"].to(self.device)
        hi_ctc_lengths = batch["hi_ctc_lengths"].to(self.device)
        has_ja_text = batch["has_ja_text"].to(self.device)
        has_hi_text = batch["has_hi_text"].to(self.device)

        phoneme_ids = batch["phoneme_ids"].to(self.device)
        viseme_ids = batch["viseme_ids"].to(self.device)
        aperture_targets = batch["aperture_targets"].to(self.device)
        roi_frames = batch["roi_frames"].to(self.device)
        flap_labels = batch["flap_labels"].to(self.device)
        spk_labels = batch["spk_labels"].to(self.device)
        emo_labels = batch["emo_labels"].to(self.device)
        syllable_counts = batch["syllable_counts"].to(self.device)

        # --- DSP Ground Truth Extraction ---
        ja_mel = self.system.dsp.wav_to_mel(ja_wav)
        hi_mel = self.system.dsp.wav_to_mel(hi_wav)
        T_mel = hi_mel.shape[-1]
        mel_lengths = torch.clamp(
            batch["wav_lengths"].to(self.device) // self.system.cfg.dsp.hop_length + 1,
            min=4,
            max=T_mel,
        )
        frame_idx = torch.arange(T_mel, device=self.device).unsqueeze(0)
        mel_mask = (frame_idx < mel_lengths.unsqueeze(1)).unsqueeze(1).float()  # [B, 1, T_mel]

        hi_log_f0, hi_voiced, hi_log_energy = self.system.dsp.extract_f0_and_energy(hi_wav)
        ja_prosody_3ch = self.system.extract_normalized_ja_prosody(ja_wav)

        # --- 0. Expert 0: StudioNeuralStemDenoiser Mix-and-Separate Loss ---
        crop_mel_frames = min(101, T_mel)
        hop = self.system.cfg.dsp.hop_length
        crop_samples = max(hop, (crop_mel_frames - 1) * hop)
        gt_crop_wav = hi_wav[:, :crop_samples]
        t_axis = torch.arange(crop_samples, device=self.device, dtype=torch.float32) / float(
            self.system.cfg.dsp.sample_rate
        )
        bgm_pad = 0.06 * (
            torch.sin(2.0 * math.pi * 220.0 * t_axis) + 0.6 * torch.sin(2.0 * math.pi * 329.6 * t_axis)
        ).unsqueeze(0)
        broadband_sfx = 0.04 * torch.randn_like(gt_crop_wav)
        loss_denoiser = self.system.vocal_denoiser.compute_loss(gt_crop_wav, bgm_pad + broadband_sfx)

        # --- 1. Expert 1: Speaker Voice Recognition & Emotion Disentanglement Loss ---
        spk_ja = self.system.speaker_encoder(ja_mel, mel_mask)
        spk_hi = self.system.speaker_encoder(hi_mel, mel_mask)

        loss_spk = (
            self.spk_con_loss(spk_ja["e_spk"], spk_hi["e_spk"], spk_labels)
            + 0.5 * F.cross_entropy(spk_ja["emo_logits"], emo_labels)
            + 0.25 * F.cross_entropy(spk_ja["adv_emo_logits"], emo_labels)
            + 0.5 * (spk_ja["orth_loss"] + spk_hi["orth_loss"])
        )

        # --- 2. Expert 2: Bilingual Conformer ASR + Cross-Lingual Audio-Semantic Bridge Loss ---
        asr_ja = self.system.conformer_asr(ja_mel, mel_lengths, lang="ja")
        asr_hi = self.system.conformer_asr(hi_mel, mel_lengths, lang="hi")

        loss_ja_ctc = self._masked_ctc_loss(
            asr_ja["ja_log_probs"], asr_ja["sub_lengths"], ja_ctc_ids, ja_ctc_lengths, has_ja_text
        )
        loss_hi_ctc = self._masked_ctc_loss(
            asr_hi["hi_log_probs"], asr_hi["sub_lengths"], hi_ctc_ids, hi_ctc_lengths, has_hi_text
        )

        # Cross-lingual speech bridge: aligns Japanese spoken semantics to Hindi dubbed spoken semantics directly from audio!
        ja_mem_m = asr_ja["audio_mem_mask"].float().unsqueeze(-1)
        hi_mem_m = asr_hi["audio_mem_mask"].float().unsqueeze(-1)
        pooled_ja_sem = (asr_ja["audio_mem"] * ja_mem_m).sum(dim=1) / ja_mem_m.sum(dim=1).clamp(min=1.0)
        pooled_hi_sem = (asr_hi["audio_mem"].detach() * hi_mem_m).sum(dim=1) / hi_mem_m.sum(dim=1).clamp(min=1.0)
        loss_audio_bridge = (1.0 - F.cosine_similarity(pooled_ja_sem, pooled_hi_sem, dim=-1)).mean()
        loss_asr = loss_ja_ctc + 0.75 * loss_hi_ctc + 0.40 * loss_audio_bridge

        # --- 3. Expert 3: 2D Anime Flap Vision & Cel Lip Retargeter Loss ---
        vis_out = self.system.vision_encoder(roi_frames)
        loss_flap_cls = F.cross_entropy(
            vis_out["flap_logits"].reshape(-1, self.system.cfg.anime_vision.num_flap_classes),
            flap_labels.reshape(-1),
        )
        gt_vid_aperture = (flap_labels.float() / 3.0).clamp(0.0, 1.0)
        loss_flap_ap = F.l1_loss(vis_out["aperture"], gt_vid_aperture)

        mid_f = roi_frames.shape[1] // 2
        closed_ref = roi_frames[:, 0]
        open_idx = torch.argmax(flap_labels, dim=-1)
        open_ref = roi_frames[torch.arange(roi_frames.shape[0], device=self.device), open_idx]
        target_mid_roi = roi_frames[:, mid_f]
        mid_viseme = (flap_labels[:, mid_f] * 2 + 1).clamp(0, 11)
        mid_ap = gt_vid_aperture[:, mid_f : mid_f + 1]
        ret_out = self.system.lip_retargeter(target_mid_roi, closed_ref, open_ref, mid_viseme, mid_ap)
        loss_retarget = (
            F.l1_loss(ret_out["retargeted_roi"], target_mid_roi)
            + 0.25 * sobel_edge_loss(ret_out["retargeted_roi"], target_mid_roi)
            + 0.05 * ret_out["blend_mask"].mean()
        )
        loss_vision = loss_flap_cls + loss_flap_ap + loss_retarget

        # --- 4. Expert 4: Multimodal Audio+Text+Persona Hinglish Dubbing Script LM Loss ---
        if has_hi_text.any():
            hi_idx = torch.nonzero(has_hi_text, as_tuple=False).view(-1)
            src_sub = src_ids[hi_idx].clone()
            # 30% text modality dropout forces Script LM to ALSO generate dubbing scripts directly from Conformer audio!
            if src_sub.shape[1] > 5 and torch.rand(1).item() < 0.30:
                src_sub[:, 4:-1] = 0

            tgt_in = tgt_ids[hi_idx, :-1]
            tgt_gold = tgt_ids[hi_idx, 1:]
            lm_out = self.system.script_lm(
                src_ids=src_sub,
                tgt_in_ids=tgt_in,
                e_emo=spk_ja["e_emo"][hi_idx].detach(),
                syllable_budget=syllable_counts[hi_idx],
                e_spk=spk_hi["e_spk"][hi_idx].detach(),
                audio_mem=asr_ja["audio_mem"][hi_idx],
                audio_mem_mask=asr_ja["audio_mem_mask"][hi_idx],
            )
            loss_lm = F.cross_entropy(
                lm_out["logits"].reshape(-1, self.system.cfg.script_adapter.tgt_vocab_size),
                tgt_gold.reshape(-1),
                ignore_index=0,
            ) + 0.1 * F.smooth_l1_loss(lm_out["pred_syllables"], syllable_counts[hi_idx].float())
        else:
            loss_lm = sum(p.sum() * 0.0 for p in self.system.script_lm.parameters())

        # --- 5. Expert 5: Flap-Locked Duration & Speaker-F0 Prosody Planner Loss ---
        valid_ph = phoneme_ids.ne(0)
        ph_weights = (0.6 + aperture_targets) * valid_ph.float()
        target_durs = allocate_integer_durations(ph_weights, valid_ph, mel_lengths)

        hi_v_cnt = hi_voiced.sum(dim=-1)
        spk_base_log_f0 = torch.where(
            hi_v_cnt > 1.0,
            (hi_log_f0 * hi_voiced).sum(dim=-1) / hi_v_cnt.clamp(min=1.0),
            torch.full_like(hi_v_cnt, 5.22),
        )

        plan_out = self.system.prosody_planner(
            phoneme_ids=phoneme_ids,
            viseme_ids=viseme_ids,
            aperture_targets=aperture_targets,
            e_spk=spk_hi["e_spk"],
            e_emo=spk_ja["e_emo"],
            target_mel_lengths=mel_lengths,
            ja_prosody_3ch=ja_prosody_3ch,
            spk_base_log_f0=spk_base_log_f0,
            video_aperture_frames=vis_out["aperture"].detach(),
            gt_durations=target_durs,
        )
        log_target_dur = torch.log(target_durs.float().clamp(min=1.0))
        loss_dur = F.mse_loss(plan_out["pred_log_dur"] * valid_ph.float(), log_target_dur * valid_ph.float())

        fm_sq = mel_mask.squeeze(1)
        voiced_mask = (hi_voiced > 0.5).float() * fm_sq
        loss_f0 = (
            ((plan_out["pred_log_f0"] - hi_log_f0).abs() * voiced_mask).sum()
            / voiced_mask.sum().clamp(min=1.0)
        )
        loss_voiced = F.binary_cross_entropy_with_logits(
            plan_out["pred_voiced_logits"] * fm_sq, hi_voiced * fm_sq
        )
        loss_energy = F.l1_loss(plan_out["pred_log_energy"] * fm_sq, hi_log_energy * fm_sq)
        loss_prosody = loss_dur + loss_f0 + 0.5 * loss_voiced + 0.5 * loss_energy

        # --- 6. Expert 6: Optimal-Transport Conditional Flow Matching (OT-CFM) Loss ---
        cfm_out = self.system.acoustic_cfm.compute_loss(
            target_mel=hi_mel * mel_mask,
            acoustic_cond=plan_out["acoustic_cond"],
            e_spk=spk_hi["e_spk"],
            e_emo=spk_ja["e_emo"],
            frame_mask=mel_mask,
        )
        loss_cfm = cfm_out["cfm_loss"] + 0.75 * cfm_out["prior_mel_loss"]

        # --- 7. Expert 7: CarbonVocos Speaker-Conditioned NSF-Fourier Vocoder Loss ---
        voc_wav = self.system.vocoder(
            mel=hi_mel[:, :, :crop_mel_frames],
            log_f0=hi_log_f0[:, :crop_mel_frames],
            e_spk=spk_hi["e_spk"],
            target_samples=crop_samples,
        )
        loss_vocoder = self.mr_stft_loss(voc_wav, gt_crop_wav) + 0.5 * F.l1_loss(
            self.system.dsp.wav_to_mel(voc_wav), hi_mel[:, :, :crop_mel_frames]
        )

        # --- 8. Expert 8: CarbonSign Imperceptible & Cut-Resistant Watermark Loss ---
        wm_embed = self.system.watermarker.embed(gt_crop_wav)
        wm_wav = wm_embed["watermarked_wav"]
        attacked_wav, gt_win_pres, bip_targets = self.attack_suite(
            watermarked_wav=wm_wav,
            clean_unwatermarked_wav=ja_wav[:, :crop_samples],
            bipolar_targets=wm_embed["bipolar_targets"],
        )
        det_attacked = self.system.watermarker.forward_window_detector(attacked_wav, step_samples=1200)
        det_clean_neg = self.system.watermarker.forward_window_detector(
            ja_wav[:, :crop_samples], step_samples=1200
        )
        wm_losses = self.wm_loss_fn(
            clean_wav=gt_crop_wav,
            watermarked_wav=wm_wav,
            watermark_delta=wm_embed["watermark_delta"],
            vad_envelope=wm_embed["vad_envelope"],
            det_attacked=det_attacked,
            det_clean_neg=det_clean_neg,
            gt_win_presence=gt_win_pres,
            bipolar_targets=bip_targets,
        )

        total_loss = (
            0.5 * loss_denoiser
            + loss_spk
            + loss_asr
            + loss_vision
            + loss_lm
            + loss_prosody
            + loss_cfm
            + loss_vocoder
            + wm_losses["wm_total_loss"]
        )

        total_loss.backward()
        nn.utils.clip_grad_norm_(self.system.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()

        return {
            "total": float(total_loss.item()),
            "denoiser": float(loss_denoiser.item()),
            "speaker": float(loss_spk.item()),
            "conformer_asr": float(loss_asr.item()),
            "vision_lipsync": float(loss_vision.item()),
            "hinglish_lm": float(loss_lm.item()),
            "prosody": float(loss_prosody.item()),
            "acoustic_cfm": float(loss_cfm.item()),
            "vocoder": float(loss_vocoder.item()),
            "watermark": float(wm_losses["wm_total_loss"].item()),
        }

    def fit(
        self,
        dataloader: DataLoader,
        num_epochs: Optional[int] = None,
        export_rust_dir: Optional[str | Path] = None,
    ) -> List[Dict[str, float]]:
        epochs = num_epochs or self.cfg.num_epochs
        history: List[Dict[str, float]] = []

        for ep in range(1, epochs + 1):
            accum: Dict[str, float] = {}
            steps = 0
            for batch in dataloader:
                metrics = self.train_step(batch)
                for k, v in metrics.items():
                    accum[k] = accum.get(k, 0.0) + v
                steps += 1
            avg = {k: round(v / max(1, steps), 4) for k, v in accum.items()}
            avg["epoch"] = float(ep)
            history.append(avg)

        self.populate_vault_from_dataset(dataloader.dataset)  # type: ignore[arg-type]

        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.system.cfg.to_dict(),
                "model_state": self.system.state_dict(),
                "history": history,
            },
            ckpt_dir / "carbon_latest.pt",
        )
        if export_rust_dir is not None:
            self.system.export_rust_bundle(export_rust_dir)
        return history

    @torch.no_grad()
    def populate_vault_from_dataset(self, dataset) -> None:
        """
        Register cross-lingual (Japanese + Hindi) studio speaker profiles into CharacterVoiceVault
        so zero-hint Automatic Voice Recognition recalls characters immediately at inference time!
        """
        self.system.eval()
        for idx in range(len(dataset)):
            item = dataset[idx]
            cid = str(item["character_id"])
            emo_tag = EMOTION_TAGS[int(item["emo_label"]) % len(EMOTION_TAGS)]

            ja_wav = item["ja_wav"].unsqueeze(0).to(self.device)
            hi_wav = item["hi_wav"].unsqueeze(0).to(self.device)
            ja_out = self.system.speaker_encoder(self.system.dsp.wav_to_mel(ja_wav))
            hi_out = self.system.speaker_encoder(self.system.dsp.wav_to_mel(hi_wav))

            f0, voiced, _ = self.system.dsp.extract_f0_and_energy(hi_wav)
            mean_f0 = float(torch.exp(f0[voiced > 0.5].median()).item()) if (voiced > 0.5).any() else 185.0

            blended_spk = F.normalize(0.5 * ja_out["e_spk"][0] + 0.5 * hi_out["e_spk"][0], p=2, dim=0)
            self.system.voice_vault.register_or_update(
                character_id=cid,
                e_spk=blended_spk,
                emotion_tag=emo_tag,
                e_emo=ja_out["e_emo"][0],
                f0_hz=mean_f0,
            )
