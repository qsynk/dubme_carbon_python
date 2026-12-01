"""
CARBON-1 End-to-End From-Scratch Trainer
========================================
Trains all 7 modules cleanly from random initialization (scratch):
  1. SeiyuuTimbreEmotionEncoder (Cross-lingual speaker contrastive + emotion CE + orthogonality)
  2. AnimeFlapVisionEncoder & AnimeLipRetargeter2D (Flap state CE + L1 + Sobel sharp ink-line loss)
  3. HinglishScriptAdapterLM (Token CE + Lip-Flap syllable budget regression)
  4. FlapLockedDurationProsodyPlanner (Duration + F0 + Voiced + Energy + Flap-Sync alignment loss)
  5. ExpressiveOTCFMAcousticDecoder (Optimal-Transport Flow Matching + Prior Mel anchor loss)
  6. CarbonVocos Fourier Vocoder (Multi-Resolution STFT + Mel reconstruction loss)
  7. CarbonSign Watermarker & Localized Detector (Trained through Differentiable Cut + Anime SFX Attacks!)

Also populates the Persistent CharacterVoiceVault across training utterances and exports
a ready-to-run `.safetensors` Rust inference bundle!
"""

from __future__ import annotations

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

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        self.system.train()
        self.optimizer.zero_grad(set_to_none=True)

        ja_wav = batch["ja_wav"].to(self.device)
        hi_wav = batch["hi_wav"].to(self.device)
        src_ids = batch["src_ids"].to(self.device)
        tgt_ids = batch["tgt_ids"].to(self.device)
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

        # --- 1. Speaker & Emotion Disentanglement Loss ---
        spk_ja = self.system.speaker_encoder(ja_mel, mel_mask)
        spk_hi = self.system.speaker_encoder(hi_mel, mel_mask)

        loss_spk = (
            self.spk_con_loss(spk_ja["e_spk"], spk_hi["e_spk"], spk_labels)
            + 0.5 * F.cross_entropy(spk_ja["emo_logits"], emo_labels)
            + 0.25 * F.cross_entropy(spk_ja["adv_emo_logits"], emo_labels)
            + 0.5 * (spk_ja["orth_loss"] + spk_hi["orth_loss"])
        )

        # --- 2. 2D Anime Flap Vision & Cel Lip Retargeter Loss ---
        vis_out = self.system.vision_encoder(roi_frames)
        loss_flap_cls = F.cross_entropy(
            vis_out["flap_logits"].reshape(-1, self.system.cfg.anime_vision.num_flap_classes),
            flap_labels.reshape(-1),
        )
        gt_vid_aperture = (flap_labels.float() / 3.0).clamp(0.0, 1.0)
        loss_flap_ap = F.l1_loss(vis_out["aperture"], gt_vid_aperture)

        # Self-supervised 2D Cel Lip Retargeter reconstruction: reconstruct mid-clip frame from closed+open refs!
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
            + 0.05 * ret_out["blend_mask"].mean()  # Encourage localized mouth-only edit mask!
        )
        loss_vision = loss_flap_cls + loss_flap_ap + loss_retarget

        # --- 3. Isochrony-Aware Hinglish Script Adapter LM Loss ---
        tgt_in = tgt_ids[:, :-1]
        tgt_gold = tgt_ids[:, 1:]
        lm_out = self.system.script_lm(
            src_ids=src_ids,
            tgt_in_ids=tgt_in,
            e_emo=spk_ja["e_emo"].detach(),
            syllable_budget=syllable_counts,
        )
        loss_lm = F.cross_entropy(
            lm_out["logits"].reshape(-1, self.system.cfg.script_adapter.tgt_vocab_size),
            tgt_gold.reshape(-1),
            ignore_index=0,
        ) + 0.1 * F.smooth_l1_loss(lm_out["pred_syllables"], syllable_counts.float())

        # --- 4. Flap-Locked Duration & Prosody Planner Loss ---
        valid_ph = phoneme_ids.ne(0)
        # Construct smooth monotonic target durations weighted by vowel openness
        ph_weights = (0.6 + aperture_targets) * valid_ph.float()
        target_durs = allocate_integer_durations(ph_weights, valid_ph, mel_lengths)

        # Compute per-utterance speaker baseline log(F0) from voiced Hindi frames (fallback 5.22)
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
        loss_dur = (
            F.mse_loss(plan_out["pred_log_dur"] * valid_ph.float(), log_target_dur * valid_ph.float())
        )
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

        # --- 5. Optimal-Transport Conditional Flow Matching (OT-CFM) Loss ---
        cfm_out = self.system.acoustic_cfm.compute_loss(
            target_mel=hi_mel * mel_mask,
            acoustic_cond=plan_out["acoustic_cond"],
            e_spk=spk_hi["e_spk"],
            e_emo=spk_ja["e_emo"],
            frame_mask=mel_mask,
        )
        loss_cfm = cfm_out["cfm_loss"] + 0.75 * cfm_out["prior_mel_loss"]

        # --- 6. CarbonVocos Speaker-Conditioned NSF-Fourier Vocoder Loss ---
        # Train vocoder & watermarker on 1.0s crops (101 mel frames = 24,000 samples >= 2.5x watermark period!)
        crop_mel_frames = min(101, T_mel)
        hop = self.system.cfg.dsp.hop_length
        crop_samples = max(hop, (crop_mel_frames - 1) * hop)
        voc_wav = self.system.vocoder(
            mel=hi_mel[:, :, :crop_mel_frames],
            log_f0=hi_log_f0[:, :crop_mel_frames],
            e_spk=spk_hi["e_spk"],
            target_samples=crop_samples,
        )
        gt_crop_wav = hi_wav[:, :crop_samples]
        loss_vocoder = self.mr_stft_loss(voc_wav, gt_crop_wav) + 0.5 * F.l1_loss(
            self.system.dsp.wav_to_mel(voc_wav), hi_mel[:, :, :crop_mel_frames]
        )

        # --- 7. CarbonSign Imperceptible & Cut-Resistant Watermark Loss ---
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
            loss_spk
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
            "speaker": float(loss_spk.item()),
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

        # Populate Persistent CharacterVoiceVault with canonical trained embeddings from dataset!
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
        """Register all studio speaker voices from the training dataset into CharacterVoiceVault."""
        self.system.eval()
        for idx in range(len(dataset)):
            item = dataset[idx]
            hi_wav = item["hi_wav"].unsqueeze(0).to(self.device)
            mel = self.system.dsp.wav_to_mel(hi_wav)
            out = self.system.speaker_encoder(mel)
            f0, voiced, _ = self.system.dsp.extract_f0_and_energy(hi_wav)
            mean_f0 = float(torch.exp(f0[voiced > 0.5].mean()).item()) if (voiced > 0.5).any() else 185.0
            emo_tag = EMOTION_TAGS[int(item["emo_label"]) % len(EMOTION_TAGS)]
            self.system.voice_vault.register_or_update(
                character_id=str(item["character_id"]),
                e_spk=out["e_spk"][0],
                emotion_tag=emo_tag,
                e_emo=out["e_emo"][0],
                f0_hz=mean_f0,
            )
