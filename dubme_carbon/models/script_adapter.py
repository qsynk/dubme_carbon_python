"""
Expert 4: Multimodal Speech + Text + Persona Hinglish Dubbing Script Creator LM
===============================================================================
Autonomously creates natural, studio-grade spoken Hindi blended organically with everyday
English words (Hinglish), conditioned jointly on:
  1. Continuous Conformer Audio-Semantic Tokens (`audio_mem` from `BilingualConformerASR`)
     so live Japanese speech nuances, pauses, urgency, and sighs directly inform script phrasing!
  2. Automatically Transcribed (or Provided) Japanese Dialogue (`src_ids`) + Rolling Scene Context.
  3. Recognized Speaker Voice Persona (`e_spk`) + Seiyuu Acting Emotion (`e_emo`).
  4. Anime Lip-Flap Syllable Budget (`<syl:K>`) + Multi-Candidate Isochrony & Anti-Repetition Rescoring.
  5. Mirrors `rust_inference/src/asr_script.rs` (`RustScriptAdapterLM`) 1:1!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import ScriptAdapterConfig
from dubme_carbon.models.blocks import RoPEMultiHeadAttention, SwiGLUFFN
from dubme_carbon.text.hinglish_processor import HinglishProcessor, PhonemeVisemeSequence


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = RoPEMultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, mult=ffn_mult, dropout=dropout)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_mask = None
        if pad_mask is not None:
            attn_mask = pad_mask[:, None, None, :]
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, is_causal=False)
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = RoPEMultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=False)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, mult=ffn_mult, dropout=dropout)

    def forward(
        self,
        y: torch.Tensor,
        mem: torch.Tensor,
        mem_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        y = y + self.self_attn(self.norm1(y), is_causal=True)
        cross_mask = mem_valid_mask[:, None, None, :] if mem_valid_mask is not None else None
        y = y + self.cross_attn(self.norm2(y), kv_in=mem, attn_mask=cross_mask, is_causal=False)
        y = y + self.ffn(self.norm3(y))
        return y


class HinglishScriptAdapterLM(nn.Module):
    """
    Multimodal RoPE + SwiGLU Dubbing Script Creator fusing Conformer Speech Semantics,
    Japanese ASR Transcript, Speaker Persona, Acting Emotion, and Lip-Flap Syllable Budget.
    """

    def __init__(self, cfg: ScriptAdapterConfig, speaker_dim: int = 128, emotion_dim: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.speaker_dim = speaker_dim
        self.emotion_dim = emotion_dim

        self.src_emb = nn.Embedding(cfg.src_vocab_size, cfg.d_model, padding_idx=0)
        self.tgt_emb = nn.Embedding(cfg.tgt_vocab_size, cfg.d_model, padding_idx=0)
        self.emo_adapter = nn.Sequential(
            nn.Linear(emotion_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.spk_adapter = nn.Sequential(
            nn.Linear(speaker_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.syllable_emb = nn.Embedding(cfg.max_syllable_budget + 1, cfg.d_model)

        self.encoder = nn.ModuleList(
            [EncoderLayer(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.enc_layers)]
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        self.decoder = nn.ModuleList(
            [DecoderLayer(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.dec_layers)]
        )
        self.dec_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.tgt_vocab_size, bias=False)
        self.lm_head.weight = self.tgt_emb.weight

        self.syl_pred_head = nn.Linear(cfg.d_model, 1)

    def encode(
        self,
        src_ids: torch.Tensor,
        e_emo: torch.Tensor,
        syllable_budget: torch.Tensor,
        e_spk: Optional[torch.Tensor] = None,
        audio_mem: Optional[torch.Tensor] = None,
        audio_mem_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = src_ids.shape[0]
        device = src_ids.device
        if e_spk is None:
            e_spk = torch.zeros((B, self.speaker_dim), device=device, dtype=e_emo.dtype)

        emo_tok = self.emo_adapter(e_emo).unsqueeze(1)
        spk_tok = self.spk_adapter(e_spk).unsqueeze(1)
        syl_clamped = syllable_budget.clamp(min=1, max=self.cfg.max_syllable_budget).long()
        syl_tok = self.syllable_emb(syl_clamped).unsqueeze(1)

        parts = [emo_tok, spk_tok, syl_tok]
        masks = [torch.ones((B, 3), dtype=torch.bool, device=device)]

        if audio_mem is not None:
            parts.append(audio_mem)
            if audio_mem_mask is not None:
                masks.append(audio_mem_mask.bool())
            else:
                masks.append(torch.ones((B, audio_mem.shape[1]), dtype=torch.bool, device=device))

        src_valid = src_ids.ne(0)
        parts.append(self.src_emb(src_ids))
        masks.append(src_valid)

        x = torch.cat(parts, dim=1)
        mem_valid = torch.cat(masks, dim=1)

        for layer in self.encoder:
            x = layer(x, pad_mask=mem_valid)
        return self.enc_norm(x), mem_valid

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        e_emo: torch.Tensor,
        syllable_budget: torch.Tensor,
        e_spk: Optional[torch.Tensor] = None,
        audio_mem: Optional[torch.Tensor] = None,
        audio_mem_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Teacher-forced multimodal forward pass for joint end-to-end training."""
        mem, mem_valid = self.encode(
            src_ids=src_ids,
            e_emo=e_emo,
            syllable_budget=syllable_budget,
            e_spk=e_spk,
            audio_mem=audio_mem,
            audio_mem_mask=audio_mem_mask,
        )
        y = self.tgt_emb(tgt_in_ids)
        for layer in self.decoder:
            y = layer(y, mem, mem_valid_mask=mem_valid)
        y = self.dec_norm(y)
        logits = self.lm_head(y)

        tgt_valid = tgt_in_ids.ne(0).float().unsqueeze(-1)
        pooled = (y * tgt_valid).sum(dim=1) / tgt_valid.sum(dim=1).clamp(min=1.0)
        pred_syllables = F.softplus(self.syl_pred_head(pooled).squeeze(-1))

        return {
            "logits": logits,
            "pred_syllables": pred_syllables,
        }

    @torch.no_grad()
    def generate_dub_script(
        self,
        processor: HinglishProcessor,
        ja_text: str,
        e_emo: torch.Tensor,
        syllable_budget: int,
        e_spk: Optional[torch.Tensor] = None,
        audio_mem: Optional[torch.Tensor] = None,
        audio_mem_mask: Optional[torch.Tensor] = None,
        style: str = "natural_hinglish",
        emotion_tag: str = "neutral",
        scene_context: str = "",
        num_candidates: int = 3,
        max_new_tokens: int = 84,
    ) -> Tuple[str, PhonemeVisemeSequence]:
        """
        Autonomously generate n-best Hindi/Hinglish dubbing lines from live Conformer speech features
        + transcribed Japanese text, with repetition penalty & lip-flap syllable-isochrony rescoring!
        """
        device = e_emo.device
        src_ids = torch.tensor(
            [
                processor.encode_japanese_source(
                    ja_text=ja_text,
                    syllable_budget=syllable_budget,
                    style=style,
                    emotion=emotion_tag,
                    scene_context=scene_context,
                    max_len=self.cfg.max_seq_len,
                )
            ],
            dtype=torch.long,
            device=device,
        )
        syl_tensor = torch.tensor([syllable_budget], dtype=torch.long, device=device)
        spk_in = e_spk.view(1, -1) if e_spk is not None else None
        mem, mem_valid = self.encode(
            src_ids=src_ids,
            e_emo=e_emo.view(1, -1),
            syllable_budget=syl_tensor,
            e_spk=spk_in,
            audio_mem=audio_mem,
            audio_mem_mask=audio_mem_mask,
        )

        candidates: List[Tuple[float, str, PhonemeVisemeSequence]] = []
        temperatures = [0.0, 0.45, 0.7][: max(1, num_candidates)]
        min_steps = max(2, min(14, syllable_budget // 2))

        for temp in temperatures:
            ys = torch.tensor([[processor.bos_id]], dtype=torch.long, device=device)
            log_prob_sum = 0.0
            seen_tokens: List[int] = []
            for step in range(max_new_tokens):
                h = self.tgt_emb(ys)
                for layer in self.decoder:
                    h = layer(h, mem, mem_valid_mask=mem_valid)
                h = self.dec_norm(h)
                step_logits = self.lm_head(h[:, -1, :]).clone()  # [1, V]

                # Mask pad/bos and block premature EOS before min_steps
                step_logits[0, processor.pad_id] = -1e9
                step_logits[0, processor.bos_id] = -1e9
                if step < min_steps:
                    step_logits[0, processor.eos_id] = -1e9

                # Apply repetition penalty (1.22) so generated Hinglish lines stay crisp & non-looping
                for prev_id in set(seen_tokens[-16:]):
                    val = step_logits[0, prev_id]
                    step_logits[0, prev_id] = val / 1.22 if val > 0 else val * 1.22

                log_probs = F.log_softmax(step_logits, dim=-1)
                if temp <= 1e-4:
                    next_id = int(torch.argmax(log_probs, dim=-1).item())
                else:
                    probs = torch.softmax(step_logits / temp, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

                log_prob_sum += float(log_probs[0, next_id].item())
                seen_tokens.append(next_id)
                ys = torch.cat([ys, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
                if next_id == processor.eos_id:
                    break

            decoded = processor.decode_hinglish_tokens(ys[0].tolist())
            if not decoded or not any(ch.isalnum() or ("\u0900" <= ch <= "\u097F") for ch in decoded):
                continue
            pv = processor.text_to_phonemes_and_visemes(decoded)
            syl_err = abs(pv.syllable_count - syllable_budget)
            cs_bonus = 0.35 if (style != "pure_hindi" and 0.05 <= pv.english_word_ratio <= 0.55) else 0.0
            norm_lp = log_prob_sum / max(1, ys.shape[1] - 1)
            total_score = norm_lp - 0.45 * float(syl_err) + cs_bonus
            candidates.append((total_score, decoded, pv))

        if not candidates:
            fallback = "Ruko, abhi wait karo!"
            return fallback, processor.text_to_phonemes_and_visemes(fallback)

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_text, best_pv = candidates[0]
        return best_text, best_pv
