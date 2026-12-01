"""
Module 3: Isochrony-Aware Japanese -> Hindi/Hinglish Script & Code-Switching LM
===============================================================================
Translates & adapts Japanese anime dialogue into punchy, natural spoken Hindi
blended organically with everyday English words (Hinglish), conditioned on:
  1. Anime Lip-Flap Syllable Budget (<syl:K>) so target speech fits the exact mouth-open count!
  2. Seiyuu Audio Emotion Vector (e_emo) so word choice matches intensity ("Bhaago!" vs "Chalo").
  3. Code-Switch Style Dial (<style:natural_hinglish>, <style:urban_hinglish>, <style:pure_hindi>).
  4. Multi-Candidate Syllable-Isochrony Rescoring during inference.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import ScriptAdapterConfig
from dubme_carbon.models.blocks import RoPEMultiHeadAttention, SwiGLUFFN
from dubme_carbon.text.hinglish_processor import HinglishProcessor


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
            # pad_mask: [B, T] bool (True = valid, False = pad)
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
    Seq2Seq RoPE + SwiGLU Dubbing Script Adapter LM with Audio-Emotion Fusion
    and Lip-Flap Syllable Isochrony Control.
    """

    def __init__(self, cfg: ScriptAdapterConfig, emotion_dim: int = 128) -> None:
        super().__init__()
        self.cfg = cfg
        self.src_emb = nn.Embedding(cfg.src_vocab_size, cfg.d_model, padding_idx=0)
        self.tgt_emb = nn.Embedding(cfg.tgt_vocab_size, cfg.d_model, padding_idx=0)
        self.emo_adapter = nn.Sequential(
            nn.Linear(emotion_dim, cfg.d_model),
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
        # Weight tying between target token embeddings and LM output head
        self.lm_head.weight = self.tgt_emb.weight

        # Auxiliary head predicting resulting syllable count from encoder+decoder pooled state
        self.syl_pred_head = nn.Linear(cfg.d_model, 1)

    def encode(
        self,
        src_ids: torch.Tensor,
        e_emo: torch.Tensor,
        syllable_budget: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src_valid = src_ids.ne(0)  # [B, Ts]
        x = self.src_emb(src_ids)
        # Prepend 2 continuous multimodal conditioning tokens: [EmotionToken, SyllableBudgetToken]
        emo_tok = self.emo_adapter(e_emo).unsqueeze(1)
        syl_clamped = syllable_budget.clamp(min=1, max=self.cfg.max_syllable_budget).long()
        syl_tok = self.syllable_emb(syl_clamped).unsqueeze(1)
        x = torch.cat([emo_tok, syl_tok, x], dim=1)

        prefix_valid = torch.ones((src_ids.shape[0], 2), dtype=torch.bool, device=src_ids.device)
        mem_valid = torch.cat([prefix_valid, src_valid], dim=1)

        for layer in self.encoder:
            x = layer(x, pad_mask=mem_valid)
        return self.enc_norm(x), mem_valid

    def forward(
        self,
        src_ids: torch.Tensor,
        tgt_in_ids: torch.Tensor,
        e_emo: torch.Tensor,
        syllable_budget: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Teacher-forced forward pass for from-scratch training.
        src_ids: [B, Ts], tgt_in_ids: [B, Tt], e_emo: [B, D_emo], syllable_budget: [B]
        """
        mem, mem_valid = self.encode(src_ids, e_emo, syllable_budget)
        y = self.tgt_emb(tgt_in_ids)
        for layer in self.decoder:
            y = layer(y, mem, mem_valid_mask=mem_valid)
        y = self.dec_norm(y)
        logits = self.lm_head(y)  # [B, Tt, V_tgt]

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
        style: str = "natural_hinglish",
        emotion_tag: str = "neutral",
        scene_context: str = "",
        num_candidates: int = 3,
        max_new_tokens: int = 96,
    ) -> Tuple[str, PhonemeVisemeSequence]:
        """
        Generate n-best Hinglish dubbing lines and rescore by:
          score = log_prob - 0.65 * |syllables - syllable_budget| + hinglish_naturalness_bonus
        """
        from dubme_carbon.text.hinglish_processor import PhonemeVisemeSequence  # type hint clarity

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
        mem, mem_valid = self.encode(src_ids, e_emo.view(1, -1), syl_tensor)

        candidates: List[Tuple[float, str, PhonemeVisemeSequence]] = []
        temperatures = [0.0, 0.45, 0.7][: max(1, num_candidates)]

        for temp in temperatures:
            ys = torch.tensor([[processor.bos_id]], dtype=torch.long, device=device)
            log_prob_sum = 0.0
            for _ in range(max_new_tokens):
                h = self.tgt_emb(ys)
                for layer in self.decoder:
                    h = layer(h, mem, mem_valid_mask=mem_valid)
                h = self.dec_norm(h)
                step_logits = self.lm_head(h[:, -1, :])  # [1, V]
                log_probs = F.log_softmax(step_logits, dim=-1)

                if temp <= 1e-4:
                    next_id = int(torch.argmax(log_probs, dim=-1).item())
                else:
                    probs = torch.softmax(step_logits / temp, dim=-1)
                    next_id = int(torch.multinomial(probs, num_samples=1).item())

                log_prob_sum += float(log_probs[0, next_id].item())
                ys = torch.cat([ys, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
                if next_id == processor.eos_id:
                    break

            decoded = processor.decode_hinglish_tokens(ys[0].tolist())
            if not decoded:
                continue
            pv = processor.text_to_phonemes_and_visemes(decoded)
            syl_err = abs(pv.syllable_count - syllable_budget)
            # Natural Hinglish bonus when style == natural_hinglish and 5%-45% everyday English words used
            cs_bonus = 0.35 if (style != "pure_hindi" and 0.05 <= pv.english_word_ratio <= 0.50) else 0.0
            norm_lp = log_prob_sum / max(1, ys.shape[1] - 1)
            total_score = norm_lp - 0.45 * float(syl_err) + cs_bonus
            candidates.append((total_score, decoded, pv))

        if not candidates:
            fallback = "Ruko, abhi wait karo!"
            return fallback, processor.text_to_phonemes_and_visemes(fallback)

        candidates.sort(key=lambda item: item[0], reverse=True)
        _, best_text, best_pv = candidates[0]
        return best_text, best_pv
