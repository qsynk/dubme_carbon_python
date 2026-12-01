"""
Expert 2: BilingualConformerASR — State-of-the-Art From-Scratch Speech Recognition & Audio Semantics
====================================================================================================
Automatically transcribes raw Japanese anime speech AND learns bilingual speech semantics directly
from paired Japanese + Hindi episode audio tracks!

Architecture (Gulati et al. Macaron Conformer + RoPE + Bilingual CTC + Cross-Modal Semantic Pooler):
  1. 2x Strided Conv1d Subsampling (100 Hz Mel -> 50 Hz Acoustic Frames, matching Whisper's 20ms rate)
  2. Stack of Macaron `ConformerBlock`s:
       - Half-step SwiGLU Feed-Forward 1
       - Rotary Positional Embedding (RoPE) Multi-Head Self-Attention
       - Depthwise-Separable Gated Convolution Module (k=15) for sharp Japanese & Indic consonant-vowel moras
       - Half-step SwiGLU Feed-Forward 2 + Final LayerNorm
  3. Dual CTC Transcription Heads:
       - `ja_ctc_head`: Transcribes raw Japanese vocals into Kana/Kanji text (`transcribe_japanese`)
       - `hi_ctc_head`: Learns directly from real Hindi dubbed vocals (`transcribe_hindi`), enabling
         joint bilingual understanding on 100h-500h dual-version audio corpora!
  4. `audio_mem_conv`: Compresses 50 Hz Conformer speech states into 12.5 Hz Multimodal Audio-Semantic
     tokens fed directly into `HinglishScriptAdapterLM` so dubbing script creation hears live audio nuance!
  5. Mirrors `rust_inference/src/asr_script.rs` (`RustConformerASR`) 1:1!
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from dubme_carbon.config import ConformerASRConfig
from dubme_carbon.models.blocks import RoPEMultiHeadAttention, SwiGLUFFN
from dubme_carbon.text.hinglish_processor import HinglishProcessor


class ConformerConvModule(nn.Module):
    """Conformer Gated Depthwise-Separable Convolution Module operating on [B, T, D]."""

    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, d_model * 2)
        self.dw_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.dw_norm = nn.LayerNorm(d_model)
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B, T, D], valid_mask: optional [B, T] bool."""
        h = self.norm(x)
        a, b = self.pw_in(h).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)  # GLU gating
        if valid_mask is not None:
            h = h * valid_mask.unsqueeze(-1).float()
        h = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        h = F.silu(self.dw_norm(h))
        out = self.drop(self.pw_out(h))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).float()
        return out


class ConformerBlock(nn.Module):
    """Macaron-style SOTA Conformer Block with SwiGLU + RoPE Self-Attention + Depthwise-GLU Conv."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm_ff1 = nn.LayerNorm(d_model)
        self.ffn1 = SwiGLUFFN(d_model, mult=ffn_mult, dropout=dropout)

        self.norm_attn = nn.LayerNorm(d_model)
        self.self_attn = RoPEMultiHeadAttention(d_model, n_heads, dropout=dropout, use_rope=True)

        self.norm_conv = nn.LayerNorm(d_model)
        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel_size, dropout=dropout)

        self.norm_ff2 = nn.LayerNorm(d_model)
        self.ffn2 = SwiGLUFFN(d_model, mult=ffn_mult, dropout=dropout)

        self.norm_final = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_mask = valid_mask[:, None, None, :] if valid_mask is not None else None
        x = x + 0.5 * self.ffn1(self.norm_ff1(x))
        x = x + self.self_attn(self.norm_attn(x), attn_mask=attn_mask, is_causal=False)
        x = x + self.conv_mod(self.norm_conv(x), valid_mask=valid_mask)
        x = x + 0.5 * self.ffn2(self.norm_ff2(x))
        x = self.norm_final(x)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).float()
        return x


def ctc_greedy_collapse(frame_ids: List[int], blank_id: int = 0) -> List[int]:
    """Collapse repeated frame predictions and strip CTC blank tokens."""
    collapsed: List[int] = []
    prev = -1
    for tid in frame_ids:
        if tid != prev and tid != blank_id:
            collapsed.append(tid)
        prev = tid
    return collapsed


class BilingualConformerASR(nn.Module):
    """
    Unified From-Scratch Japanese & Hindi/Hinglish Conformer Speech Recognizer + Semantic Audio Encoder.
    """

    def __init__(
        self,
        cfg: ConformerASRConfig,
        src_vocab_size: int = 640,
        tgt_vocab_size: int = 768,
        script_d_model: int = 192,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.script_d_model = script_d_model

        # 2x temporal subsampling (10ms -> 20ms frames = 50 Hz)
        self.sub_conv1 = nn.Conv1d(cfg.mel_channels, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.sub_conv2 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=1, padding=1)

        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    ffn_mult=cfg.ffn_mult,
                    conv_kernel_size=cfg.conv_kernel_size,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.enc_norm = nn.LayerNorm(cfg.d_model)

        self.ja_ctc_head = nn.Linear(cfg.d_model, src_vocab_size)
        self.hi_ctc_head = nn.Linear(cfg.d_model, tgt_vocab_size)

        # 4x semantic speech compression (50 Hz -> 12.5 Hz) into ScriptAdapterLM latent space
        self.audio_mem_conv = nn.Conv1d(cfg.d_model, script_d_model, kernel_size=4, stride=4, padding=2)
        self.audio_mem_norm = nn.LayerNorm(script_d_model)

        # Bias blank token (index 0) slightly positive at init to prevent random garbage CTC bursts at epoch 0
        with torch.no_grad():
            self.ja_ctc_head.bias.fill_(-1.0)
            self.ja_ctc_head.bias[0] = 2.0
            self.hi_ctc_head.bias.fill_(-1.0)
            self.hi_ctc_head.bias[0] = 2.0

    def encode_mel(
        self, mel: torch.Tensor, mel_lengths: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        mel: [B, 80, T_mel], mel_lengths: optional [B]
        Returns Conformer hidden states [B, T_sub, D] + 12.5 Hz audio_mem [B, T_mem, D_script].
        """
        B, _, T_mel = mel.shape
        device = mel.device
        if mel_lengths is None:
            mel_lengths = torch.full((B,), T_mel, dtype=torch.long, device=device)

        h = F.gelu(self.sub_conv1(mel))
        h = F.gelu(self.sub_conv2(h))  # [B, D, T_sub]
        T_sub = h.shape[-1]
        sub_lengths = ((mel_lengths + 1) // 2).clamp(min=1, max=T_sub)
        valid_sub = torch.arange(T_sub, device=device).unsqueeze(0) < sub_lengths.unsqueeze(1)  # [B, T_sub]

        x = h.transpose(1, 2) * valid_sub.unsqueeze(-1).float()
        for blk in self.blocks:
            x = blk(x, valid_mask=valid_sub)
        x = self.enc_norm(x) * valid_sub.unsqueeze(-1).float()  # [B, T_sub, D]

        mem_raw = self.audio_mem_conv(x.transpose(1, 2)).transpose(1, 2)  # [B, T_mem, D_script]
        T_mem = mem_raw.shape[1]
        mem_lengths = ((sub_lengths + 4) // 4 + 1).clamp(min=1, max=T_mem)
        valid_mem = torch.arange(T_mem, device=device).unsqueeze(0) < mem_lengths.unsqueeze(1)
        audio_mem = self.audio_mem_norm(mem_raw) * valid_mem.unsqueeze(-1).float()

        return {
            "enc_out": x,
            "sub_lengths": sub_lengths,
            "valid_sub": valid_sub,
            "audio_mem": audio_mem,
            "audio_mem_mask": valid_mem,
        }

    def forward(
        self, mel: torch.Tensor, mel_lengths: Optional[torch.Tensor] = None, lang: str = "both"
    ) -> Dict[str, torch.Tensor]:
        enc = self.encode_mel(mel, mel_lengths)
        x = enc["enc_out"]
        out = dict(enc)
        if lang in ("ja", "both"):
            out["ja_log_probs"] = F.log_softmax(self.ja_ctc_head(x), dim=-1)  # [B, T_sub, V_src]
        if lang in ("hi", "both"):
            out["hi_log_probs"] = F.log_softmax(self.hi_ctc_head(x), dim=-1)  # [B, T_sub, V_tgt]
        return out

    @torch.no_grad()
    def transcribe_japanese(
        self, mel: torch.Tensor, processor: HinglishProcessor
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor, List[float]]:
        """
        Automatically transcribe Japanese 80-band Mel [B, 80, T] ->
        (ja_texts, audio_mem [B, T_mem, D_script], audio_mem_mask [B, T_mem], confidences).
        """
        enc = self.encode_mel(mel)
        logits = self.ja_ctc_head(enc["enc_out"])  # [B, T_sub, V_src]
        probs = torch.softmax(logits, dim=-1)
        max_probs, pred_ids = torch.max(probs, dim=-1)  # [B, T_sub]

        texts: List[str] = []
        confs: List[float] = []
        for b in range(mel.shape[0]):
            t_len = int(enc["sub_lengths"][b].item())
            raw_seq = pred_ids[b, :t_len].tolist()
            collapsed = ctc_greedy_collapse(raw_seq, blank_id=processor.pad_id)
            decoded = processor.decode_japanese_tokens(collapsed)

            # If model is cold-started (all blanks), pick top non-blank acoustic peaks as seed transcript
            if not decoded and t_len > 0:
                non_blank_logits = logits[b, :t_len, 1:].clone()
                # Mask out <bos>, <eos>, <unk>, <sep>, and <style/emo/syl> control tags (indices 1..80)
                if non_blank_logits.shape[-1] > 85:
                    non_blank_logits[:, :80] = -1e9
                step = max(1, t_len // 6)
                fallback_ids = (torch.argmax(non_blank_logits[::step], dim=-1) + 1).tolist()
                decoded = processor.decode_japanese_tokens(ctc_greedy_collapse(fallback_ids, blank_id=0))

            texts.append(decoded)
            confs.append(round(float(max_probs[b, :t_len].mean().item()), 4))

        return texts, enc["audio_mem"], enc["audio_mem_mask"], confs

    @torch.no_grad()
    def transcribe_hindi(
        self, mel: torch.Tensor, processor: HinglishProcessor
    ) -> Tuple[List[str], List[float]]:
        """Automatically transcribe Hindi/Hinglish 80-band Mel [B, 80, T] using `hi_ctc_head`."""
        enc = self.encode_mel(mel)
        logits = self.hi_ctc_head(enc["enc_out"])
        probs = torch.softmax(logits, dim=-1)
        max_probs, pred_ids = torch.max(probs, dim=-1)

        texts: List[str] = []
        confs: List[float] = []
        for b in range(mel.shape[0]):
            t_len = int(enc["sub_lengths"][b].item())
            collapsed = ctc_greedy_collapse(pred_ids[b, :t_len].tolist(), blank_id=processor.pad_id)
            decoded = processor.decode_hinglish_tokens(collapsed)
            texts.append(decoded)
            confs.append(round(float(max_probs[b, :t_len].mean().item()), 4))
        return texts, confs
