"""
PyTorch Multimodal Dataset & Dynamic Padding Collator for CARBON-1 Unified Omni-Dubbing Training.
Supports BOTH:
  1. Fully transcribed parallel anime studio datasets (Japanese audio/text + Hindi/Hinglish audio/script)
  2. Semi-supervised / Raw Dual-Track Audio episodes (100h-500h `ja_vocals.wav` + `hi_vocals.wav`),
     using `has_ja_text` / `has_hi_text` supervision masks + acoustic syllable-viseme scaffolds so
     Speaker Cloning, Denoiser, Cross-Lingual Conformer Speech Bridge, Prosody, OT-CFM, Vocoder, and
     CarbonSign train on 100% of real audio without corrupting Script LM on untranscribed lines!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from dubme_carbon.data.schema import DubbingManifestEntry
from dubme_carbon.text.hinglish_processor import (
    EMOTION_TAGS,
    PHONEME_TO_VISEME,
    VISEME_APERTURE_TARGET,
    HinglishProcessor,
    PhonemeVisemeSequence,
)


def _acoustic_syllable_scaffold_from_wav(
    hi_wav: torch.Tensor, processor: HinglishProcessor, sample_rate: int = 24000
) -> PhonemeVisemeSequence:
    """
    Derive an acoustic syllable/viseme scaffold from raw Hindi speech waveform when text
    transcript is not yet provided, allowing ProsodyPlanner & OT-CFM to train cleanly on raw audio!
    """
    win = max(480, int(0.09 * sample_rate))  # 90ms syllable-scale window
    n_w = max(2, hi_wav.numel() // win)
    frames = hi_wav[: n_w * win].view(n_w, win)
    rms = torch.sqrt(frames.pow(2).mean(dim=-1) + 1e-10)
    zcr = (frames[:, 1:] * frames[:, :-1] < 0).float().mean(dim=-1)
    med_rms = float(rms.median().item()) + 1e-5

    phonemes: List[str] = ["<bos>"]
    vowels = 0
    for i in range(min(64, n_w)):
        r = float(rms[i].item())
        z = float(zcr[i].item())
        if r < 0.35 * med_rms:
            if phonemes[-1] != "<pause>":
                phonemes.append("<pause>")
        elif z > 0.22:
            phonemes.append("s")
        elif r > 1.35 * med_rms:
            phonemes.append("aː")
            vowels += 1
        elif r > 0.85 * med_rms:
            phonemes.append("eː")
            vowels += 1
        else:
            phonemes.append("m")
    if vowels == 0:
        phonemes.append("ə")
        vowels = 1
    phonemes.append("<eos>")

    p_ids = [processor.phoneme_to_id.get(p, 0) for p in phonemes]
    v_ids = [PHONEME_TO_VISEME.get(p, 0) for p in phonemes]
    ap = [VISEME_APERTURE_TARGET[v] for v in v_ids]
    return PhonemeVisemeSequence(
        phonemes=phonemes,
        phoneme_ids=p_ids,
        viseme_ids=v_ids,
        aperture_targets=ap,
        syllable_count=max(1, vowels),
        english_word_ratio=0.0,
    )


class AnimeDubbingDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        processor: HinglishProcessor,
        dataset_root: Optional[str | Path] = None,
        sample_rate: int = 24000,
        roi_size: int = 48,
        video_fps: float = 24.0,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.root = Path(dataset_root) if dataset_root is not None else self.manifest_path.parent
        self.processor = processor
        self.sample_rate = sample_rate
        self.roi_size = roi_size
        self.video_fps = video_fps

        self.entries: List[DubbingManifestEntry] = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.entries.append(DubbingManifestEntry.from_dict(json.loads(line)))

        unique_spk = sorted({e.character_id for e in self.entries})
        self.spk_to_idx: Dict[str, int] = {cid: i for i, cid in enumerate(unique_spk)}
        self.emo_to_idx: Dict[str, int] = {etag: i for i, etag in enumerate(EMOTION_TAGS)}

    def __len__(self) -> int:
        return len(self.entries)

    def _load_wav_24k(self, path: Path) -> torch.Tensor:
        audio, sr = sf.read(str(path), dtype="float32")
        if audio.ndim == 2:
            audio = audio.mean(axis=-1)
        wav = torch.from_numpy(audio)
        if sr != self.sample_rate:
            new_len = int(round(wav.numel() * self.sample_rate / sr))
            wav = F.interpolate(wav[None, None, :], size=new_len, mode="linear", align_corners=False).view(-1)
        return wav

    def __getitem__(self, idx: int) -> Dict[str, object]:
        entry = self.entries[idx]
        ja_wav = self._load_wav_24k(self.root / entry.ja_audio_path)
        hi_wav = self._load_wav_24k(self.root / entry.hi_audio_path)

        common_samples = min(ja_wav.numel(), hi_wav.numel())
        ja_wav = ja_wav[:common_samples]
        hi_wav = hi_wav[:common_samples]

        ja_ctc_list = self.processor.encode_japanese_ctc(entry.ja_transcript)
        hi_ctc_list = self.processor.encode_hinglish_ctc(entry.hi_hinglish_transcript)
        has_ja_text = len(ja_ctc_list) > 0
        has_hi_text = len(hi_ctc_list) > 0

        if has_hi_text:
            pv = self.processor.text_to_phonemes_and_visemes(entry.hi_hinglish_transcript)
            tgt_ids = self.processor.encode_hinglish_target(entry.hi_hinglish_transcript)
        else:
            pv = _acoustic_syllable_scaffold_from_wav(hi_wav, self.processor, self.sample_rate)
            tgt_ids = [self.processor.bos_id, self.processor.eos_id]

        src_ids = self.processor.encode_japanese_source(
            ja_text=entry.ja_transcript,
            syllable_budget=pv.syllable_count,
            style=entry.style,
            emotion=entry.emotion,
            scene_context=entry.scene_context,
        )

        dur_sec = float(common_samples) / float(self.sample_rate)
        num_vid_frames = max(4, int(round(dur_sec * self.video_fps)))
        roi_frames: Optional[torch.Tensor] = None
        if entry.anime_roi_video_path:
            roi_path = self.root / entry.anime_roi_video_path
            if roi_path.exists() and roi_path.suffix == ".pt":
                roi_frames = torch.load(str(roi_path), map_location="cpu", weights_only=True).float()
                if roi_frames.shape[-1] != self.roi_size:
                    roi_frames = F.interpolate(
                        roi_frames, size=(self.roi_size, self.roi_size), mode="bilinear", align_corners=False
                    )
                num_vid_frames = roi_frames.shape[0]

        if entry.mouth_flap_states is not None and len(entry.mouth_flap_states) >= 2:
            flap_labels = torch.tensor(entry.mouth_flap_states[:num_vid_frames], dtype=torch.long)
            if flap_labels.numel() < num_vid_frames:
                flap_labels = F.pad(flap_labels, (0, num_vid_frames - flap_labels.numel()), value=0)
        else:
            flap_labels = torch.zeros(num_vid_frames, dtype=torch.long)

        if roi_frames is None:
            roi_frames = torch.full((num_vid_frames, 3, self.roi_size, self.roi_size), 0.92)
            mid = self.roi_size // 2
            for f_i in range(num_vid_frames):
                st = int(flap_labels[f_i].item())
                h_open = 1 + st * 2
                roi_frames[f_i, 0, mid - h_open : mid + h_open, mid - 8 : mid + 8] = 0.75
                roi_frames[f_i, 1:, mid - h_open : mid + h_open, mid - 8 : mid + 8] = 0.28

        return {
            "segment_id": entry.segment_id,
            "character_id": entry.character_id,
            "spk_label": self.spk_to_idx[entry.character_id],
            "emo_label": self.emo_to_idx.get(entry.emotion, 0),
            "ja_wav": ja_wav,
            "hi_wav": hi_wav,
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
            "ja_ctc_ids": torch.tensor(ja_ctc_list if ja_ctc_list else [1], dtype=torch.long),
            "hi_ctc_ids": torch.tensor(hi_ctc_list if hi_ctc_list else [1], dtype=torch.long),
            "has_ja_text": has_ja_text,
            "has_hi_text": has_hi_text,
            "phoneme_ids": torch.tensor(pv.phoneme_ids, dtype=torch.long),
            "viseme_ids": torch.tensor(pv.viseme_ids, dtype=torch.long),
            "aperture_targets": torch.tensor(pv.aperture_targets, dtype=torch.float32),
            "syllable_count": pv.syllable_count,
            "roi_frames": roi_frames[:num_vid_frames],
            "flap_labels": flap_labels[:num_vid_frames],
        }


def collate_dubbing_batch(batch: List[Dict[str, object]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_wav = max(item["ja_wav"].numel() for item in batch)  # type: ignore[union-attr]
    max_src = max(item["src_ids"].numel() for item in batch)  # type: ignore[union-attr]
    max_tgt = max(item["tgt_ids"].numel() for item in batch)  # type: ignore[union-attr]
    max_ja_ctc = max(item["ja_ctc_ids"].numel() for item in batch)  # type: ignore[union-attr]
    max_hi_ctc = max(item["hi_ctc_ids"].numel() for item in batch)  # type: ignore[union-attr]
    max_ph = max(item["phoneme_ids"].numel() for item in batch)  # type: ignore[union-attr]
    max_vid = max(item["roi_frames"].shape[0] for item in batch)  # type: ignore[union-attr]
    _, C, H, W = batch[0]["roi_frames"].shape  # type: ignore[union-attr]

    ja_wavs = torch.zeros((B, max_wav), dtype=torch.float32)
    hi_wavs = torch.zeros((B, max_wav), dtype=torch.float32)
    wav_lengths = torch.zeros(B, dtype=torch.long)

    src_ids = torch.zeros((B, max_src), dtype=torch.long)
    tgt_ids = torch.zeros((B, max_tgt), dtype=torch.long)
    ja_ctc_ids = torch.zeros((B, max_ja_ctc), dtype=torch.long)
    ja_ctc_lengths = torch.zeros(B, dtype=torch.long)
    hi_ctc_ids = torch.zeros((B, max_hi_ctc), dtype=torch.long)
    hi_ctc_lengths = torch.zeros(B, dtype=torch.long)
    has_ja_text = torch.zeros(B, dtype=torch.bool)
    has_hi_text = torch.zeros(B, dtype=torch.bool)

    phoneme_ids = torch.zeros((B, max_ph), dtype=torch.long)
    viseme_ids = torch.zeros((B, max_ph), dtype=torch.long)
    aperture_targets = torch.zeros((B, max_ph), dtype=torch.float32)

    roi_frames = torch.zeros((B, max_vid, C, H, W), dtype=torch.float32)
    flap_labels = torch.zeros((B, max_vid), dtype=torch.long)
    vid_lengths = torch.zeros(B, dtype=torch.long)

    spk_labels = torch.zeros(B, dtype=torch.long)
    emo_labels = torch.zeros(B, dtype=torch.long)
    syllable_counts = torch.zeros(B, dtype=torch.long)

    for i, item in enumerate(batch):
        jw: torch.Tensor = item["ja_wav"]  # type: ignore[assignment]
        hw: torch.Tensor = item["hi_wav"]  # type: ignore[assignment]
        ja_wavs[i, : jw.numel()] = jw
        hi_wavs[i, : hw.numel()] = hw
        wav_lengths[i] = jw.numel()

        s_id: torch.Tensor = item["src_ids"]  # type: ignore[assignment]
        t_id: torch.Tensor = item["tgt_ids"]  # type: ignore[assignment]
        jc_id: torch.Tensor = item["ja_ctc_ids"]  # type: ignore[assignment]
        hc_id: torch.Tensor = item["hi_ctc_ids"]  # type: ignore[assignment]
        p_id: torch.Tensor = item["phoneme_ids"]  # type: ignore[assignment]
        v_id: torch.Tensor = item["viseme_ids"]  # type: ignore[assignment]
        ap_t: torch.Tensor = item["aperture_targets"]  # type: ignore[assignment]

        src_ids[i, : s_id.numel()] = s_id
        tgt_ids[i, : t_id.numel()] = t_id
        ja_ctc_ids[i, : jc_id.numel()] = jc_id
        ja_ctc_lengths[i] = jc_id.numel()
        hi_ctc_ids[i, : hc_id.numel()] = hc_id
        hi_ctc_lengths[i] = hc_id.numel()
        has_ja_text[i] = bool(item["has_ja_text"])
        has_hi_text[i] = bool(item["has_hi_text"])

        phoneme_ids[i, : p_id.numel()] = p_id
        viseme_ids[i, : v_id.numel()] = v_id
        aperture_targets[i, : ap_t.numel()] = ap_t

        rf: torch.Tensor = item["roi_frames"]  # type: ignore[assignment]
        fl: torch.Tensor = item["flap_labels"]  # type: ignore[assignment]
        tv = rf.shape[0]
        roi_frames[i, :tv] = rf
        flap_labels[i, :tv] = fl
        vid_lengths[i] = tv

        spk_labels[i] = int(item["spk_label"])  # type: ignore[arg-type]
        emo_labels[i] = int(item["emo_label"])  # type: ignore[arg-type]
        syllable_counts[i] = int(item["syllable_count"])  # type: ignore[arg-type]

    return {
        "ja_wav": ja_wavs,
        "hi_wav": hi_wavs,
        "wav_lengths": wav_lengths,
        "src_ids": src_ids,
        "tgt_ids": tgt_ids,
        "ja_ctc_ids": ja_ctc_ids,
        "ja_ctc_lengths": ja_ctc_lengths,
        "hi_ctc_ids": hi_ctc_ids,
        "hi_ctc_lengths": hi_ctc_lengths,
        "has_ja_text": has_ja_text,
        "has_hi_text": has_hi_text,
        "phoneme_ids": phoneme_ids,
        "viseme_ids": viseme_ids,
        "aperture_targets": aperture_targets,
        "roi_frames": roi_frames,
        "flap_labels": flap_labels,
        "vid_lengths": vid_lengths,
        "spk_labels": spk_labels,
        "emo_labels": emo_labels,
        "syllable_counts": syllable_counts,
    }
