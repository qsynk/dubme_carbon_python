"""
Unified Japanese + Devanagari Hindi + Roman Hinglish + English Code-Switching
Tokenizer, Schwa-Aware G2P, Syllable Estimator, and Anime Viseme Mapper.

Exportable to JSON so the Rust inference engine executes identical 1:1 G2P & tokenization.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Dict, List, Sequence, Tuple


ANIME_VISEME_NAMES: Tuple[str, ...] = (
    "SIL",          # 0: Silence / pause -> Mouth CLOSED
    "BILABIAL",     # 1: p, ph, b, bh, m -> Mouth CLOSED (tight lip closure!)
    "LABIODENTAL",  # 2: f, v, w -> Half-closed
    "DENTAL_ALV",   # 3: t, th, d, dh, n, l, s, z, r -> Slightly open / teeth
    "PALATAL_RET",  # 4: ch, j, sh, retroflex T, D, N -> Half-open
    "VELAR_GLOT",   # 5: k, kh, g, gh, h, ng -> Context-dependent half-open
    "VOWEL_CLOSE",  # 6: i, ii, u, uu -> Small rounded / narrow half-open
    "VOWEL_MID",    # 7: e, ee, o, oo, schwa -> Medium open
    "VOWEL_OPEN",   # 8: aa, ai, au, ae -> Full OPEN anime mouth flap
    "VOWEL_WIDE",   # 9: Exclaimed open vowel / shout -> WIDE_SHOUT anime flap
    "NASAL_CODA",   # 10: anusvara / chandrabindu nasalization
    "BREATH_GASP",  # 11: Anime gasp / sigh / laugh breath token
)

# Target mouth aperture [0.0 = closed, 1.0 = wide open] per viseme ID for Flap-Locked Alignment
VISEME_APERTURE_TARGET: Tuple[float, ...] = (
    0.0,   # SIL
    0.0,   # BILABIAL (must close lips!)
    0.20,  # LABIODENTAL
    0.32,  # DENTAL_ALV
    0.38,  # PALATAL_RET
    0.40,  # VELAR_GLOT
    0.45,  # VOWEL_CLOSE
    0.72,  # VOWEL_MID
    0.92,  # VOWEL_OPEN
    1.00,  # VOWEL_WIDE
    0.35,  # NASAL_CODA
    0.65,  # BREATH_GASP
)

HINGLISH_STYLE_MODES: Dict[str, int] = {
    "pure_hindi": 0,
    "natural_hinglish": 1,   # Default studio anime style: conversational Hindi + natural English words
    "urban_hinglish": 2,     # Higher English lexical density for modern/sci-fi/school anime
}

EMOTION_TAGS: Tuple[str, ...] = (
    "neutral",
    "happy",
    "angry",
    "sad",
    "shock",
    "whisper",
    "smug",
    "panic",
)

# Complete phoneme inventory for Hindi + Indian/Standard English code-switching + prosodic markers
PHONEME_INVENTORY: Tuple[str, ...] = (
    "<pad>", "<bos>", "<eos>", "<sp>", "<pause>", "<gasp>", "<excl>",
    # Vowels
    "ə", "aː", "ɪ", "iː", "ʊ", "uː", "eː", "ɛ", "æ", "oː", "ɔː", "aɪ", "aʊ",
    # Bilabials
    "p", "pʰ", "b", "bʰ", "m",
    # Labiodentals / Approximants
    "f", "v", "w", "j",
    # Dentals & Alveolars
    "t̪", "t̪ʰ", "d̪", "d̪ʰ", "t", "d", "n", "l", "r", "s", "z",
    # Retroflexes (signature authentic Hindi/Indic sounds!)
    "ʈ", "ʈʰ", "ɖ", "ɖʰ", "ɳ", "ɽ",
    # Palatals / Postalveolars
    "tʃ", "tʃʰ", "dʒ", "dʒʰ", "ʃ", "ʒ",
    # Velars & Glottals & Nasals
    "k", "kʰ", "ɡ", "ɡʰ", "ŋ", "h", "◌̃",
)

PHONEME_TO_VISEME: Dict[str, int] = {
    "<pad>": 0, "<bos>": 0, "<eos>": 0, "<sp>": 0, "<pause>": 0,
    "<gasp>": 11, "<excl>": 9,
    "ə": 7, "aː": 8, "ɪ": 6, "iː": 6, "ʊ": 6, "uː": 6,
    "eː": 7, "ɛ": 7, "æ": 8, "oː": 7, "ɔː": 8, "aɪ": 8, "aʊ": 8,
    "p": 1, "pʰ": 1, "b": 1, "bʰ": 1, "m": 1,
    "f": 2, "v": 2, "w": 2, "j": 4,
    "t̪": 3, "t̪ʰ": 3, "d̪": 3, "d̪ʰ": 3, "t": 3, "d": 3,
    "n": 3, "l": 3, "r": 3, "s": 3, "z": 3,
    "ʈ": 4, "ʈʰ": 4, "ɖ": 4, "ɖʰ": 4, "ɳ": 4, "ɽ": 4,
    "tʃ": 4, "tʃʰ": 4, "dʒ": 4, "dʒʰ": 4, "ʃ": 4, "ʒ": 4,
    "k": 5, "kʰ": 5, "ɡ": 5, "ɡʰ": 5, "ŋ": 5, "h": 5, "◌̃": 10,
}

VOWEL_PHONEMES = {"ə", "aː", "ɪ", "iː", "ʊ", "uː", "eː", "ɛ", "æ", "oː", "ɔː", "aɪ", "aʊ"}

# Curated English dubbing lexicon for crisp Hinglish code-switching pronunciation
ENGLISH_DUB_LEXICON: Dict[str, List[str]] = {
    "wait": ["w", "eː", "t"],
    "stop": ["s", "ʈ", "ɔː", "p"],
    "impossible": ["ɪ", "m", "p", "ɔː", "s", "ɪ", "b", "ə", "l"],
    "possible": ["p", "ɔː", "s", "ɪ", "b", "ə", "l"],
    "ready": ["r", "ɛ", "ɖ", "iː"],
    "power": ["p", "aʊ", "ə", "r"],
    "level": ["l", "ɛ", "v", "ə", "l"],
    "captain": ["k", "æ", "p", "ʈ", "ə", "n"],
    "plan": ["p", "l", "æ", "n"],
    "system": ["s", "ɪ", "s", "ʈ", "ə", "m"],
    "attack": ["ə", "ʈ", "æ", "k"],
    "control": ["k", "ə", "n", "ʈ", "r", "oː", "l"],
    "chance": ["tʃ", "aː", "n", "s"],
    "trust": ["ʈ", "r", "ə", "s", "ʈ"],
    "sorry": ["s", "ɔː", "r", "iː"],
    "danger": ["ɖ", "eː", "n", "dʒ", "ə", "r"],
    "dangerous": ["ɖ", "eː", "n", "dʒ", "ə", "r", "ə", "s"],
    "mission": ["m", "ɪ", "ʃ", "ə", "n"],
    "team": ["ʈ", "iː", "m"],
    "boss": ["b", "ɔː", "s"],
    "fight": ["f", "aɪ", "ʈ"],
    "energy": ["ɛ", "n", "ə", "r", "dʒ", "iː"],
    "shield": ["ʃ", "iː", "l", "ɖ"],
    "target": ["ʈ", "aː", "r", "ɡ", "ɛ", "ʈ"],
    "secret": ["s", "iː", "k", "r", "ɛ", "ʈ"],
    "limit": ["l", "ɪ", "m", "ɪ", "ʈ"],
    "final": ["f", "aɪ", "n", "ə", "l"],
    "promise": ["p", "r", "ɔː", "m", "ɪ", "s"],
    "seriously": ["s", "ɪ", "r", "iː", "ə", "s", "l", "iː"],
    "please": ["p", "l", "iː", "z"],
    "okay": ["oː", "k", "eː"],
    "ok": ["oː", "k", "eː"],
    "hero": ["h", "iː", "r", "oː"],
    "monster": ["m", "ɔː", "n", "s", "ʈ", "ə", "r"],
    "magic": ["m", "æ", "dʒ", "ɪ", "k"],
    "time": ["ʈ", "aɪ", "m"],
    "over": ["oː", "v", "ə", "r"],
    "move": ["m", "uː", "v"],
    "fast": ["f", "aː", "s", "ʈ"],
    "relax": ["r", "ɪ", "l", "æ", "k", "s"],
    "focus": ["f", "oː", "k", "ə", "s"],
    "crazy": ["k", "r", "eː", "z", "iː"],
    "strong": ["s", "ʈ", "r", "ɔː", "ŋ"],
    "training": ["ʈ", "r", "eː", "n", "ɪ", "ŋ"],
    "signal": ["s", "ɪ", "ɡ", "n", "ə", "l"],
    "backup": ["b", "æ", "k", "ə", "p"],
    "monster": ["m", "ɔː", "n", "s", "ʈ", "ə", "r"],
    "demon": ["ɖ", "iː", "m", "ə", "n"],
    "king": ["k", "ɪ", "ŋ"],
    "master": ["m", "aː", "s", "ʈ", "ə", "r"],
    "sensei": ["s", "ɛ", "n", "s", "eː"],
    "senpai": ["s", "ɛ", "n", "p", "aɪ"],
}

# Devanagari independent vowels, matras, and consonants
DEVANAGARI_INDEP_VOWELS: Dict[str, str] = {
    "अ": "ə", "आ": "aː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ए": "eː", "ऐ": "aɪ", "ओ": "oː", "औ": "aʊ", "ऍ": "æ", "ऑ": "ɔː", "ऋ": "r",
}

DEVANAGARI_MATRAS: Dict[str, str] = {
    "ा": "aː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː",
    "े": "eː", "ै": "aɪ", "ो": "oː", "ौ": "aʊ", "ॅ": "æ", "ॉ": "ɔː", "ृ": "r",
}

DEVANAGARI_CONSONANTS: Dict[str, str] = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʰ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʰ", "ञ": "n",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʰ", "ण": "ɳ", "ड़": "ɽ", "ढ़": "ɽ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʰ", "न": "n",
    "प": "p", "फ": "pʰ", "फ़": "f", "ब": "b", "भ": "bʰ", "म": "m",
    "य": "j", "र": "r", "ल": "l", "व": "v",
    "श": "ʃ", "ष": "ʃ", "स": "s", "ज़": "z", "ह": "h",
    "क़": "k", "ख़": "kʰ", "ग़": "ɡ",
}

HALANT = "्"
NUKTA = "़"
ANUSVARA = {"ं", "ँ"}


@dataclass
class PhonemeVisemeSequence:
    phonemes: List[str]
    phoneme_ids: List[int]
    viseme_ids: List[int]
    aperture_targets: List[float]
    syllable_count: int
    english_word_ratio: float


class HinglishProcessor:
    """
    Deterministic Japanese + Hindi/Hinglish text processor, G2P engine,
    schwa-deletion rules, and syllable/viseme planner.
    """

    def __init__(self, src_vocab_size: int = 640, tgt_vocab_size: int = 768) -> None:
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size

        self.phoneme_to_id: Dict[str, int] = {p: i for i, p in enumerate(PHONEME_INVENTORY)}
        self.id_to_phoneme: Dict[int, str] = {i: p for i, p in enumerate(PHONEME_INVENTORY)}

        # Build compact byte/token vocabularies with special control tokens for ScriptAdapterLM
        self.special_tokens: List[str] = [
            "<pad>", "<bos>", "<eos>", "<unk>", "<sep>",
            "<style:pure_hindi>", "<style:natural_hinglish>", "<style:urban_hinglish>",
        ]
        for emo in EMOTION_TAGS:
            self.special_tokens.append(f"<emo:{emo}>")
        for syl in range(1, 65):
            self.special_tokens.append(f"<syl:{syl}>")

        # Common Hinglish + Hindi conversational dubbing subwords for compact fast LM vocabulary
        self.common_hinglish_words: List[str] = [
            "kya", "tum", "main", "hum", "yeh", "woh", "hai", "hain", "ho", "tha", "thi",
            "nahi", "mat", "ruko", "wait", "karo", "kar", "sakte", "abhi", "yahan", "wahan",
            "impossible", "ready", "power", "level", "captain", "plan", "system", "attack",
            "control", "chance", "trust", "sorry", "stop", "danger", "mission", "team",
            "fight", "energy", "target", "secret", "limit", "final", "promise", "please",
            "okay", "yaar", "bilkul", "dekho", "suno", "bhaago", "chalo", "khatam", "pata",
            "kyun", "kaise", "kab", "kaun", "kuch", "sab", "bahut", "zyada", "thoda",
            "mera", "meri", "mere", "tumhara", "tumhari", "uska", "apna", "apni",
            "ek", "do", "aur", "lekin", "par", "agar", "toh", "bhi", "hi", "se", "ko", "mein", "pe",
        ]

        self.tgt_token_to_id: Dict[str, int] = {}
        for tok in self.special_tokens:
            self._add_tgt_tok(tok)
        # UTF-8 byte fallback tokens [byte:0..255] guarantee 100% open-vocabulary coverage (Devanagari + English!)
        for b in range(256):
            self._add_tgt_tok(f"<byte:{b}>")
        for w in self.common_hinglish_words:
            if len(self.tgt_token_to_id) < self.tgt_vocab_size:
                self._add_tgt_tok(f"▁{w}")
        while len(self.tgt_token_to_id) < self.tgt_vocab_size:
            self._add_tgt_tok(f"<extra_{len(self.tgt_token_to_id)}>")
        self.id_to_tgt_token: Dict[int, str] = {v: k for k, v in self.tgt_token_to_id.items()}

        # Source Japanese vocabulary: special tokens + UTF-8 byte fallback + Atomic Kana & Core Anime Kanji!
        self.src_token_to_id: Dict[str, int] = {}
        for tok in self.special_tokens:
            if len(self.src_token_to_id) < self.src_vocab_size:
                self.src_token_to_id[tok] = len(self.src_token_to_id)
        for b in range(256):
            if len(self.src_token_to_id) < self.src_vocab_size:
                self.src_token_to_id[f"<byte:{b}>"] = len(self.src_token_to_id)

        # Atomic Hiragana + Katakana + Punctuation + High-Frequency Anime Kanji for fast CTC Speech Recognition!
        ja_atomic_chars: List[str] = (
            [chr(c) for c in range(0x3041, 0x3097)]   # Hiragana ぁ..ん (86)
            + [chr(c) for c in range(0x30A1, 0x30FB)] # Katakana ァ..ヺ (90)
            + ["ー", "！", "？", "、", "。", "…", "「", "」", " ", "!"]
            + list(
                "待何俺君私僕今行来見聞言思知戦逃守勝負力強弱危信絶対無理隊長世界敵仲間本当死生助"
                "手目心気時人前後上下大小全部一二三先生輩駄悪良早遅高必頼許終始変動止走飛撃斬覚悟"
                "決定作戦準備完了目標最高秘密約束限界最後希望運命魔法魔王勇者神様兄姉弟妹友恋声名"
            )
        )
        for ch in ja_atomic_chars:
            if ch not in self.src_token_to_id and len(self.src_token_to_id) < self.src_vocab_size:
                self.src_token_to_id[ch] = len(self.src_token_to_id)

        while len(self.src_token_to_id) < self.src_vocab_size:
            self.src_token_to_id[f"<src_extra_{len(self.src_token_to_id)}>"] = len(self.src_token_to_id)
        self.id_to_src_token: Dict[int, str] = {v: k for k, v in self.src_token_to_id.items()}

    def _add_tgt_tok(self, tok: str) -> None:
        if tok not in self.tgt_token_to_id and len(self.tgt_token_to_id) < self.tgt_vocab_size:
            self.tgt_token_to_id[tok] = len(self.tgt_token_to_id)

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    def _encode_ja_chars_or_bytes(self, text: str, max_tokens: int) -> List[int]:
        out: List[int] = []
        for ch in text:
            if len(out) >= max_tokens:
                break
            if ch in self.src_token_to_id:
                out.append(self.src_token_to_id[ch])
            else:
                for b in ch.encode("utf-8"):
                    if len(out) >= max_tokens:
                        break
                    out.append(self.src_token_to_id[f"<byte:{b}>"])
        return out

    def encode_japanese_ctc(self, ja_text: str, max_len: int = 192) -> List[int]:
        """Encode pure Japanese transcript into non-blank atomic Kana/Kanji/Byte token IDs for Conformer-CTC."""
        cleaned = ja_text.strip()
        if not cleaned:
            return []
        return [tid for tid in self._encode_ja_chars_or_bytes(cleaned, max_len) if tid != 0]

    def decode_japanese_tokens(self, token_ids: Sequence[int]) -> str:
        """Losslessly decode Japanese token IDs (atomic Kana/Kanji + UTF-8 byte fallback) into string."""
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="ignore"))
                byte_buf.clear()

        for idx in token_ids:
            tok = self.id_to_src_token.get(int(idx), "")
            if not tok or tok in ("<pad>", "<bos>", "<unk>", "<sep>"):
                continue
            if tok == "<eos>":
                break
            if tok.startswith("<byte:") and tok.endswith(">"):
                byte_buf.append(int(tok[6:-1]))
            elif tok.startswith("<") and tok.endswith(">"):
                continue
            else:
                flush_bytes()
                out_parts.append(tok)
        flush_bytes()
        return "".join(out_parts).strip()

    def encode_japanese_source(
        self,
        ja_text: str,
        syllable_budget: int = 12,
        style: str = "natural_hinglish",
        emotion: str = "neutral",
        scene_context: str = "",
        max_len: int = 256,
    ) -> List[int]:
        """Encode Japanese text + dubbing control tags + optional scene dialogue context."""
        syl_clamped = max(1, min(64, int(syllable_budget)))
        style_tok = f"<style:{style if style in HINGLISH_STYLE_MODES else 'natural_hinglish'}>"
        emo_tok = f"<emo:{emotion if emotion in EMOTION_TAGS else 'neutral'}>"
        syl_tok = f"<syl:{syl_clamped}>"

        ids: List[int] = [
            self.bos_id,
            self.src_token_to_id[style_tok],
            self.src_token_to_id[emo_tok],
            self.src_token_to_id[syl_tok],
        ]
        if scene_context.strip():
            ctx_ids = self._encode_ja_chars_or_bytes(scene_context.strip()[-48:], 48)
            ids.extend(ctx_ids)
            ids.append(self.src_token_to_id["<sep>"])

        rem = max(0, max_len - len(ids) - 1)
        ids.extend(self._encode_ja_chars_or_bytes(ja_text.strip(), rem))
        ids.append(self.eos_id)
        return ids

    def encode_hinglish_ctc(self, text: str, max_len: int = 192) -> List[int]:
        """Encode Hindi/Hinglish speech transcript into non-blank target IDs for Bilingual Conformer-CTC."""
        full = self.encode_hinglish_target(text, max_len=max_len + 2)
        return [tid for tid in full if tid not in (self.pad_id, self.bos_id, self.eos_id)]

    def encode_hinglish_target(self, text: str, max_len: int = 256) -> List[int]:
        """Hybrid word-piece + UTF-8 byte lossless encoding for Hindi/Hinglish script."""
        ids: List[int] = [self.bos_id]
        tokens = re.findall(r"\S+|\s+", text.strip())
        for chunk in tokens:
            if len(ids) >= max_len - 1:
                break
            whole_key = f"▁{chunk}"
            if whole_key in self.tgt_token_to_id:
                ids.append(self.tgt_token_to_id[whole_key])
            else:
                for b in chunk.encode("utf-8"):
                    if len(ids) >= max_len - 1:
                        break
                    ids.append(self.tgt_token_to_id[f"<byte:{b}>"])
        ids.append(self.eos_id)
        return ids[:max_len]

    def decode_hinglish_tokens(self, token_ids: Sequence[int]) -> str:
        """Losslessly decode target token IDs back into Hindi / Hinglish string."""
        out_parts: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in token_ids:
            tok = self.id_to_tgt_token.get(int(idx), "")
            if tok in ("<pad>", "<bos>"):
                continue
            if tok == "<eos>":
                break
            if tok.startswith("<byte:") and tok.endswith(">"):
                byte_val = int(tok[6:-1])
                byte_buf.append(byte_val)
            elif tok.startswith("▁"):
                flush_bytes()
                word = tok[1:]
                if out_parts and not out_parts[-1].endswith(" "):
                    out_parts.append(" ")
                out_parts.append(word)
            elif not tok.startswith("<"):
                flush_bytes()
                out_parts.append(tok)
        flush_bytes()
        return re.sub(r"\s+", " ", "".join(out_parts)).strip()

    def estimate_japanese_moras(self, ja_text: str) -> int:
        """Estimate spoken Japanese mora count to anchor cross-lingual speech pacing."""
        cleaned = re.sub(r"[\s\.,!?;:।・「」『』（）\(\)\-\—…]+", "", ja_text)
        if not cleaned:
            return 1
        # Small kana combine with previous mora; long vowel mark 'ー' and 'っ' count as full moras
        small_kana = set("ゃゅょぁぃぅぇぉャュョァィゥェォ")
        moras = sum(1 for ch in cleaned if ch not in small_kana)
        return max(1, moras)

    def _devanagari_word_to_phonemes(self, word: str) -> List[str]:
        """
        Convert a Devanagari Hindi word to IPA phonemes with authentic Hindi Schwa Deletion:
        - Word-final inherent schwa is deleted (e.g., 'कमल' -> k ə m ə l, NOT k ə m ə l ə; 'करना' -> k ə r n aː).
        - Medial schwa in VC_CV environment before a full vowel is deleted ('समझा' -> s ə m dʒʰ aː).
        """
        # Normalize precomposed nukta forms
        chars = list(word)
        units: List[Tuple[str, str]] = []  # ("C", ipa) | ("V", ipa) | ("M", ipa) | ("H", "") | ("N", "◌̃")
        i = 0
        while i < len(chars):
            ch = chars[i]
            if i + 1 < len(chars) and chars[i + 1] == NUKTA:
                combined = ch + NUKTA
                ipa = DEVANAGARI_CONSONANTS.get(combined, DEVANAGARI_CONSONANTS.get(ch, ""))
                if ipa:
                    units.append(("C", ipa))
                i += 2
                continue
            if ch in DEVANAGARI_CONSONANTS:
                units.append(("C", DEVANAGARI_CONSONANTS[ch]))
            elif ch in DEVANAGARI_INDEP_VOWELS:
                units.append(("V", DEVANAGARI_INDEP_VOWELS[ch]))
            elif ch in DEVANAGARI_MATRAS:
                units.append(("M", DEVANAGARI_MATRAS[ch]))
            elif ch == HALANT:
                units.append(("H", ""))
            elif ch in ANUSVARA:
                units.append(("N", "◌̃"))
            i += 1

        # Expand consonants with explicit matras, halants, or inherent schwa candidates ("S")
        expanded: List[Tuple[str, str]] = []
        u_idx = 0
        while u_idx < len(units):
            utype, val = units[u_idx]
            if utype == "C":
                expanded.append(("C", val))
                if u_idx + 1 < len(units) and units[u_idx + 1][0] == "M":
                    expanded.append(("V", units[u_idx + 1][1]))
                    u_idx += 2
                elif u_idx + 1 < len(units) and units[u_idx + 1][0] == "H":
                    u_idx += 2  # Conjunct consonant: suppress inherent schwa
                else:
                    expanded.append(("S", "ə"))  # Inherent schwa candidate
                    u_idx += 1
            else:
                expanded.append((utype, val))
                u_idx += 1

        # Apply Hindi Schwa Deletion rules:
        # 1) Delete word-final inherent schwa on multi-consonant words (keep monosyllabic like 'न' -> n ə)
        consonant_count = sum(1 for t, _ in expanded if t == "C")
        if consonant_count >= 2 and expanded and expanded[-1][0] == "S":
            expanded.pop()

        # 2) Medial schwa deletion: V C [S] C V -> V C C V (e.g., k a r [ə] n aː -> k ə r n aː)
        result: List[str] = []
        for idx, (etype, val) in enumerate(expanded):
            if etype == "S":
                prev_has_vowel = idx >= 2 and expanded[idx - 1][0] == "C" and expanded[idx - 2][0] in ("V", "S")
                next_has_cv = (
                    idx + 2 < len(expanded)
                    and expanded[idx + 1][0] == "C"
                    and expanded[idx + 2][0] == "V"
                )
                if prev_has_vowel and next_has_cv:
                    continue
                result.append("ə")
            elif val:
                result.append(val)
        return result

    def _roman_hinglish_or_english_to_phonemes(self, word: str) -> Tuple[List[str], bool]:
        """Convert Romanized Hindi or inline English word into unified Indic-English IPA."""
        w = word.lower().strip("'")
        if not w:
            return [], False
        if w in ENGLISH_DUB_LEXICON:
            return list(ENGLISH_DUB_LEXICON[w]), True

        # Detect likely English morphological patterns if not in core Hindi closed-class words
        hindi_core = set(self.common_hinglish_words) - set(ENGLISH_DUB_LEXICON.keys())
        is_english = bool(
            w not in hindi_core
            and re.search(r"(tion|sion|ing|ght|ck|qu|x|able|ible|ment|ness|ly|er|est)$", w)
        )

        # Greedy multi-character digraph G2P supporting both Romanized Hindi & English words
        digraph_rules: List[Tuple[str, List[str]]] = [
            ("tion", ["ʃ", "ə", "n"]),
            ("sion", ["ʒ", "ə", "n"]),
            ("chh", ["tʃʰ"]),
            ("sh", ["ʃ"]),
            ("ch", ["tʃ"]),
            ("kh", ["kʰ"]),
            ("gh", ["ɡʰ"]),
            ("jh", ["dʒʰ"]),
            ("ph", ["f" if is_english else "pʰ"]),
            ("bh", ["bʰ"]),
            ("th", ["t̪ʰ"]),
            ("dh", ["d̪ʰ"]),
            ("ng", ["ŋ"]),
            ("ck", ["k"]),
            ("qu", ["k", "w"]),
            ("aa", ["aː"]),
            ("ee", ["iː"]),
            ("oo", ["uː"]),
            ("ai", ["aɪ" if not is_english else "eː"]),
            ("ay", ["eː"]),
            ("au", ["aʊ"]),
            ("ou", ["aʊ"]),
            ("ow", ["aʊ"]),
            ("ea", ["iː"]),
            ("oa", ["oː"]),
        ]
        single_map: Dict[str, List[str]] = {
            "a": ["ə"],
            "b": ["b"],
            "c": ["k"],
            "d": ["d̪" if not is_english else "ɖ"],
            "e": ["eː" if not is_english else "ɛ"],
            "f": ["f"],
            "g": ["ɡ"],
            "h": ["h"],
            "i": ["ɪ"],
            "j": ["dʒ"],
            "k": ["k"],
            "l": ["l"],
            "m": ["m"],
            "n": ["n"],
            "o": ["oː"],
            "p": ["p"],
            "q": ["k"],
            "r": ["r"],
            "s": ["s"],
            "t": ["t̪" if not is_english else "ʈ"],
            "u": ["ʊ"],
            "v": ["v"],
            "w": ["w"],
            "x": ["k", "s"],
            "y": ["j" if len(w) > 1 and not w.endswith("y") else "iː"],
            "z": ["z"],
        }

        phonemes: List[str] = []
        i = 0
        while i < len(w):
            matched = False
            for pat, repl in digraph_rules:
                if w.startswith(pat, i):
                    phonemes.extend(repl)
                    i += len(pat)
                    matched = True
                    break
            if not matched:
                ch = w[i]
                # Silent final 'e' in English words like 'time', 'make', 'game'
                if is_english and i == len(w) - 1 and ch == "e" and len(w) > 3 and any(
                    p in VOWEL_PHONEMES for p in phonemes
                ):
                    i += 1
                    continue
                if ch in single_map:
                    phonemes.extend(single_map[ch])
                i += 1
        return phonemes, is_english

    def text_to_phonemes_and_visemes(self, text: str) -> PhonemeVisemeSequence:
        """
        Convert any Devanagari Hindi, Romanized Hinglish, or mixed Hindi+English dubbing line
        into phonemes, phoneme IDs, 12-class Anime Viseme IDs, aperture targets, and syllable count.
        """
        phonemes: List[str] = ["<bos>"]
        tokens = re.findall(r"[\u0900-\u097F]+|[A-Za-z']+|[.,!?;:।…\-]+", text)

        total_words = 0
        english_words = 0
        is_exclaimed = "!" in text

        for idx, tok in enumerate(tokens):
            if re.match(r"^[.,!?;:।…\-]+$", tok):
                if "!" in tok:
                    phonemes.append("<excl>")
                elif any(p in tok for p in (".", ",", ";", ":", "।", "…", "?")):
                    phonemes.append("<pause>")
                continue

            if idx > 0 and phonemes[-1] not in ("<bos>", "<pause>", "<sp>"):
                phonemes.append("<sp>")

            total_words += 1
            if re.match(r"^[\u0900-\u097F]+$", tok):
                word_ph = self._devanagari_word_to_phonemes(tok)
            else:
                word_ph, is_eng = self._roman_hinglish_or_english_to_phonemes(tok)
                if is_eng:
                    english_words += 1
            phonemes.extend(word_ph)

        phonemes.append("<eos>")

        phoneme_ids = [self.phoneme_to_id.get(p, 0) for p in phonemes]
        viseme_ids: List[int] = []
        for p in phonemes:
            vid = PHONEME_TO_VISEME.get(p, 0)
            # Upgrade open vowels in exclaimed anime lines ("Ruko!", "Impossible hai!") to WIDE_SHOUT
            if is_exclaimed and vid == 8:
                vid = 9
            viseme_ids.append(vid)

        aperture_targets = [VISEME_APERTURE_TARGET[v] for v in viseme_ids]
        syllable_count = max(1, sum(1 for p in phonemes if p in VOWEL_PHONEMES))
        eng_ratio = float(english_words) / float(max(1, total_words))

        return PhonemeVisemeSequence(
            phonemes=phonemes,
            phoneme_ids=phoneme_ids,
            viseme_ids=viseme_ids,
            aperture_targets=aperture_targets,
            syllable_count=syllable_count,
            english_word_ratio=eng_ratio,
        )

    def export_metadata_json(self, path: str | Path) -> None:
        """Export deterministic tokenizer, phoneme, viseme, and lexicon tables for Rust 1:1 parity."""
        payload = {
            "phoneme_inventory": list(PHONEME_INVENTORY),
            "phoneme_to_viseme": PHONEME_TO_VISEME,
            "viseme_aperture_target": list(VISEME_APERTURE_TARGET),
            "english_dub_lexicon": ENGLISH_DUB_LEXICON,
            "src_token_to_id": self.src_token_to_id,
            "tgt_token_to_id": self.tgt_token_to_id,
            "hinglish_style_modes": HINGLISH_STYLE_MODES,
            "emotion_tags": list(EMOTION_TAGS),
        }
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
