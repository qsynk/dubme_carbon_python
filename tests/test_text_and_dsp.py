import math
import torch

from dubme_carbon.dsp.audio_mel import AudioDSP, compute_bark_masking_threshold
from dubme_carbon.text.hinglish_processor import HinglishProcessor


def test_hindi_schwa_deletion_and_hinglish_code_switching():
    proc = HinglishProcessor()

    # 1. Authentic Hindi word-final & medial schwa deletion ('कमल' -> k ə m ə l, 'करना' -> k ə r n aː)
    pv_kamal = proc.text_to_phonemes_and_visemes("कमल")
    assert pv_kamal.phonemes == ["<bos>", "k", "ə", "m", "ə", "l", "<eos>"]

    pv_karna = proc.text_to_phonemes_and_visemes("करना")
    assert pv_karna.phonemes == ["<bos>", "k", "ə", "r", "n", "aː", "<eos>"]

    # 2. Mixed Hindi + English code-switching ("Ruko! Yeh bilkul impossible hai, captain!")
    line = "Ruko! Yeh bilkul impossible hai, captain!"
    pv_mix = proc.text_to_phonemes_and_visemes(line)
    assert pv_mix.syllable_count >= 9
    assert pv_mix.english_word_ratio > 0.20
    # Exclaimed open vowels upgrade to viseme 9 (WIDE_SHOUT) & bilabials ('p', 'b', 'm') map to viseme 1 (CLOSED)
    assert 9 in pv_mix.viseme_ids
    assert 1 in pv_mix.viseme_ids

    # 3. Lossless encode -> decode for both Roman Hinglish and Devanagari + English
    for sample in [
        "Ruko! Yeh bilkul impossible hai, captain!",
        "क्या तुम ready हो? Plan अभी शुरू करते हैं!",
    ]:
        ids = proc.encode_hinglish_target(sample)
        decoded = proc.decode_hinglish_tokens(ids)
        assert decoded == sample


def test_stft_istft_roundtrip_f0_and_bark_silence_gate():
    dsp = AudioDSP()
    sr = dsp.cfg.sample_rate
    t = torch.arange(sr, dtype=torch.float32) / float(sr)
    # 220 Hz harmonic signal
    wav = (0.4 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.15 * torch.sin(2.0 * math.pi * 440.0 * t)).unsqueeze(0)

    spec = dsp.stft(wav)
    recon = dsp.istft(spec, length=wav.shape[-1])
    max_err = float((wav - recon).abs().max().item())
    assert max_err < 1e-4

    log_f0, voiced, _ = dsp.extract_f0_and_energy(wav)
    est_f0 = float(torch.exp(log_f0[voiced > 0.5].median()).item())
    assert 205.0 <= est_f0 <= 235.0

    # Silence must produce near-zero Bark simultaneous masking threshold (zero watermark hiss!)
    silence_spec = dsp.stft(torch.zeros((1, sr)))
    silence_mask = compute_bark_masking_threshold(silence_spec.abs())
    assert float(silence_mask.max().item()) < 1e-6
