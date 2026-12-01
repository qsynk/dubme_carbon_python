import numpy as np
import torch
import torch.nn.functional as F

from dubme_carbon.config import CarbonSignConfig
from dubme_carbon.data.synthetic_builder import synthesize_formant_speech
from dubme_carbon.models.watermark import CarbonSignWatermarker


def test_carbonsign_imperceptibility_and_survival_under_sfx_and_vocal_cutting():
    torch.manual_seed(7)
    cfg = CarbonSignConfig(hidden_dim=48, default_signature_id=0x5E9)
    wm = CarbonSignWatermarker(cfg).eval()
    sr = cfg.sample_rate

    # Generate 3.6s realistic harmonic speech vocal + 0.5s pure silence tail
    speech_np, _ = synthesize_formant_speech(
        phoneme_apertures=[0.0, 0.9, 0.2, 0.85, 0.1, 0.95, 0.3, 0.8, 0.15, 0.9, 0.0],
        duration_sec=3.6,
        base_f0=165.0,
        formants=(540.0, 1520.0, 2600.0),
        emotion="angry",
        sample_rate=sr,
        seed=42,
    )
    speech_t = torch.from_numpy(speech_np)
    silence_tail = torch.zeros(int(0.5 * sr))
    clean_vocal = torch.cat([speech_t, silence_tail], dim=0).unsqueeze(0)

    # Embed custom generation signature 0x5E9
    sig_id = torch.tensor([0x5E9], dtype=torch.long)
    out = wm.embed(clean_vocal, signature_ids=sig_id)
    wm_vocal = out["watermarked_wav"]

    # 1. Verify high audio quality (imperceptible SNR) & ZERO noise added to silent tail!
    active_clean = clean_vocal[:, : speech_t.numel()]
    active_wm = wm_vocal[:, : speech_t.numel()]
    snr_db = 10.0 * torch.log10(active_clean.pow(2).mean() / (active_wm - active_clean).pow(2).mean())
    assert float(snr_db.item()) > 32.0, f"Expected imperceptible SNR > 32 dB, got {snr_db.item():.2f} dB"

    silent_diff = (wm_vocal[:, speech_t.numel() + 960 :] - clean_vocal[:, speech_t.numel() + 960 :]).abs().max()
    assert float(silent_diff.item()) < 1e-5, "Silence must remain completely clean without hiss!"

    # 2. Clean watermarked detection
    res_clean = wm.detect(wm_vocal[0])
    assert res_clean.is_watermarked is True
    assert res_clean.crc_verified is True
    assert res_clean.magic_byte == 0xCB
    assert res_clean.signature_id == 0x5E9

    # 3. Heavy Editing + Loud Anime SFX + BGM + Dynamic Compression + Resampling
    N = wm_vocal.shape[-1]
    t = torch.arange(N, dtype=torch.float32) / float(sr)
    bgm_sfx = (
        0.04 * torch.sin(2.0 * 3.14159 * 180.0 * t)
        + 0.03 * torch.sin(2.0 * 3.14159 * 360.0 * t)
        + 0.015 * torch.randn(N)
    )
    edited = torch.tanh((wm_vocal[0] + bgm_sfx) * 1.2) / 1.15
    # Resample 24kHz -> 16kHz -> 24kHz
    down = F.interpolate(edited[None, None, :], size=int(N * 16000 / 24000), mode="linear", align_corners=False)
    attacked = F.interpolate(down, size=N, mode="linear", align_corners=False).view(-1)

    res_sfx = wm.detect(attacked)
    assert res_sfx.is_watermarked is True
    assert res_sfx.crc_verified is True
    assert res_sfx.signature_id == 0x5E9

    # 4. EXTREME VOCAL CUTTING & SPLICING:
    # Cut ONLY a 0.95-second fragment from an unaligned sample offset (sample 9,731)
    # and splice it between 2.0 seconds of unwatermarked speech/noise on both sides!
    cut_offset = 9731
    cut_len = int(0.95 * sr)
    cut_fragment = attacked[cut_offset : cut_offset + cut_len]

    unwm_speech, _ = synthesize_formant_speech(
        phoneme_apertures=[0.2, 0.8, 0.1, 0.7, 0.2],
        duration_sec=1.5,
        base_f0=210.0,
        formants=(650.0, 1750.0, 2800.0),
        emotion="neutral",
        sample_rate=sr,
        seed=99,
    )
    unwm_t = torch.from_numpy(unwm_speech)
    spliced_timeline = torch.cat([unwm_t, cut_fragment, unwm_t], dim=0)

    res_cut = wm.detect(spliced_timeline)
    assert res_cut.is_watermarked is True
    assert res_cut.crc_verified is True
    assert res_cut.signature_id == 0x5E9
    assert len(res_cut.localized_segments_sec) >= 1

    # 5. Negative Control: Unwatermarked speech + SFX must NOT trigger false positive
    res_neg = wm.detect(unwm_t + 0.02 * torch.randn_like(unwm_t))
    assert res_neg.crc_verified is False
    assert res_neg.is_watermarked is False
