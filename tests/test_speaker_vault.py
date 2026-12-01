from pathlib import Path
import torch
import torch.nn.functional as F

from dubme_carbon.config import SpeakerVaultConfig
from dubme_carbon.models.speaker_vault import CharacterVoiceVault, SeiyuuTimbreEmotionEncoder


def test_persistent_voice_vault_recall_lock_and_persistence(tmp_path: Path):
    cfg = SpeakerVaultConfig(hidden_dim=64, speaker_dim=48, emotion_dim=48, num_layers=2)
    encoder = SeiyuuTimbreEmotionEncoder(cfg)
    mel = torch.randn(2, 80, 90)
    out = encoder(mel)
    assert out["e_spk"].shape == (2, 48)
    assert out["e_emo"].shape == (2, 48)

    vault = CharacterVoiceVault(speaker_dim=48, ema_momentum=0.85, similarity_threshold=0.78)
    v_hero = F.normalize(torch.randn(48), p=2, dim=0)
    v_rival = F.normalize(-v_hero + 0.1 * torch.randn(48), p=2, dim=0)

    # First appearance of hero -> registers 'char_ren'
    cid1, emb1, _ = vault.match_or_remember(v_hero, hint_character_id="char_ren", emotion_tag="angry", e_emo=out["e_emo"][0])
    assert cid1 == "char_ren"

    # Later scene WITHOUT character_id_hint -> automatically recalls 'char_ren' by voice similarity!
    noisy_hero = F.normalize(v_hero + 0.08 * torch.randn(48), p=2, dim=0)
    cid2, emb2, sim2 = vault.match_or_remember(noisy_hero)
    assert cid2 == "char_ren"
    assert sim2 >= 0.78

    # Distinct voice -> auto-creates new slot instead of corrupting char_ren
    cid3, _, _ = vault.match_or_remember(v_rival)
    assert cid3 != "char_ren"

    # Lock char_ren voice & verify centroid freezes against drift
    vault.register_or_update("char_ren", noisy_hero, lock_voice=True)
    frozen_before = vault.profiles["char_ren"].centroid.clone()
    vault.register_or_update("char_ren", torch.randn(48))
    assert torch.allclose(frozen_before, vault.profiles["char_ren"].centroid)

    # Save & reload vault (JSON + Safetensors)
    vault.save(tmp_path / "vault")
    reloaded = CharacterVoiceVault.load(tmp_path / "vault")
    assert "char_ren" in reloaded.profiles
    assert torch.allclose(reloaded.profiles["char_ren"].centroid, frozen_before)
