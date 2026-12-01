//! Persistent Reusable CharacterVoiceVault in Rust.
//! Shares `vault_meta.json` + `vault_embeddings.safetensors` seamlessly with Python!

use crate::nn::WeightStore;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CharacterMeta {
    pub display_name: String,
    pub utterance_count: usize,
    pub locked: bool,
    pub base_f0_hz: f32,
    pub emotions: Vec<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct VaultMetaFile {
    speaker_dim: usize,
    ema_momentum: f32,
    similarity_threshold: f32,
    characters: HashMap<String, CharacterMeta>,
}

#[derive(Clone, Debug)]
pub struct CharacterEntry {
    pub id: String,
    pub meta: CharacterMeta,
    pub centroid: Vec<f32>,
}

pub struct RustVoiceVault {
    pub speaker_dim: usize,
    pub ema_momentum: f32,
    pub similarity_threshold: f32,
    pub entries: HashMap<String, CharacterEntry>,
}

pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    v.iter().map(|x| x / norm).collect()
}

pub fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

impl RustVoiceVault {
    pub fn empty(speaker_dim: usize) -> Self {
        Self {
            speaker_dim,
            ema_momentum: 0.85,
            similarity_threshold: 0.78,
            entries: HashMap::new(),
        }
    }

    pub fn load(vault_dir: &Path, fallback_dim: usize) -> Result<Self, String> {
        let meta_path = vault_dir.join("vault_meta.json");
        if !meta_path.exists() {
            return Ok(Self::empty(fallback_dim));
        }
        let raw = fs::read_to_string(&meta_path)
            .map_err(|e| format!("Failed reading {}: {}", meta_path.display(), e))?;
        let meta: VaultMetaFile =
            serde_json::from_str(&raw).map_err(|e| format!("Vault JSON parse error: {}", e))?;

        let emb_path = vault_dir.join("vault_embeddings.safetensors");
        let ws = if emb_path.exists() {
            Some(WeightStore::load_safetensors(&emb_path)?)
        } else {
            None
        };

        let mut entries = HashMap::new();
        for (cid, cmeta) in meta.characters {
            let centroid = if let Some(ref store) = ws {
                store
                    .tensors
                    .get(&format!("spk.{}", cid))
                    .map(|t| l2_normalize(&t.data))
                    .unwrap_or_else(|| vec![0.0; meta.speaker_dim])
            } else {
                vec![0.0; meta.speaker_dim]
            };
            entries.insert(
                cid.clone(),
                CharacterEntry {
                    id: cid,
                    meta: cmeta,
                    centroid,
                },
            );
        }

        Ok(Self {
            speaker_dim: meta.speaker_dim,
            ema_momentum: meta.ema_momentum,
            similarity_threshold: meta.similarity_threshold,
            entries,
        })
    }

    /// Recall an existing remembered character voice or register a new persistent slot!
    pub fn match_or_remember(
        &mut self,
        query_spk: &[f32],
        hint_id: Option<&str>,
        detected_f0_hz: Option<f32>,
    ) -> (String, Vec<f32>, f32, f32, bool) {
        let q = l2_normalize(query_spk);
        let init_f0 = detected_f0_hz.filter(|&f| f > 45.0).unwrap_or(185.0);

        if let Some(hid) = hint_id {
            if let Some(entry) = self.entries.get_mut(hid) {
                let sim = cosine_sim(&q, &entry.centroid);
                if !entry.meta.locked {
                    let blended: Vec<f32> = entry
                        .centroid
                        .iter()
                        .zip(q.iter())
                        .map(|(c, x)| self.ema_momentum * c + (1.0 - self.ema_momentum) * x)
                        .collect();
                    entry.centroid = l2_normalize(&blended);
                    if let Some(f0) = detected_f0_hz.filter(|&f| f > 45.0) {
                        entry.meta.base_f0_hz = 0.85 * entry.meta.base_f0_hz + 0.15 * f0;
                    }
                }
                entry.meta.utterance_count += 1;
                return (hid.to_string(), entry.centroid.clone(), sim, entry.meta.base_f0_hz, true);
            }
        }

        let mut best_id: Option<String> = None;
        let mut best_score = -1.0f32;
        let mut best_sim = -1.0f32;
        for (cid, entry) in &self.entries {
            let sim = cosine_sim(&q, &entry.centroid);
            let score = if let Some(f0) = detected_f0_hz.filter(|&f| f > 45.0) {
                if entry.meta.base_f0_hz > 45.0 {
                    sim + 0.08 - 0.30 * (f0 / entry.meta.base_f0_hz).ln().abs()
                } else {
                    sim
                }
            } else {
                sim
            };
            if score > best_score {
                best_score = score;
                best_sim = sim;
                best_id = Some(cid.clone());
            }
        }

        if hint_id.is_none() {
            if let Some(cid) = best_id {
                if best_score >= self.similarity_threshold {
                    let entry = self.entries.get_mut(&cid).unwrap();
                    if !entry.meta.locked {
                        let blended: Vec<f32> = entry
                            .centroid
                            .iter()
                            .zip(q.iter())
                            .map(|(c, x)| self.ema_momentum * c + (1.0 - self.ema_momentum) * x)
                            .collect();
                        entry.centroid = l2_normalize(&blended);
                        if let Some(f0) = detected_f0_hz.filter(|&f| f > 45.0) {
                            entry.meta.base_f0_hz = 0.85 * entry.meta.base_f0_hz + 0.15 * f0;
                        }
                    }
                    entry.meta.utterance_count += 1;
                    return (cid, entry.centroid.clone(), best_sim, entry.meta.base_f0_hz, true);
                }
            }
        }

        let new_id = hint_id
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("char_{:03}", self.entries.len() + 1));
        let entry = CharacterEntry {
            id: new_id.clone(),
            meta: CharacterMeta {
                display_name: new_id.clone(),
                utterance_count: 1,
                locked: false,
                base_f0_hz: init_f0,
                emotions: Vec::new(),
            },
            centroid: q.clone(),
        };
        self.entries.insert(new_id.clone(), entry);
        (new_id, q, 1.0, init_f0, false)
    }
}
