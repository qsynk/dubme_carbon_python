//! Native Rust Hindi/Hinglish G2P, Hindi Schwa Deletion, English Code-Switching Lexicon,
//! and 12-Class Anime Viseme Mapper loading `tokenizer_g2p.json` exported from Python.

use serde::Deserialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Deserialize, Debug)]
struct ExportedTokenizerMeta {
    phoneme_inventory: Vec<String>,
    phoneme_to_viseme: HashMap<String, usize>,
    viseme_aperture_target: Vec<f32>,
    english_dub_lexicon: HashMap<String, Vec<String>>,
    src_token_to_id: HashMap<String, usize>,
    tgt_token_to_id: HashMap<String, usize>,
    emotion_tags: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct PhonemeVisemeSeq {
    pub phonemes: Vec<String>,
    pub phoneme_ids: Vec<usize>,
    pub viseme_ids: Vec<usize>,
    pub aperture_targets: Vec<f32>,
    pub syllable_count: usize,
}

pub struct HinglishRustTokenizer {
    pub phoneme_to_id: HashMap<String, usize>,
    pub phoneme_to_viseme: HashMap<String, usize>,
    pub viseme_aperture: Vec<f32>,
    pub english_lexicon: HashMap<String, Vec<String>>,
    pub src_token_to_id: HashMap<String, usize>,
    pub id_to_src_token: HashMap<usize, String>,
    pub id_to_tgt_token: HashMap<usize, String>,
    pub emotion_tags: Vec<String>,
}

impl HinglishRustTokenizer {
    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("Failed reading tokenizer JSON {}: {}", path.display(), e))?;
        let meta: ExportedTokenizerMeta =
            serde_json::from_str(&raw).map_err(|e| format!("Tokenizer JSON parse error: {}", e))?;

        let mut phoneme_to_id = HashMap::new();
        for (i, p) in meta.phoneme_inventory.iter().enumerate() {
            phoneme_to_id.insert(p.clone(), i);
        }
        let id_to_src_token: HashMap<usize, String> = meta
            .src_token_to_id
            .iter()
            .map(|(k, &v)| (v, k.clone()))
            .collect();
        let id_to_tgt_token: HashMap<usize, String> = meta
            .tgt_token_to_id
            .iter()
            .map(|(k, &v)| (v, k.clone()))
            .collect();

        Ok(Self {
            phoneme_to_id,
            phoneme_to_viseme: meta.phoneme_to_viseme,
            viseme_aperture: meta.viseme_aperture_target,
            english_lexicon: meta.english_dub_lexicon,
            src_token_to_id: meta.src_token_to_id,
            id_to_src_token,
            id_to_tgt_token,
            emotion_tags: meta.emotion_tags,
        })
    }

    pub fn decode_japanese_tokens(&self, token_ids: &[usize]) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush = |buf: &mut Vec<u8>, acc: &mut String| {
            if !buf.is_empty() {
                acc.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &idx in token_ids {
            let Some(tok) = self.id_to_src_token.get(&idx) else {
                continue;
            };
            if matches!(tok.as_str(), "<pad>" | "<bos>" | "<unk>" | "<sep>") {
                continue;
            }
            if tok == "<eos>" {
                break;
            }
            if let Some(inner) = tok.strip_prefix("<byte:").and_then(|s| s.strip_suffix('>')) {
                if let Ok(b) = inner.parse::<u8>() {
                    byte_buf.push(b);
                }
            } else if tok.starts_with('<') && tok.ends_with('>') {
                continue;
            } else {
                flush(&mut byte_buf, &mut out);
                out.push_str(tok);
            }
        }
        flush(&mut byte_buf, &mut out);
        out.trim().to_string()
    }

    fn encode_ja_chars_or_bytes(&self, text: &str, max_tokens: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for ch in text.chars() {
            if out.len() >= max_tokens {
                break;
            }
            let s = ch.to_string();
            if let Some(&tid) = self.src_token_to_id.get(&s) {
                out.push(tid);
            } else {
                let mut b_arr = [0u8; 4];
                for &b in ch.encode_utf8(&mut b_arr).as_bytes() {
                    if out.len() >= max_tokens {
                        break;
                    }
                    if let Some(&btid) = self.src_token_to_id.get(&format!("<byte:{}>", b)) {
                        out.push(btid);
                    }
                }
            }
        }
        out
    }

    pub fn encode_japanese_source(
        &self,
        ja_text: &str,
        syllable_budget: usize,
        style: &str,
        emotion: &str,
        scene_context: &str,
        max_len: usize,
    ) -> Vec<usize> {
        let syl_c = syllable_budget.clamp(1, 64);
        let style_key = format!("<style:{}>", style);
        let style_id = *self
            .src_token_to_id
            .get(&style_key)
            .or_else(|| self.src_token_to_id.get("<style:natural_hinglish>"))
            .unwrap_or(&1);
        let emo_key = format!("<emo:{}>", emotion);
        let emo_id = *self
            .src_token_to_id
            .get(&emo_key)
            .or_else(|| self.src_token_to_id.get("<emo:neutral>"))
            .unwrap_or(&1);
        let syl_id = *self
            .src_token_to_id
            .get(&format!("<syl:{}>", syl_c))
            .unwrap_or(&1);

        let mut ids = vec![1usize, style_id, emo_id, syl_id];
        let ctx_trim = scene_context.trim();
        if !ctx_trim.is_empty() {
            let tail: String = ctx_trim
                .chars()
                .rev()
                .take(48)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            ids.extend(self.encode_ja_chars_or_bytes(&tail, 48));
            if let Some(&sep_id) = self.src_token_to_id.get("<sep>") {
                ids.push(sep_id);
            }
        }
        let rem = max_len.saturating_sub(ids.len() + 1);
        ids.extend(self.encode_ja_chars_or_bytes(ja_text.trim(), rem));
        ids.push(2usize); // <eos>
        ids
    }

    pub fn decode_hinglish_tokens(&self, token_ids: &[usize]) -> String {
        let mut out_parts: Vec<String> = Vec::new();
        let mut byte_buf: Vec<u8> = Vec::new();
        let flush = |buf: &mut Vec<u8>, parts: &mut Vec<String>| {
            if !buf.is_empty() {
                parts.push(String::from_utf8_lossy(buf).to_string());
                buf.clear();
            }
        };

        for &idx in token_ids {
            let Some(tok) = self.id_to_tgt_token.get(&idx) else {
                continue;
            };
            if matches!(tok.as_str(), "<pad>" | "<bos>") {
                continue;
            }
            if tok == "<eos>" {
                break;
            }
            if let Some(inner) = tok.strip_prefix("<byte:").and_then(|s| s.strip_suffix('>')) {
                if let Ok(b) = inner.parse::<u8>() {
                    byte_buf.push(b);
                }
            } else if let Some(word) = tok.strip_prefix('▁') {
                flush(&mut byte_buf, &mut out_parts);
                if let Some(last) = out_parts.last() {
                    if !last.ends_with(' ') {
                        out_parts.push(" ".to_string());
                    }
                }
                out_parts.push(word.to_string());
            } else if !tok.starts_with('<') {
                flush(&mut byte_buf, &mut out_parts);
                out_parts.push(tok.clone());
            }
        }
        flush(&mut byte_buf, &mut out_parts);
        out_parts
            .join("")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn is_vowel(ph: &str) -> bool {
        matches!(
            ph,
            "ə" | "aː" | "ɪ" | "iː" | "ʊ" | "uː" | "eː" | "ɛ" | "æ" | "oː" | "ɔː" | "aɪ" | "aʊ"
        )
    }

    fn roman_or_english_g2p(&self, word: &str) -> Vec<String> {
        let w = word.to_lowercase();
        if let Some(lex) = self.english_lexicon.get(&w) {
            return lex.clone();
        }
        let digraphs: &[(&str, &[&str])] = &[
            ("tion", &["ʃ", "ə", "n"]),
            ("chh", &["tʃʰ"]),
            ("sh", &["ʃ"]),
            ("ch", &["tʃ"]),
            ("kh", &["kʰ"]),
            ("gh", &["ɡʰ"]),
            ("jh", &["dʒʰ"]),
            ("ph", &["pʰ"]),
            ("bh", &["bʰ"]),
            ("th", &["t̪ʰ"]),
            ("dh", &["d̪ʰ"]),
            ("ng", &["ŋ"]),
            ("ck", &["k"]),
            ("aa", &["aː"]),
            ("ee", &["iː"]),
            ("oo", &["uː"]),
            ("ai", &["aɪ"]),
            ("ay", &["eː"]),
            ("au", &["aʊ"]),
            ("ou", &["aʊ"]),
            ("ow", &["aʊ"]),
        ];

        let mut out = Vec::new();
        let bytes = w.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let rem = &w[i..];
            let mut matched = false;
            for &(pat, repl) in digraphs {
                if rem.starts_with(pat) {
                    for &p in repl {
                        out.push(p.to_string());
                    }
                    i += pat.len();
                    matched = true;
                    break;
                }
            }
            if !matched {
                let ch = bytes[i] as char;
                let single: Option<&str> = match ch {
                    'a' => Some("ə"),
                    'b' => Some("b"),
                    'c' => Some("k"),
                    'd' => Some("d̪"),
                    'e' => Some("eː"),
                    'f' => Some("f"),
                    'g' => Some("ɡ"),
                    'h' => Some("h"),
                    'i' => Some("ɪ"),
                    'j' => Some("dʒ"),
                    'k' => Some("k"),
                    'l' => Some("l"),
                    'm' => Some("m"),
                    'n' => Some("n"),
                    'o' => Some("oː"),
                    'p' => Some("p"),
                    'q' => Some("k"),
                    'r' => Some("r"),
                    's' => Some("s"),
                    't' => Some("t̪"),
                    'u' => Some("ʊ"),
                    'v' => Some("v"),
                    'w' => Some("w"),
                    'y' => Some("j"),
                    'z' => Some("z"),
                    _ => None,
                };
                if let Some(p) = single {
                    out.push(p.to_string());
                } else if ch == 'x' {
                    out.push("k".to_string());
                    out.push("s".to_string());
                }
                i += 1;
            }
        }
        out
    }

    fn devanagari_g2p(word: &str) -> Vec<String> {
        #[derive(Clone)]
        enum Unit {
            Cons(&'static str),
            Vowel(&'static str),
            Matra(&'static str),
            Halant,
            Nasal,
            InherentSchwa,
        }

        let mut units = Vec::new();
        for ch in word.chars() {
            let u = match ch {
                'अ' => Some(Unit::Vowel("ə")),
                'आ' => Some(Unit::Vowel("aː")),
                'इ' => Some(Unit::Vowel("ɪ")),
                'ई' => Some(Unit::Vowel("iː")),
                'उ' => Some(Unit::Vowel("ʊ")),
                'ऊ' => Some(Unit::Vowel("uː")),
                'ए' => Some(Unit::Vowel("eː")),
                'ऐ' => Some(Unit::Vowel("aɪ")),
                'ओ' => Some(Unit::Vowel("oː")),
                'औ' => Some(Unit::Vowel("aʊ")),
                'ा' => Some(Unit::Matra("aː")),
                'ि' => Some(Unit::Matra("ɪ")),
                'ी' => Some(Unit::Matra("iː")),
                'ु' => Some(Unit::Matra("ʊ")),
                'ू' => Some(Unit::Matra("uː")),
                'े' => Some(Unit::Matra("eː")),
                'ै' => Some(Unit::Matra("aɪ")),
                'ो' => Some(Unit::Matra("oː")),
                'ौ' => Some(Unit::Matra("aʊ")),
                '्' => Some(Unit::Halant),
                'ं' | 'ँ' => Some(Unit::Nasal),
                'क' => Some(Unit::Cons("k")),
                'ख' => Some(Unit::Cons("kʰ")),
                'ग' => Some(Unit::Cons("ɡ")),
                'घ' => Some(Unit::Cons("ɡʰ")),
                'च' => Some(Unit::Cons("tʃ")),
                'छ' => Some(Unit::Cons("tʃʰ")),
                'ज' => Some(Unit::Cons("dʒ")),
                'झ' => Some(Unit::Cons("dʒʰ")),
                'ट' => Some(Unit::Cons("ʈ")),
                'ठ' => Some(Unit::Cons("ʈʰ")),
                'ड' => Some(Unit::Cons("ɖ")),
                'ढ' => Some(Unit::Cons("ɖʰ")),
                'ण' => Some(Unit::Cons("ɳ")),
                'त' => Some(Unit::Cons("t̪")),
                'थ' => Some(Unit::Cons("t̪ʰ")),
                'द' => Some(Unit::Cons("d̪")),
                'ध' => Some(Unit::Cons("d̪ʰ")),
                'न' => Some(Unit::Cons("n")),
                'प' => Some(Unit::Cons("p")),
                'फ' => Some(Unit::Cons("pʰ")),
                'ब' => Some(Unit::Cons("b")),
                'भ' => Some(Unit::Cons("bʰ")),
                'म' => Some(Unit::Cons("m")),
                'य' => Some(Unit::Cons("j")),
                'र' => Some(Unit::Cons("r")),
                'ल' => Some(Unit::Cons("l")),
                'व' => Some(Unit::Cons("v")),
                'श' | 'ष' => Some(Unit::Cons("ʃ")),
                'स' => Some(Unit::Cons("s")),
                'ह' => Some(Unit::Cons("h")),
                _ => None,
            };
            if let Some(item) = u {
                units.push(item);
            }
        }

        let mut expanded = Vec::new();
        let mut i = 0;
        let mut cons_count = 0usize;
        while i < units.len() {
            match units[i] {
                Unit::Cons(c) => {
                    cons_count += 1;
                    expanded.push(Unit::Cons(c));
                    if i + 1 < units.len() {
                        match units[i + 1] {
                            Unit::Matra(v) => {
                                expanded.push(Unit::Vowel(v));
                                i += 2;
                                continue;
                            }
                            Unit::Halant => {
                                i += 2;
                                continue;
                            }
                            _ => {}
                        }
                    }
                    expanded.push(Unit::InherentSchwa);
                    i += 1;
                }
                ref other => {
                    expanded.push(other.clone());
                    i += 1;
                }
            }
        }

        // Authentic Hindi word-final schwa deletion!
        if cons_count >= 2 {
            if let Some(Unit::InherentSchwa) = expanded.last() {
                expanded.pop();
            }
        }

        let mut out = Vec::new();
        for idx in 0..expanded.len() {
            match expanded[idx] {
                Unit::Cons(c) => out.push(c.to_string()),
                Unit::Vowel(v) | Unit::Matra(v) => out.push(v.to_string()),
                Unit::Nasal => out.push("◌̃".to_string()),
                Unit::InherentSchwa => {
                    let prev_vc = idx >= 2
                        && matches!(expanded[idx - 1], Unit::Cons(_))
                        && matches!(expanded[idx - 2], Unit::Vowel(_) | Unit::InherentSchwa);
                    let next_cv = idx + 2 < expanded.len()
                        && matches!(expanded[idx + 1], Unit::Cons(_))
                        && matches!(expanded[idx + 2], Unit::Vowel(_));
                    if !(prev_vc && next_cv) {
                        out.push("ə".to_string());
                    }
                }
                Unit::Halant => {}
            }
        }
        out
    }

    pub fn text_to_phonemes(&self, text: &str) -> PhonemeVisemeSeq {
        let mut phonemes = vec!["<bos>".to_string()];
        let is_excl = text.contains('!');
        let mut current_word = String::new();
        let mut current_is_deva = false;
        let mut had_word = false;

        let flush_word = |word: &mut String,
                              is_deva: bool,
                              had: &mut bool,
                              ph_out: &mut Vec<String>,
                              tok: &HinglishRustTokenizer| {
            if word.is_empty() {
                return;
            }
            if *had && !matches!(ph_out.last().map(|s| s.as_str()), Some("<bos>" | "<pause>" | "<sp>")) {
                ph_out.push("<sp>".to_string());
            }
            *had = true;
            let w_ph = if is_deva {
                Self::devanagari_g2p(word)
            } else {
                tok.roman_or_english_g2p(word)
            };
            ph_out.extend(w_ph);
            word.clear();
        };

        for ch in text.chars() {
            let is_deva = ('\u{0900}'..='\u{097F}').contains(&ch);
            let is_latin = ch.is_ascii_alphabetic() || ch == '\'';
            if is_deva || is_latin {
                if !current_word.is_empty() && current_is_deva != is_deva {
                    flush_word(&mut current_word, current_is_deva, &mut had_word, &mut phonemes, self);
                }
                current_is_deva = is_deva;
                current_word.push(ch);
            } else {
                flush_word(&mut current_word, current_is_deva, &mut had_word, &mut phonemes, self);
                if ch == '!' {
                    phonemes.push("<excl>".to_string());
                } else if matches!(ch, '.' | ',' | ';' | ':' | '?' | '।') {
                    phonemes.push("<pause>".to_string());
                }
            }
        }
        flush_word(&mut current_word, current_is_deva, &mut had_word, &mut phonemes, self);
        phonemes.push("<eos>".to_string());

        let mut phoneme_ids = Vec::with_capacity(phonemes.len());
        let mut viseme_ids = Vec::with_capacity(phonemes.len());
        let mut aperture_targets = Vec::with_capacity(phonemes.len());
        let mut syllable_count = 0usize;

        for p in &phonemes {
            if Self::is_vowel(p) {
                syllable_count += 1;
            }
            let pid = *self.phoneme_to_id.get(p).unwrap_or(&0);
            let mut vid = *self.phoneme_to_viseme.get(p).unwrap_or(&0);
            if is_excl && vid == 8 {
                vid = 9;
            }
            let ap = *self.viseme_aperture.get(vid).unwrap_or(&0.0);
            phoneme_ids.push(pid);
            viseme_ids.push(vid);
            aperture_targets.push(ap);
        }

        PhonemeVisemeSeq {
            phonemes,
            phoneme_ids,
            viseme_ids,
            aperture_targets,
            syllable_count: syllable_count.max(1),
        }
    }
}
