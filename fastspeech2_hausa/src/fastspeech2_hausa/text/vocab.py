"""Hausa phoneme, tone, and language-ID vocabularies for FastSpeech 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>", "<sil>", "<sp>"]

HAUSA_CONSONANTS = [
    "b", "ɓ", "d", "ɗ", "t", "k", "g", "ƙ", "ʔ",
    "kw", "gw", "ƙw", "ky", "gy", "ƙy",
    "ts", "c", "j", "f", "fy", "s", "z", "sh", "h",
    "m", "n", "r", "ɾ", "l", "w", "y", "ʼy",
]

HAUSA_SHORT_VOWELS = ["a", "e", "i", "o", "u"]
HAUSA_LONG_VOWELS = ["a:", "e:", "i:", "o:", "u:"]
HAUSA_DIPHTHONGS = ["ai", "au"]
PUNCTUATION = [",", ".", "?", "!"]

PHONEME_VOCAB = (
    SPECIAL_TOKENS
    + HAUSA_CONSONANTS
    + HAUSA_SHORT_VOWELS
    + HAUSA_LONG_VOWELS
    + HAUSA_DIPHTHONGS
    + PUNCTUATION
)

PHONEME_TO_ID = {tok: idx for idx, tok in enumerate(PHONEME_VOCAB)}
ID_TO_PHONEME = {idx: tok for idx, tok in enumerate(PHONEME_VOCAB)}

TONE_VOCAB = ["NONE", "H", "L", "HL"]
TONE_TO_ID = {tok: idx for idx, tok in enumerate(TONE_VOCAB)}
ID_TO_TONE = {idx: tok for idx, tok in enumerate(TONE_VOCAB)}

LANG_VOCAB = ["NONE", "HA", "EN"]
LANG_TO_ID = {tok: idx for idx, tok in enumerate(LANG_VOCAB)}
ID_TO_LANG = {idx: tok for idx, tok in enumerate(LANG_VOCAB)}


@dataclass(frozen=True)
class PhonemeToken:
    """A single phoneme token paired with its lexical tone and language ID."""

    phoneme: str
    tone: str = "NONE"
    lang: str = "HA"


def parse_token_string(spec: str) -> list[PhonemeToken]:
    """Parse space-separated `phoneme@TONE#LANG` tokens."""
    tokens: list[PhonemeToken] = []
    for raw in spec.strip().split():
        lang = "HA"
        if "#" in raw:
            raw, lang = raw.split("#", 1)
        tone = "NONE"
        if "@" in raw:
            phoneme, tone = raw.split("@", 1)
        else:
            phoneme = raw
        if phoneme in SPECIAL_TOKENS or phoneme in PUNCTUATION:
            tone = "NONE"
            if phoneme in SPECIAL_TOKENS:
                lang = "NONE"
        tokens.append(PhonemeToken(phoneme=phoneme, tone=tone, lang=lang))
    return tokens


def encode_tokens(
    tokens: Sequence[PhonemeToken] | str,
    add_eos: bool = True,
) -> tuple[list[int], list[int], list[int]]:
    """Encode PhonemeToken sequence (or spec string) into (phoneme_ids, tone_ids, lang_ids)."""
    if isinstance(tokens, str):
        tokens = parse_token_string(tokens)

    unk_id = PHONEME_TO_ID["<unk>"]
    p_ids: list[int] = []
    t_ids: list[int] = []
    l_ids: list[int] = []

    for tok in tokens:
        p_ids.append(PHONEME_TO_ID.get(tok.phoneme, unk_id))
        t_ids.append(TONE_TO_ID.get(tok.tone, TONE_TO_ID["NONE"]))
        l_ids.append(LANG_TO_ID.get(tok.lang, LANG_TO_ID["NONE"]))

    if add_eos:
        p_ids.append(PHONEME_TO_ID["<eos>"])
        t_ids.append(TONE_TO_ID["NONE"])
        l_ids.append(LANG_TO_ID["NONE"])

    return p_ids, t_ids, l_ids


def is_vowel(phoneme: str) -> bool:
    """Return True if the phoneme is a Hausa vowel or diphthong."""
    return (
        phoneme in HAUSA_SHORT_VOWELS
        or phoneme in HAUSA_LONG_VOWELS
        or phoneme in HAUSA_DIPHTHONGS
    )


def vocab_summary() -> dict[str, int]:
    """Return sizes of the phoneme, tone, and language vocabularies."""
    return {
        "phoneme_vocab_size": len(PHONEME_VOCAB),
        "tone_vocab_size": len(TONE_VOCAB),
        "lang_vocab_size": len(LANG_VOCAB),
    }
