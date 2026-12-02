"""Hausa text processing, vocabulary, and G2P front-end."""

from .g2p import DEFAULT_HAUSA_LEXICON, HausaTextFrontend, normalize_hausa_text
from .vocab import (
    ID_TO_LANG,
    ID_TO_PHONEME,
    ID_TO_TONE,
    LANG_TO_ID,
    LANG_VOCAB,
    PHONEME_TO_ID,
    PHONEME_VOCAB,
    TONE_TO_ID,
    TONE_VOCAB,
    PhonemeToken,
    encode_tokens,
    is_vowel,
    parse_token_string,
    vocab_summary,
)

__all__ = [
    "DEFAULT_HAUSA_LEXICON",
    "HausaTextFrontend",
    "ID_TO_LANG",
    "ID_TO_PHONEME",
    "ID_TO_TONE",
    "LANG_TO_ID",
    "LANG_VOCAB",
    "PHONEME_TO_ID",
    "PHONEME_VOCAB",
    "PhonemeToken",
    "TONE_TO_ID",
    "TONE_VOCAB",
    "encode_tokens",
    "is_vowel",
    "normalize_hausa_text",
    "parse_token_string",
    "vocab_summary",
]
