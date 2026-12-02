"""Hausa text normalizer and Grapheme-to-Phoneme (G2P) front-end."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Mapping, Optional

from .vocab import PhonemeToken, encode_tokens, parse_token_string

CONSONANT_DIGRAPHS = (
    "ƙw", "kw", "gw", "ƙy", "ky", "gy", "ts", "sh", "fy", "ʼy",
)

DIACRITIC_VOWEL_MAP: dict[str, tuple[str, str]] = {
    "a": ("a", "NONE"),
    "á": ("a", "H"),
    "à": ("a", "L"),
    "â": ("a", "HL"),
    "ā": ("a:", "H"),
    "e": ("e", "NONE"),
    "é": ("e", "H"),
    "è": ("e", "L"),
    "ê": ("e", "HL"),
    "ē": ("e:", "H"),
    "i": ("i", "NONE"),
    "í": ("i", "H"),
    "ì": ("i", "L"),
    "î": ("i", "HL"),
    "ī": ("i:", "H"),
    "o": ("o", "NONE"),
    "ó": ("o", "H"),
    "ò": ("o", "L"),
    "ô": ("o", "HL"),
    "ō": ("o:", "H"),
    "u": ("u", "NONE"),
    "ú": ("u", "H"),
    "ù": ("u", "L"),
    "û": ("u", "HL"),
    "ū": ("u:", "H"),
}


def _lex(spec: str) -> list[PhonemeToken]:
    return parse_token_string(spec)


# Expanded core Hausa tone + vowel-length lexicon covering high-frequency
# pronouns, aspect markers, greetings, prepositions, verbs, and nouns.
DEFAULT_HAUSA_LEXICON: dict[str, list[PhonemeToken]] = {
    # Pronouns & TAM markers
    "ina": _lex("i@H n a:@L"),
    "kana": _lex("k a@H n a:@L"),
    "kina": _lex("k i@H n a:@L"),
    "yana": _lex("y a@H n a:@L"),
    "tana": _lex("t a@H n a:@L"),
    "muna": _lex("m u@H n a:@L"),
    "kuna": _lex("k u@H n a:@L"),
    "suna": _lex("s u@H n a:@L"),
    "na": _lex("n a:@H"),
    "ka": _lex("k a:@H"),
    "ya": _lex("y a:@H"),
    "ta": _lex("t a:@H"),
    "mun": _lex("m u@H n"),
    "sun": _lex("s u@H n"),
    "za": _lex("z a:@H"),
    "ni": _lex("n i:@H"),
    "kai": _lex("k ai@HL"),
    "ke": _lex("k e:@H"),
    "shi": _lex("sh i:@H"),
    "ita": _lex("i@L t a@H"),
    "mu": _lex("m u:@H"),
    "ku": _lex("k u:@H"),
    "su": _lex("s u:@H"),
    # Greetings & discourse
    "sannu": _lex("s a@H n n u@L"),
    "barka": _lex("b a@H r k a@L"),
    "lafiya": _lex("l a:@H f i@H y a:@L"),
    "nagode": _lex("n a:@H g o:@L d e:@L"),
    "madalla": _lex("m a:@H d a@L l l a:@H"),
    "kwana": _lex("kw a:@H n a:@H"),
    "yaya": _lex("y a:@H y a:@L"),
    "allah": _lex("ʔ a@H l l a@L h"),
    # Function words & connectors
    "da": _lex("d a@H"),
    "ne": _lex("n e:@L"),
    "ce": _lex("c e:@L"),
    "kuma": _lex("k u@H m a@H"),
    "amma": _lex("ʔ a@L m m a:@H"),
    "saboda": _lex("s a@H b o:@H d a@L"),
    "cikin": _lex("c i@H k i@H n"),
    "bayan": _lex("b a:@H y a@H n"),
    "kafin": _lex("k a:@L f i@H n"),
    "don": _lex("d o@H n"),
    "ko": _lex("k o:@H"),
    "sai": _lex("s ai@H"),
    "har": _lex("h a@H r"),
    "tun": _lex("t u@H n"),
    "ba": _lex("b a:@H"),
    "nan": _lex("n a@HL n"),
    "can": _lex("c a@HL n"),
    # Common verbs
    "tafi": _lex("t a@L f i@H"),
    "zo": _lex("z o:@H"),
    "yi": _lex("y i@H"),
    "ci": _lex("c i@H"),
    "sha": _lex("sh a:@H"),
    "gani": _lex("g a@L n i:@H"),
    "ji": _lex("j i@H"),
    "sani": _lex("s a@H n i:@L"),
    "so": _lex("s o:@H"),
    "kama": _lex("k a:@H m a:@L"),
    # Common nouns
    "gida": _lex("g i@H d a:@H"),
    "ɗaki": _lex("ɗ a:@H k i@L"),
    "ƙasa": _lex("ƙ a@H s a:@H"),
    "ruwa": _lex("r u@H w a:@H"),
    "gari": _lex("g a@L r i:@H"),
    "mutum": _lex("m u@L t u@HL m"),
    "mutane": _lex("m u@L t a:@H n e:@H"),
    "yaro": _lex("y a:@H r o:@L"),
    "yarinya": _lex("y a:@H r i@L n y a:@L"),
    "uba": _lex("ʔ u@L b a:@H"),
    "uwa": _lex("ʔ u@H w a:@H"),
    "aiki": _lex("ʔ ai@H k i:@L"),
    "karatu": _lex("k a@L r a:@H t u:@H"),
    "makaranta": _lex("m a@H k a@H r a@H n t a:@H"),
    "kasuwa": _lex("k a:@H s u@L w a:@H"),
    "mota": _lex("m o:@H t a:@L"),
    "hanya": _lex("h a@H n y a:@L"),
    "lokaci": _lex("l o:@H k a@L c i:@H"),
    "rana": _lex("r a:@H n a:@H"),
    "dare": _lex("d a@H r e:@H"),
    "yau": _lex("y au@HL"),
    "gobe": _lex("g o:@L b e@H"),
    "jiya": _lex("j i@H y a@L"),
    "abinci": _lex("ʔ a@L b i@H n c i:@H"),
    "kuɗi": _lex("k u@L ɗ i:@H"),
    "magana": _lex("m a@L g a@H n a:@L"),
    "hannu": _lex("h a@H n n u:@H"),
    "ƙafa": _lex("ƙ a@L f a:@H"),
    "ido": _lex("ʔ i@H d o:@L"),
    "baki": _lex("b a:@L k i:@H"),
    "zuciya": _lex("z u:@H c i@H y a:@L"),
    "ƴaƴa": _lex("ʼy a:@H ʼy a:@H"),
}


def normalize_hausa_text(text: str) -> str:
    """Normalize Unicode, apostrophes, and hooked-y variants in Hausa text."""
    text = unicodedata.normalize("NFC", text).strip().lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = text.replace("ƴ", "ʼy").replace("'y", "ʼy")
    return re.sub(r"\s+", " ", text)


class HausaTextFrontend:
    """Rule + Lexicon Hausa text normalizer and G2P front-end."""

    def __init__(
        self,
        lexicon: Optional[Mapping[str, list[PhonemeToken]]] = None,
    ) -> None:
        self.lexicon = dict(DEFAULT_HAUSA_LEXICON)
        if lexicon:
            self.lexicon.update(lexicon)

    @classmethod
    def from_json(cls, path: str | Path) -> "HausaTextFrontend":
        """Load an external JSON mapping `{word: 'phoneme@TONE ...'}`."""
        raw: dict[str, str] = json.loads(Path(path).read_text(encoding="utf-8"))
        loaded = {normalize_hausa_text(k): parse_token_string(v) for k, v in raw.items()}
        return cls(lexicon=loaded)

    def word_to_tokens(self, word: str, lang: str = "HA") -> list[PhonemeToken]:
        """Convert a single normalized word into PhonemeToken items."""
        if word in self.lexicon and lang == "HA":
            return self.lexicon[word]

        tokens: list[PhonemeToken] = []
        i = 0
        n = len(word)
        while i < n:
            if word[i] in {",", ".", "?", "!"}:
                tokens.append(PhonemeToken(word[i], "NONE", "NONE"))
                i += 1
                continue

            matched_digraph = False
            for dg in CONSONANT_DIGRAPHS:
                if word.startswith(dg, i):
                    tokens.append(PhonemeToken(dg, "NONE", lang))
                    i += len(dg)
                    matched_digraph = True
                    break
            if matched_digraph:
                continue

            if i + 1 < n:
                pair = word[i : i + 2]
                if pair in {"ai", "au"}:
                    tokens.append(PhonemeToken(pair, "NONE", lang))
                    i += 2
                    continue
                if pair in {"aa", "ee", "ii", "oo", "uu"}:
                    tokens.append(PhonemeToken(f"{pair[0]}:", "NONE", lang))
                    i += 2
                    continue

            ch = word[i]
            if ch in DIACRITIC_VOWEL_MAP:
                ph, tone = DIACRITIC_VOWEL_MAP[ch]
                tokens.append(PhonemeToken(ph, tone, lang))
                i += 1
                continue

            if ch == "'":
                tokens.append(PhonemeToken("ʔ", "NONE", lang))
                i += 1
                continue

            tokens.append(PhonemeToken(ch, "NONE", lang))
            i += 1

        return tokens

    def text_to_tokens(
        self, text: str, default_lang: str = "HA"
    ) -> list[PhonemeToken]:
        """Normalize and convert a sentence into a PhonemeToken list."""
        norm = normalize_hausa_text(text)
        raw_words = re.findall(r"[^\s,.?!]+|[,.?!]", norm)
        all_tokens: list[PhonemeToken] = []

        for idx, w in enumerate(raw_words):
            if idx > 0 and w not in {",", ".", "?", "!"}:
                all_tokens.append(PhonemeToken("<sp>", "NONE", "NONE"))
            all_tokens.extend(self.word_to_tokens(w, lang=default_lang))

        return all_tokens

    def encode_text(
        self, text: str, default_lang: str = "HA", add_eos: bool = True
    ) -> tuple[list[int], list[int], list[int]]:
        """Convert raw text directly into (phoneme_ids, tone_ids, lang_ids)."""
        tokens = self.text_to_tokens(text, default_lang=default_lang)
        return encode_tokens(tokens, add_eos=add_eos)
