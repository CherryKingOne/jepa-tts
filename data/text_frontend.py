"""Multilingual & Chinese-dialect text frontend routing text to unified phoneme/symbol tokens."""

import re
import unicodedata
from typing import Dict, List

from pypinyin import Style, pinyin

SPECIAL_TOKENS: Dict[str, int] = {
    "<PAD>": 0,
    "<BOS>": 1,
    "<EOS>": 2,
    "<SIL>": 3,
    "<PAUSE_SHORT>": 4,
    "<PAUSE_LONG>": 5,
    "<UNK>": 6,
    "<LANG_ZH>": 7,
    "<LANG_EN>": 8,
    "<LANG_JA>": 9,
    "<LANG_KO>": 10,
    "<LANG_YUE>": 11,
    "<LANG_WUU>": 12,
    "<LANG_NAN>": 13,
    "<LANG_SC>": 14,
}

LANG_TAG_MAP: Dict[str, str] = {
    "zh": "<LANG_ZH>",
    "en": "<LANG_EN>",
    "ja": "<LANG_JA>",
    "ko": "<LANG_KO>",
    "yue": "<LANG_YUE>",
    "wuu": "<LANG_WUU>",
    "nan": "<LANG_NAN>",
    "sc": "<LANG_SC>",
}

SHORT_PAUSE_CHARS = set(",，、;；:：")
LONG_PAUSE_CHARS = set(".。!！?？…")


def normalize_text(text: str) -> str:
    """Basic NFKC width normalization and whitespace cleanup."""
    text = unicodedata.normalize("NFKC", text or "").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def zh_to_tokens(text: str) -> List[str]:
    """Convert Mandarin text to initial + toned-final tokens with pause markers."""
    tokens: List[str] = []
    # Split keeping punctuation marks intact
    chunks = re.findall(r"[\u4e00-\u9fff]+|[a-zA-Z0-9]+|[^\w\s]", text)
    for chunk in chunks:
        if len(chunk) == 1 and chunk in SHORT_PAUSE_CHARS:
            tokens.append("<PAUSE_SHORT>")
        elif len(chunk) == 1 and chunk in LONG_PAUSE_CHARS:
            tokens.append("<PAUSE_LONG>")
        elif re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            initials = pinyin(chunk, style=Style.INITIALS, strict=False, errors="ignore")
            finals = pinyin(chunk, style=Style.FINALS_TONE3, strict=False, errors="ignore")
            for ini_list, fin_list in zip(initials, finals):
                ini = ini_list[0] if ini_list else ""
                fin = fin_list[0] if fin_list else ""
                if ini:
                    tokens.append(f"zh:{ini}")
                if fin:
                    tokens.append(f"zh:{fin}")
        elif re.fullmatch(r"[a-zA-Z0-9]+", chunk):
            for ch in chunk.lower():
                tokens.append(f"char:{ch}")
    return tokens


def char_or_fallback_tokens(text: str, lang: str) -> List[str]:
    """Lightweight character/syllable tokenizer with pause preservation for other languages/dialects.

    Can be upgraded per language with dedicated G2P (pyopenjtalk, g2pk, pycantonese, phonemizer).
    """
    tokens: List[str] = []
    for ch in text:
        if ch in SHORT_PAUSE_CHARS:
            tokens.append("<PAUSE_SHORT>")
        elif ch in LONG_PAUSE_CHARS:
            tokens.append("<PAUSE_LONG>")
        elif ch.isspace():
            tokens.append("<SIL>")
        else:
            tokens.append(f"{lang}:{ch.lower()}")
    return tokens


def text_to_tokens(text: str, language: str = "zh") -> List[str]:
    """Route normalized text to language-prefixed phoneme/character tokens."""
    norm = normalize_text(text)
    lang = (language or "zh").lower()
    lang_tag = LANG_TAG_MAP.get(lang, "<LANG_ZH>")

    if lang == "zh":
        body = zh_to_tokens(norm)
    else:
        body = char_or_fallback_tokens(norm, lang)

    return ["<BOS>", lang_tag, *body, "<EOS>"]


class TokenVocab:
    """Dynamic or fixed mapping from string tokens to integer IDs."""

    def __init__(self) -> None:
        self.token_to_id: Dict[str, int] = dict(SPECIAL_TOKENS)
        self.id_to_token: List[str] = [k for k, _ in sorted(SPECIAL_TOKENS.items(), key=lambda x: x[1])]

    def encode(self, tokens: List[str], add_new: bool = True) -> List[int]:
        """Convert token list to integer IDs."""
        ids: List[int] = []
        for tok in tokens:
            if tok not in self.token_to_id:
                if add_new:
                    idx = len(self.id_to_token)
                    self.token_to_id[tok] = idx
                    self.id_to_token.append(tok)
                else:
                    idx = SPECIAL_TOKENS["<UNK>"]
            else:
                idx = self.token_to_id[tok]
            ids.append(idx)
        return ids
