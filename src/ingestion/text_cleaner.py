from __future__ import annotations

import re
import unicodedata


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}
_ZERO_WIDTH_CHARACTERS = "\u200b\u200c\u200d\u2060\ufeff"
_COMMON_COMPOUND_RE = re.compile(
    r"\b(high|low|small|large|multi|non|real|full|short|long)"
    r"(frequency|speed|scale|dimensional|stationary|time|band|range)\b",
    re.IGNORECASE,
)
_JOINED_AND_RE = re.compile(r"\b([A-Za-z]{7,}s)and\b")


def clean_extracted_text(text: str) -> tuple[str, dict]:
    """Normalize PDF text conservatively and report what was changed."""
    raw_text = text or ""
    ligature_count = sum(raw_text.count(char) for char in _LIGATURES)
    soft_hyphen_count = raw_text.count("\u00ad")
    replacement_char_count = raw_text.count("\ufffd")

    cleaned = raw_text.translate(str.maketrans(_LIGATURES))
    cleaned = unicodedata.normalize("NFKC", cleaned)
    cleaned = cleaned.replace("\u00ad", "")
    cleaned = cleaned.replace("\ufffd", "")
    cleaned = cleaned.replace("\u00a0", " ")
    cleaned = cleaned.translate({ord(char): None for char in _ZERO_WIDTH_CHARACTERS})
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    control_char_count = 0
    filtered: list[str] = []
    for char in cleaned:
        if unicodedata.category(char) == "Cc" and char not in "\n\t":
            control_char_count += 1
            continue
        filtered.append(char)
    cleaned = "".join(filtered)

    cleaned, joined_and_count = _JOINED_AND_RE.subn(r"\1 and", cleaned)
    cleaned, compound_hyphen_count = _COMMON_COMPOUND_RE.subn(
        lambda match: f"{match.group(1)}-{match.group(2)}",
        cleaned,
    )

    # Keep Markdown structure while removing extraction-only whitespace noise.
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n[ \t]+", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    warnings: list[str] = []
    if replacement_char_count:
        warnings.append(
            f"removed {replacement_char_count} Unicode replacement character(s); "
            "inspect the raw page because a formula glyph may have been lost"
        )
    if control_char_count:
        warnings.append(f"removed {control_char_count} control character(s)")
    if cleaned and len(cleaned) >= 100:
        readable = sum(char.isalnum() or char.isspace() for char in cleaned)
        if readable / len(cleaned) < 0.65:
            warnings.append("low readable-character ratio; OCR review may be needed")

    quality = {
        "raw_characters": len(raw_text),
        "cleaned_characters": len(cleaned),
        "ligatures_replaced": ligature_count,
        "soft_hyphens_removed": soft_hyphen_count,
        "control_characters_removed": control_char_count,
        "replacement_characters": replacement_char_count,
        "joined_words_repaired": joined_and_count,
        "compound_hyphens_repaired": compound_hyphen_count,
        "warnings": warnings,
    }
    return cleaned, quality
