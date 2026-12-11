"""Step 2: Clean OCR text using strictly the 5 required methods:
1. Whitespace
2. Header & Footer
3. Page Number
4. Duplicate Text
5. Text Normalization
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata
from typing import Dict, List, Set, Tuple

from src.step1_ocr import PageOCRRecord


@dataclass
class CleanedPageRecord:
    page_number: int
    raw_text: str
    cleaned_text: str

    @property
    def raw_chars(self) -> int:
        return len(self.raw_text)

    @property
    def cleaned_chars(self) -> int:
        return len(self.cleaned_text)


@dataclass
class CleaningReport:
    pages: List[CleanedPageRecord]
    total_raw_chars: int
    total_cleaned_chars: int
    chars_removed_by_step: Dict[str, int]
    detected_headers_footers: List[str]


_PAGE_NUM_PATTERNS = [
    re.compile(r"^\s*page\s+\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-—–]?\s*\d+\s*[-—–]?\s*$"),
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
    re.compile(r"^\s*p\.?\s*\d+\s*$", re.IGNORECASE),
]

_INLINE_PAGE_NUM_SUFFIX = re.compile(
    r"(?:\s+Page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\s+[-—–]\s*\d+\s*[-—–]|\s+\d+\s*/\s*\d+)\s*$",
    re.IGNORECASE,
)


def clean_whitespace(text: str) -> str:
    """1. Whitespace: collapse horizontal whitespace runs and excessive blank lines."""
    lines = []
    for line in text.splitlines():
        collapsed = re.sub(r"[ \t\f\v]+", " ", line).strip()
        lines.append(collapsed)
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _detect_repeated_headers_footers(pages_lines: List[List[str]]) -> Set[str]:
    """Identify header/footer lines repeated across >= 40% of pages near top or bottom."""
    if len(pages_lines) < 2:
        return set()

    boundary_counts: Counter[str] = Counter()
    for lines in pages_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            continue
        candidates = set(non_empty[:2] + non_empty[-2:])
        for cand in candidates:
            # Strip trailing page number before checking cross-page repetition
            normalized_cand = _INLINE_PAGE_NUM_SUFFIX.sub("", cand).strip()
            if len(normalized_cand) >= 8:
                boundary_counts[normalized_cand] += 1

    threshold = max(2, int(len(pages_lines) * 0.4))
    return {line for line, count in boundary_counts.items() if count >= threshold}


def remove_header_and_footer(text: str, repeated_lines: Set[str]) -> str:
    """2. Header & Footer: remove repeated top/bottom header and footer lines."""
    if not repeated_lines:
        return text

    kept: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        stripped_no_pg = _INLINE_PAGE_NUM_SUFFIX.sub("", stripped).strip()
        if stripped in repeated_lines or stripped_no_pg in repeated_lines:
            continue
        # Handle OCR merging header + trailing "Page X of Y" on the same line
        removed_prefix = False
        for hdr in repeated_lines:
            if stripped.startswith(hdr) and (
                len(stripped) == len(hdr) or _INLINE_PAGE_NUM_SUFFIX.search(stripped[len(hdr):])
            ):
                removed_prefix = True
                break
        if not removed_prefix:
            kept.append(line)
    return "\n".join(kept)


def remove_page_numbers(text: str) -> str:
    """3. Page Number: strip standalone page numbers and inline 'Page X of Y' suffixes."""
    kept: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if any(pat.match(stripped) for pat in _PAGE_NUM_PATTERNS):
            continue
        cleaned_line = _INLINE_PAGE_NUM_SUFFIX.sub("", stripped).strip()
        kept.append(cleaned_line)
    return "\n".join(kept)


def remove_duplicate_text(text: str) -> str:
    """4. Duplicate Text: remove consecutive duplicate lines and duplicate paragraphs."""
    # First remove consecutive duplicate lines
    dedup_lines: List[str] = []
    prev_norm = None
    for line in text.splitlines():
        norm = re.sub(r"\s+", " ", line).strip().lower()
        if norm and norm == prev_norm:
            continue
        dedup_lines.append(line)
        if norm:
            prev_norm = norm

    # Next remove duplicate non-trivial paragraphs/blocks within the page
    blocks = re.split(r"\n\s*\n", "\n".join(dedup_lines))
    seen_blocks: Set[str] = set()
    unique_blocks: List[str] = []
    for block in blocks:
        norm_block = re.sub(r"\s+", " ", block).strip().lower()
        if not norm_block:
            continue
        if norm_block in seen_blocks:
            continue
        seen_blocks.add(norm_block)
        unique_blocks.append(block.strip())

    return "\n\n".join(unique_blocks)


def normalize_text(text: str) -> str:
    """5. Text Normalization: NFKC Unicode, de-hyphenate line wraps, standardize punctuation."""
    text = unicodedata.normalize("NFKC", text)
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u2022": "-",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Preserve compound hyphens wrapped across lines (e.g., "primary-\nstandby" -> "primary-standby")
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1-\2", text)
    # Normalize common OCR letter/digit confusion (e.g., "Tier-O" -> "Tier-0")
    text = re.sub(r"\bTier-[Oo]\b", "Tier-0", text)
    # Collapse single intra-paragraph line breaks into spaces while keeping true paragraph breaks
    paragraphs = re.split(r"\n\s*\n", text)
    raw_blocks = [re.sub(r"\s*\n\s*", " ", p).strip() for p in paragraphs if p.strip()]
    # Rejoin blocks accidentally split mid-sentence by OCR blank lines
    normalized_paragraphs: List[str] = []
    for blk in raw_blocks:
        if normalized_paragraphs and not re.search(r'[.!?:"\']$', normalized_paragraphs[-1]):
            normalized_paragraphs[-1] = f"{normalized_paragraphs[-1]} {blk}".strip()
        else:
            normalized_paragraphs.append(blk)
    return "\n\n".join(normalized_paragraphs)


def clean_pages(records: List[PageOCRRecord]) -> CleaningReport:
    """Apply strictly the 5 required cleaning steps across all extracted OCR pages."""
    # Pre-strip whitespace & page numbers when detecting repeated header/footer templates
    prepped_lines = [
        remove_page_numbers(clean_whitespace(rec.raw_text)).splitlines()
        for rec in records
    ]
    repeated_hf = _detect_repeated_headers_footers(prepped_lines)

    deltas: Dict[str, int] = {
        "whitespace": 0,
        "header_and_footer": 0,
        "page_number": 0,
        "duplicate_text": 0,
        "text_normalization": 0,
    }

    cleaned_records: List[CleanedPageRecord] = []
    total_raw = 0
    total_cleaned = 0

    for rec in records:
        total_raw += len(rec.raw_text)
        t0 = rec.raw_text

        t1 = clean_whitespace(t0)
        deltas["whitespace"] += len(t0) - len(t1)

        t2 = remove_page_numbers(t1)
        deltas["page_number"] += len(t1) - len(t2)

        t3 = remove_header_and_footer(t2, repeated_hf)
        deltas["header_and_footer"] += len(t2) - len(t3)

        t4 = remove_duplicate_text(t3)
        deltas["duplicate_text"] += len(t3) - len(t4)

        t5 = normalize_text(t4)
        deltas["text_normalization"] += len(t4) - len(t5)

        total_cleaned += len(t5)
        cleaned_records.append(
            CleanedPageRecord(
                page_number=rec.page_number,
                raw_text=rec.raw_text,
                cleaned_text=t5,
            )
        )

    return CleaningReport(
        pages=cleaned_records,
        total_raw_chars=total_raw,
        total_cleaned_chars=total_cleaned,
        chars_removed_by_step=deltas,
        detected_headers_footers=sorted(repeated_hf),
    )
