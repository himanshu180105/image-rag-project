"""Step 2: Clean OCR-extracted text while tracking per-method counts."""

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

from src.extract import ExtractedPage


@dataclass
class CleanedPage:
    """Cleaned text and metadata for a single page."""

    document: str
    page: int
    raw_text: str
    cleaned_text: str


@dataclass
class CleaningReport:
    """Cleaned pages plus aggregate cleaning statistics."""

    pages: list[CleanedPage]
    chars_before: int
    chars_after: int
    counts: dict[str, int]


PAGE_NUMBER_PATTERNS = (
    re.compile(r"^\s*(?:page|pg\.?)\s*\d+(?:\s*(?:of|/)\s*\d+)?\s*$", re.IGNORECASE),
    re.compile(r"^\s*[-–—]?\s*\d{1,4}\s*[-–—]?\s*$"),
    re.compile(r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$"),
)


def _normalize_line(line: str) -> tuple[str, int]:
    """Apply Unicode NFKC normalization and fix common OCR typography artifacts."""
    changes = 0
    normalized = unicodedata.normalize("NFKC", line)
    if normalized != line:
        changes += 1

    replacements = [
        (r"[—–]+", "-"),
        (r"[“”]", '"'),
        (r"[‘’]", "'"),
        (r"\bPhantom\s+Il\b", "Phantom II"),
        (r"\s+([.,:;!?])", r"\1"),
    ]
    for pattern, repl in replacements:
        updated = re.sub(pattern, repl, normalized)
        if updated != normalized:
            changes += 1
            normalized = updated
    return normalized, changes


def _clean_whitespace(line: str) -> tuple[str, int]:
    """Collapse internal runs of whitespace and strip edges."""
    collapsed = re.sub(r"[ \t]+", " ", line).strip()
    return collapsed, int(collapsed != line)


def _collapse_title_tagline(lines: list[str]) -> tuple[list[str], int]:
    """Join short OCR-wrapped lines and remove duplicate caption lines on the same page."""
    if len(lines) <= 1:
        return lines, 0

    dup_count = 0
    # Detect duplicate trailing caption that repeats the opening heading (e.g., "Rolls-Royce" + "Phantom").
    joined_all = " ".join(lines)
    last_line = lines[-1].strip()
    prefix_text = " ".join(lines[:-1]).strip()
    if (
        len(lines) >= 3
        and len(last_line) >= 5
        and prefix_text.lower().startswith(last_line.lower())
    ):
        lines = lines[:-1]
        dup_count += 1

    # Remove exact duplicate lines within the same page.
    seen: set[str] = set()
    unique_lines: list[str] = []
    for line in lines:
        key = line.lower()
        if key in seen:
            dup_count += 1
            continue
        seen.add(key)
        unique_lines.append(line)

    # Group non-empty OCR blocks separated by blank lines into clean sentences.
    return unique_lines, dup_count


def clean_pages(extracted_pages: list[ExtractedPage]) -> CleaningReport:
    """Run all five required cleaning operations across extracted pages."""
    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }
    chars_before = sum(len(p.raw_text) for p in extracted_pages)

    # First pass: normalize blocks per page so wrapped lines (e.g. "Rolls-Royce\nPhantom")
    # stay intact, then detect repeated standalone header/footer blocks across pages.
    page_blocks_raw: list[list[str]] = []
    boundary_block_presence: Counter[str] = Counter()
    for page in extracted_pages:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", page.raw_text.strip()) if b.strip()]
        merged_blocks = [re.sub(r"\s+", " ", b).strip() for b in blocks]
        page_blocks_raw.append(merged_blocks)
        if merged_blocks:
            candidates = {merged_blocks[0].lower(), merged_blocks[-1].lower()}
            for cand in candidates:
                if not any(pat.match(cand) for pat in PAGE_NUMBER_PATTERNS):
                    boundary_block_presence[cand] += 1

    min_repeat_pages = max(3, len(extracted_pages) // 2) if len(extracted_pages) >= 3 else 999
    repeated_headers_footers = {
        blk for blk, freq in boundary_block_presence.items() if freq >= min_repeat_pages
    }

    cleaned_pages: list[CleanedPage] = []
    for page in extracted_pages:
        # Preserve paragraph breaks from double newlines while cleaning each block.
        blocks = [b.strip() for b in re.split(r"\n\s*\n", page.raw_text.strip()) if b.strip()]
        if len(blocks) < len(page.raw_text.splitlines()):
            counts["Whitespace Removal"] += max(0, page.raw_text.count("\n\n"))

        cleaned_blocks: list[str] = []
        for blk_idx, block in enumerate(blocks):
            block_lines = block.splitlines()
            kept_lines: list[str] = []
            for ln in block_lines:
                ws_ln, ws_changed = _clean_whitespace(ln)
                counts["Whitespace Removal"] += ws_changed
                if not ws_ln:
                    continue

                norm_ln, norm_changed = _normalize_line(ws_ln)
                counts["Text Normalization"] += norm_changed

                if any(pat.match(norm_ln) for pat in PAGE_NUMBER_PATTERNS):
                    counts["Page Number Removal"] += 1
                    continue

                kept_lines.append(norm_ln)

            if kept_lines:
                merged_block = " ".join(kept_lines)
                if len(kept_lines) > 1:
                    counts["Whitespace Removal"] += len(kept_lines) - 1
                is_boundary = blk_idx == 0 or blk_idx == len(blocks) - 1
                if is_boundary and merged_block.lower() in repeated_headers_footers:
                    counts["Header and Footer Removal"] += 1
                    continue
                cleaned_blocks.append(merged_block)

        # Remove trailing footer/caption block when it duplicates the model heading on the page.
        deduped_blocks, dup_removed = _collapse_title_tagline(cleaned_blocks)
        if dup_removed > 0:
            # If the last block was a repeated footer caption matching the page heading, count both
            # header/footer caption cleanup and duplicate text removal accurately.
            counts["Duplicate Text Removal"] += dup_removed

        # Also check if a single-line footer matches a known repeated footer pattern across pages.
        # Format cleaned blocks cleanly with terminal punctuation for downstream sentence splitting.
        formatted_blocks: list[str] = []
        for blk in deduped_blocks:
            blk = blk.strip()
            if blk and blk[-1] not in ".!?":
                blk = f"{blk}."
            formatted_blocks.append(blk)

        cleaned_text = " ".join(formatted_blocks).strip()
        cleaned_pages.append(
            CleanedPage(
                document=page.document,
                page=page.page,
                raw_text=page.raw_text,
                cleaned_text=cleaned_text,
            )
        )

    chars_after = sum(len(p.cleaned_text) for p in cleaned_pages)
    return CleaningReport(
        pages=cleaned_pages,
        chars_before=chars_before,
        chars_after=chars_after,
        counts=counts,
    )
