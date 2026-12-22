"""Extract page-linked text. No OCR, model calls, or uploads."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class DocumentError(Exception):
    """An input could not be processed within this reader's limits."""


@dataclass(frozen=True)
class PageText:
    page: int  # physical, 1-based PDF page, not a printed page label
    text: str
    status: str  # text, or no_text (blank, scan, or otherwise unextractable)


@dataclass(frozen=True)
class Chunk:
    page: int
    start: int  # character offset in extracted page text, inclusive
    end: int  # exclusive
    text: str
    source: str = ''  # SHA-256 of the owning document's bytes, when known


def read_pdf(path, *, max_bytes=20 * 1024 * 1024, max_pages=100,
             max_chars=1_000_000):
    """Return every physical page, including pages with no extractable text.

    These limits are guardrails, NOT a hostile-PDF sandbox. Parsing/decompression
    can consume memory before a page/character limit can be checked.
    """
    if min(max_bytes, max_pages, max_chars) <= 0:
        raise ValueError('document limits must be positive')
    path = Path(path)
    try:
        # Read at most one byte beyond the limit, even if the file grows.
        with path.open('rb') as source:
            data = source.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise DocumentError('PDF exceeds the input size limit')
        if not data.startswith(b'%PDF-'):
            raise DocumentError('expected a PDF file')
        from io import BytesIO
        reader = PdfReader(BytesIO(data), strict=True)
        if reader.is_encrypted:
            raise DocumentError('encrypted PDFs are not supported; use a decrypted local copy')
        if len(reader.pages) > max_pages:
            raise DocumentError('PDF exceeds the page limit')
        if not reader.pages:
            raise DocumentError('PDF has no pages')
        pages = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ''
            total += len(text)
            if total > max_chars:
                raise DocumentError('PDF exceeds the extracted character limit')
            status = 'text' if text.strip() else 'no_text'
            pages.append(PageText(number, text, status))
        return pages
    except DocumentError:
        raise
    except OSError as exc:
        raise DocumentError('could not read the local PDF file') from exc
    except (PyPdfError, ValueError, TypeError, KeyError, IndexError, RecursionError) as exc:
        raise DocumentError('PDF could not be parsed; it may be damaged or unsupported') from exc


def chunk_pages(pages, *, size=1000, overlap=150, source=''):
    """Fixed character chunks, never crossing a physical page.

    Offsets refer to the exact extracted text. Character counts are not tokens.
    Fixed splitting can cut words; retrieval quality must be evaluated later.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('require size > 0 and 0 <= overlap < size')
    chunks = []
    for page in pages:
        if page.status != 'text':
            continue
        start = 0
        while start < len(page.text):
            end = min(start + size, len(page.text))
            text = page.text[start:end]
            if text.strip():
                chunks.append(Chunk(page.page, start, end, text, source))
            if end == len(page.text):
                break
            start = end - overlap
    return chunks


def _sentence_spans(text):
    """(start, end) spans that end after '.', '!' or '?' plus whitespace, or at a newline.

    A full stop followed immediately by another character is not a boundary, so
    "Pdrop = 0.1" stays in one piece; the same rule the extractive composer uses.
    """
    spans, start, i, n = [], 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '\n':
            spans.append((start, i))
            start = i + 1
        elif ch in '.!?':
            following = text[i + 1] if i + 1 < n else ''
            if not following or following.isspace():
                spans.append((start, i + 1))
                start = i + 1
        i += 1
    if start < n:
        spans.append((start, n))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def chunk_pages_sentences(pages, *, target=300, overlap_sentences=1, hard_max=500, source=''):
    """Sentence-aware chunks: pack whole sentences up to `target` characters.

    Unlike fixed character windows this never cuts a sentence in half, so a chunk
    is quotable as evidence and a decimal like 0.1 cannot be separated from its
    number. A single sentence longer than `hard_max` is split at whitespace,
    because the embedding model refuses inputs over 256 tokens and a very long
    sentence would break it. Offsets still refer to the exact page text, so
    citations remain byte-bound. Never crosses a physical page.
    """
    if target <= 0 or hard_max <= 0:
        raise ValueError('require target > 0 and hard_max > 0')
    if type(overlap_sentences) is not int or not 0 <= overlap_sentences <= 5:
        raise ValueError('overlap_sentences must be 0-5')
    chunks = []
    for page in pages:
        if page.status != 'text':
            continue
        text = page.text
        pieces = []
        for a, b in _sentence_spans(text):
            while b - a > hard_max:
                cut = text.rfind(' ', a + 1, a + hard_max)
                if cut <= a:
                    cut = a + hard_max
                pieces.append((a, cut))
                a = cut + 1 if cut < b else cut
            if b - a > 0:
                pieces.append((a, b))
        current, size = [], 0
        last_emitted = None
        for piece in pieces:
            length = piece[1] - piece[0]
            if current and size + length > target:
                chunk = Chunk(page.page, current[0][0], current[-1][1],
                              text[current[0][0]:current[-1][1]], source)
                if chunk.text.strip() and chunk.text != last_emitted:
                    chunks.append(chunk)
                    last_emitted = chunk.text
                carry = current[-overlap_sentences:] if overlap_sentences else []
                if sum(b - a for a, b in carry) >= target:
                    carry = []          # a piece at least as big as a chunk: no carry
                current = list(carry)
                size = sum(b - a for a, b in current)
            current.append(piece)
            size += length
        if current:
            chunk = Chunk(page.page, current[0][0], current[-1][1],
                          text[current[0][0]:current[-1][1]], source)
            if chunk.text.strip() and chunk.text != last_emitted:
                chunks.append(chunk)
    return chunks


# The measured default: whole sentences up to 400 characters. Sentence chunks at
# 400 with the cross-encoder retrieved the labelled evidence 21/31 times against
# 16/31 for the old 500-character window, with a quarter fewer chunks, and 500
# is refused by the embedding model on dense text (see docs/day-24).
DEFAULT_CHUNK_TARGET = 400
DEFAULT_CHUNK_HARD_MAX = 400


def chunk_document(pages, *, source=''):
    """The chunking every part of the app uses for a document's pages."""
    return chunk_pages_sentences(pages, target=DEFAULT_CHUNK_TARGET,
                                 overlap_sentences=1,
                                 hard_max=DEFAULT_CHUNK_HARD_MAX, source=source)


def main():
    parser = argparse.ArgumentParser(description='Extract local PDF text and page-linked chunks (no OCR).')
    parser.add_argument('pdf')
    parser.add_argument('--chunk-size', type=int, default=1000)
    parser.add_argument('--overlap', type=int, default=150)
    args = parser.parse_args()
    try:
        # Validate chunk settings before opening a file.
        chunk_pages([], size=args.chunk_size, overlap=args.overlap)
        pages = read_pdf(args.pdf)
        result = {'pages': [asdict(p) for p in pages],
                  'chunks': [asdict(c) for c in chunk_pages(pages, size=args.chunk_size, overlap=args.overlap)]}
    except (DocumentError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
