"""PDF -> clean paragraphs -> Unstructured elements -> chunks that follow sections."""
import os
import re
from collections import Counter
from dataclasses import dataclass, field

os.environ.setdefault("UNSTRUCTURED_DISABLE_NOTICE", "1")

import pypdfium2
from unstructured.chunking.title import chunk_by_title
from unstructured.partition.text import partition_text

from . import config

# The embedding model reads 512 tokens at most, and legal text runs about 4.5 characters a token
MAX_CHARS = 1500
MERGE_UNDER = 500

TINY = 100  # shorter pieces are leftovers, and join the chunk before them

# Page numbers and ruled lines
NOISE = re.compile(r"^(\d{1,3}|[-—*_]+)$")
# 4.2 / 7. / (a) / (iv) / A. / Article 6 / Section 3
CLAUSE = re.compile(r"^(\d{1,2}(\.\d{1,2})+\.?\s|\d{1,2}\.\s|\([a-z]{1,4}\)\s|[A-Za-z]\.\s|(Article|Section|Exhibit)\s+\w+\b)", re.IGNORECASE)
HEADING = re.compile(r"^((Article|Exhibit)\s+\w+\b.{0,60}|\d{1,2}(\.\d{1,2})*\.?\s+[A-Z][^.;:]{2,60}[.:]?|[A-Z][A-Z ,&/’'-]{5,70}|[IVX]{1,4}|[A-Z])$")


@dataclass
class Chunk:
    doc_id: str
    title: str
    type: str
    number: int
    section: str
    page: int
    blocks: list = field(default_factory=list)  # [{"text", "page"}], one per paragraph

    @property
    def text(self):
        return "\n\n".join(b["text"] for b in self.blocks)

    @property
    def search_text(self):
        """What gets indexed. Contracts share near-identical wording, so say which one this is."""
        return f"{self.title}\n{self.section}\n{self.text}"


def join_hyphens(text):
    """Undo line-break hyphens, which PDFs mark with U+FFFE: presump|tive, but choice-of-|law."""
    return re.sub(r"(\S*)\ufffe\s*", lambda m: m[1] + ("-" if "-" in m[1] else ""), text)


def page_lines(path):
    """Clean lines per page, without the headers and footers that repeat across pages."""
    pdf = pypdfium2.PdfDocument(path)
    try:
        pages = []
        for page in pdf:
            raw = join_hyphens(page.get_textpage().get_text_range())
            lines = (re.sub(r"\s+", " ", line).strip() for line in raw.splitlines())
            pages.append([line for line in lines if line and not NOISE.match(line)])
    finally:
        pdf.close()
    # Page numbers differ, so compare without digits
    shape = lambda line: re.sub(r"\d+", "", line).strip()
    seen = Counter(s for lines in pages for s in {shape(line) for line in lines})
    repeats = max(4, len(pages) // 3)
    return [(n, [line for line in lines if seen[shape(line)] < repeats]) for n, lines in enumerate(pages, 1)]


def paragraphs(lines):
    """Join the lines of a page back into paragraphs."""
    widths = sorted(len(line) for line in lines)
    full = widths[int(len(widths) * 0.8)] if widths else 0
    result, previous = [], ""
    for line in lines:
        ended = previous.endswith((".", ";", ":", ".”", '."')) and len(previous) < full * 0.8
        if not result or ended or CLAUSE.match(line) or HEADING.match(line) or HEADING.match(previous):
            result.append(line)
        elif re.search(r"[a-z]-$", result[-1]) and line[0].islower():
            result[-1] = result[-1][:-1] + line  # a word split over two lines
        else:
            result[-1] += " " + line
        previous = line
    return result


def elements(path):
    found = []
    for page, lines in page_lines(path):
        text = "\n\n".join(paragraphs(lines))
        if not text:
            continue
        for element in partition_text(text=text, languages=["eng"]):
            element.metadata.page_number = page
            found.append(element)
    return found


def split(doc):
    """Read one document and cut it into chunks."""
    path = config.DOCUMENTS / f"{doc['id']}.pdf"
    pieces = chunk_by_title(
        elements(path), max_characters=MAX_CHARS, combine_text_under_n_chars=MERGE_UNDER, multipage_sections=True
    )
    chunks, section, last_page = [], "", 1
    for piece in pieces:
        originals = piece.metadata.orig_elements or [piece]
        last_page = originals[0].metadata.page_number or last_page
        if len(originals) == 1:
            # A paragraph too long for one chunk is split, so take the piece and not the whole paragraph
            blocks = [{"text": piece.text, "page": last_page}]
        else:
            blocks = [{"text": e.text, "page": e.metadata.page_number or last_page} for e in originals]
        if chunks and len(piece.text) < TINY:
            chunks[-1].blocks += blocks
            continue
        headings = [b["text"] for b in blocks if HEADING.match(b["text"])]
        if HEADING.match(blocks[0]["text"]):
            section = headings[0]
        chunks.append(Chunk(doc["id"], doc["title"], doc["type"], len(chunks), section, blocks[0]["page"], blocks))
        section = headings[-1] if headings else section
    return chunks


def split_all():
    return [chunk for doc in config.sources() for chunk in split(doc)]
