import argparse
import hashlib
import json
import re
import statistics
import unicodedata

import numpy as np

from collections import Counter
from pathlib import Path
from datetime import datetime, timezone


# =========================================================
# Configuration
# =========================================================

FIXED_CHUNK_SIZE = 1000
FIXED_OVERLAP = 100

STRUCTURE_CHUNK_SIZE = 800

# Announcement-specific configuration
ANNOUNCEMENT_SINGLE_CHUNK_LIMIT = 1000
ANNOUNCEMENT_MAX_CHUNK_SIZE = 1000

CHUNKER_VERSION = "1.3"

# Semantic chunking with BGE-M3
BGE_M3_MODEL_NAME = "BAAI/bge-m3"
BGE_M3_DEVICE = "auto"  # "auto", "cuda", or "cpu"
BGE_M3_BATCH_SIZE = 16
SEMANTIC_TARGET_CHUNK_SIZE = 800
SEMANTIC_MIN_CHUNK_SIZE = 200
SEMANTIC_MAX_CHUNK_SIZE = 1200
SEMANTIC_BREAKPOINT_PERCENTILE = 80

SMALL_CHUNK_LIMIT = 100
VERY_SMALL_CHUNK_LIMIT = 200


# =========================================================
# Text utilities
# =========================================================

def normalize_persian(text):
    """Normalize Persian text without changing its meaning or structure."""

    if text is None:
        return ""

    text = str(text)
    text = unicodedata.normalize("NFC", text)

    # Normalize common Arabic characters to their Persian equivalents.
    text = text.replace("ي", "ی").replace("ى", "ی")
    text = text.replace("ك", "ک")

    # Remove invisible formatting characters, but preserve ZWNJ ( نیم‌فاصله ).
    for char in ("\u200b", "\ufeff", "\u00ad", "\u2060"):
        text = text.replace(char, "")

    # Remove Arabic tatweel; it has no lexical meaning.
    text = text.replace("ـ", "")

    # Normalize line endings and horizontal whitespace.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", " ")
    text = re.sub(r"[ \u00a0]+", " ", text)

    # Remove spaces before common punctuation while preserving line layout.
    text = re.sub(r"[ \u00a0]+([،؛؟.!:٪])", r"\1", text)
    text = re.sub(r"([،؛؟.!:])(?=\S)", r"\1 ", text)

    # Keep paragraph separation, but remove excessive blank lines.
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_markdown_links(text):
    """Remove link destinations while retaining visible Markdown link text."""

    # Images: keep the alt text, discard the image destination.
    text = re.sub(
        r"!\[([^\]]*)\]\(\s*https?://[^\s)]*(?:\)|(?=\s|$))",
        r"\1",
        text,
        flags=re.IGNORECASE
    )

    # Complete and incomplete links: retain [visible text].
    text = re.sub(
        r"\[([^\]]+)\]\(\s*https?://[^\s)]*(?:\)|(?=\s|$))",
        r"\1",
        text,
        flags=re.IGNORECASE
    )

    # Remove remaining standalone URLs, including common trailing punctuation.
    text = re.sub(
        r"https?://[^\s<>]+",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text


def make_id(value):

    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def get_document_hash(text):

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# =========================================================
# Safe splitting
# =========================================================

def find_safe_split(text, target):

    if target >= len(text):
        return len(text)

    min_pos = max(1, target - 150)
    max_pos = min(len(text), target + 100)

    # Prefer sentence boundaries
    candidates = []

    for match in re.finditer(
        r"[.!؟۔:\n]",
        text[min_pos:max_pos]
    ):

        pos = min_pos + match.end()

        if pos > min_pos:
            candidates.append(pos)

    if candidates:

        return min(
            candidates,
            key=lambda x: abs(x - target)
        )

    # Otherwise use whitespace
    whitespace_positions = [
        min_pos + match.end()
        for match in re.finditer(
            r"\s+",
            text[min_pos:max_pos]
        )
    ]

    if whitespace_positions:

        return min(
            whitespace_positions,
            key=lambda x: abs(x - target)
        )

    # Extremely long token: no safe boundary exists
    return target


def split_long_text(text, max_size):

    text = text.strip()

    if len(text) <= max_size:
        return [text] if text else []

    parts = []

    while len(text) > max_size:

        split_pos = find_safe_split(
            text,
            max_size
        )

        part = text[:split_pos].strip()

        if part:
            parts.append(part)

        text = text[split_pos:].strip()

    if text:
        parts.append(text)

    return parts


# =========================================================
# Markdown loading
# =========================================================

def load_markdown_files(directory):

    documents = []

    for path in sorted(Path(directory).rglob("*.md")):

        raw_text = path.read_text(encoding="utf-8",errors="replace")

        text = normalize_persian(remove_markdown_links(raw_text))

        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        if not lines:
            continue

        publisher = normalize_persian(lines[0])

        title = next(
            (
                line.lstrip("#").strip()
                for line in lines
                if line.startswith("#")
            ),
            path.stem
        )
        title = normalize_persian(title)

        # Remove publisher from content.
        # Publisher remains in metadata.
        content = text

        if content.startswith(publisher):
            content = content[len(publisher):].strip()

        # Path-based ID, stable while file path remains unchanged
        document_id = make_id(
            str(path.resolve())
        )

        documents.append({

            "document_id": document_id,
            "source_id": document_id,
            "source_uri": None,

            "source_title": title,
            "source_type": "markdown",

            "publisher": publisher,
            "permission_status": None,
            "language": "fa",

            "retrieved_at": None,
            "published_at": None,

            "document_hash": get_document_hash(text),

            "text": content,
            "pages": None,
            "extra": {}
        })

    return documents


# =========================================================
# Announcement loading
# =========================================================

def load_announcements(jsonl_path):

    documents = []

    with open(jsonl_path,"r",encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                item = json.loads(line)

            except json.JSONDecodeError as error:

                print(
                    f"Invalid JSON at line {line_number}: {error}"
                )

                continue

            metadata = item.get("metadata") or {}
            content = item.get("content") or {}
            processing = item.get("processing") or {}

            issue_date = metadata.get("issue_date") or {}

            subject = content.get("directive_subject") or ""

            body = content.get("directive_body") or ""

            text = normalize_persian(f"{subject}\n\n{body}")

            if not text:
                continue

            document_id = (
                item.get("document_id")
                or make_id(text)
            )

            extra = {

                "announcement_number": metadata.get("announcement_number"),

                "letter_number": metadata.get("letter_number"),

                "registration_number": metadata.get("registration_number"),

                "issue_date_raw": issue_date.get("raw"),
                "issue_date_iso": issue_date.get("iso"),

                "issue_date_calendar": issue_date.get("calendar"),

                "references": item.get("references"),
                "signatory": item.get("signatory"),

                "ocr_provider": processing.get("provider"),

                "processed_at": processing.get("processed_at"),

                "ocr_model_id": processing.get("model_id")
            }

            documents.append({

                "document_id": document_id,
                "source_id": item.get("source_id"),
                "source_uri": item.get("source_uri"),
                "source_title": normalize_persian(metadata.get(
                    "title",
                    "اطلاعیه"
                )),
                "source_type": "announcement",
                "publisher": normalize_persian(metadata.get("publisher") or "") or None,
                "permission_status": None,
                "language": "fa",

                # Do not use processed_at as retrieved_at
                "retrieved_at": item.get("retrieved_at"),
                "published_at": issue_date.get("iso"),
                "document_hash": item.get("document_hash",get_document_hash(text)),
                "text": text,
                "pages": item.get("pages"),
                "extra": extra
            })

    return documents


# =========================================================
# Markdown structure extraction
# =========================================================

def markdown_blocks(text):

    lines = text.splitlines()

    blocks = []
    heading_stack = []

    current_lines = []
    current_path = []

    def flush():

        nonlocal current_lines

        content = "\n".join(
            current_lines
        ).strip()

        if content:

            blocks.append({

                "content": content,
                "section_path": list(current_path),
                "block_type": "text"
            })

        current_lines = []

    i = 0

    while i < len(lines):

        line = lines[i].rstrip()

        heading = re.match(
            r"^(#{1,6})\s+(.+)$",
            line
        )

        if heading:

            flush()

            level = len(heading.group(1))
            title = heading.group(2).strip()

            heading_stack[:] = heading_stack[:level - 1]
            heading_stack.append(title)

            current_path = list(heading_stack)

            i += 1
            continue

        # Preserve Markdown tables as one block
        if "|" in line and i + 1 < len(lines):

            next_line = lines[i + 1].strip()

            if re.match(
                r"^\|?[\s:|-]+\|?$",
                next_line
            ):

                flush()

                table_lines = []

                while (
                    i < len(lines)
                    and "|" in lines[i]
                ):

                    table_lines.append(
                        lines[i].rstrip()
                    )

                    i += 1

                blocks.append({

                    "content": "\n".join(
                        table_lines
                    ).strip(),

                    "section_path": list(current_path),
                    "block_type": "table"
                })

                continue

        if not line.strip():

            flush()
            i += 1
            continue

        current_lines.append(line)

        i += 1

    flush()

    return blocks


def get_markdown_blocks(document):

    return markdown_blocks(
        document["text"]
    )


# =========================================================
# Fixed-size chunking for Markdown
# =========================================================

def fixed_size_chunks(document):

    text = document["text"]

    if not text:
        return []

    # Locate sections in original text
    section_ranges = []

    if document["source_type"] == "markdown":

        blocks = get_markdown_blocks(document)

        cursor = 0

        for block in blocks:

            content = block["content"]

            start = text.find(
                content,
                cursor
            )

            if start == -1:
                continue

            end = start + len(content)

            section_ranges.append((
                start,
                end,
                block["section_path"]
            ))

            cursor = end

    results = []

    start = 0
    previous_end = 0

    while start < len(text):

        end = min(
            start + FIXED_CHUNK_SIZE,
            len(text)
        )

        if end < len(text):

            end = find_safe_split(
                text,
                end
            )

        content = text[start:end].strip()

        if content:

            # Include every section whose text overlaps this chunk.
            # For one section, preserve the original hierarchical list.
            # For multiple sections, store each complete path as one string
            # so parent/child relationships are not flattened or lost.
            overlapping_paths = []

            for range_start, range_end, path in section_ranges:

                if (
                    start < range_end
                    and end > range_start
                    and path
                    and path not in overlapping_paths
                ):
                    overlapping_paths.append(path)

            if len(overlapping_paths) == 1:
                section_path = list(overlapping_paths[0])
            else:
                section_path = [
                    " / ".join(path)
                    for path in overlapping_paths
                ]

            actual_overlap = max(
                0,
                previous_end - start
            )

            results.append({

                "content": content,
                "section_path": section_path,
                "overlap_chars": actual_overlap
            })

        previous_end = end

        if end >= len(text):
            break

        next_start = max(
            start + 1,
            end - FIXED_OVERLAP
        )

        # Do not start inside a word
        while (
            next_start < end
            and next_start > 0
            and not text[next_start - 1].isspace()
            and not text[next_start].isspace()
        ):

            next_start += 1

        start = next_start

    return results


# =========================================================
# Structure-aware chunking for Markdown
# =========================================================

def structure_aware_chunks(document):

    blocks = get_markdown_blocks(document)

    chunks = []

    current_content = []
    current_path = []
    current_size = 0

    def flush():

        nonlocal current_content
        nonlocal current_size

        if not current_content:
            return

        content = "\n\n".join(
            current_content
        ).strip()

        if current_path:

            section_context = " / ".join(
                current_path
            )

            content = (
                f"[بخش: {section_context}]\n\n"
                f"{content}"
            )

        chunks.append({

            "content": content,
            "section_path": list(current_path),
            "overlap_chars": 0
        })

        current_content = []
        current_size = 0

    for block in blocks:

        content = block["content"].strip()

        section_path = block["section_path"]
        block_type = block["block_type"]

        if not content:
            continue

        # Tables are kept intact.
        # Oversized tables may exceed the target size.
        if block_type == "table":

            flush()

            current_path = list(section_path)

            chunks.append({

                "content": (
                    f"[بخش: {' / '.join(section_path)}]\n\n"
                    f"{content}"
                    if section_path else content
                ),

                "section_path": list(section_path),
                "overlap_chars": 0
            })

            current_path = []

            continue

        parts = split_long_text(
            content,
            STRUCTURE_CHUNK_SIZE
        )

        for part in parts:

            context_size = (
                len(" / ".join(section_path)) + 12
                if section_path else 0
            )

            estimated_size = (
                len(part) + context_size
            )

            if current_content and section_path != current_path:
                flush()

            if (
                current_content
                and current_size + len(part) + 2 + context_size
                > STRUCTURE_CHUNK_SIZE
            ):

                flush()

            if not current_content:

                current_path = list(section_path)

            current_content.append(part)

            current_size += len(part) + 2

            # A single block larger than target is kept
            # as a safe word-boundary split part.
            if estimated_size > STRUCTURE_CHUNK_SIZE:
                flush()

    flush()

    return chunks


# =========================================================
# Semantic chunking for Markdown (BGE-M3)
# =========================================================

def load_bge_m3_model():

    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "Semantic chunking requires sentence-transformers and torch. "
            "Install them with: pip install -U sentence-transformers"
        ) from error

    if BGE_M3_DEVICE == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = BGE_M3_DEVICE

    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA is not available; falling back to CPU.")
        device = "cpu"

    print(f"Loading semantic model: {BGE_M3_MODEL_NAME}")

    model = SentenceTransformer(BGE_M3_MODEL_NAME,device=device)

    print("Model loaded successfully!")
    print("Model:", BGE_M3_MODEL_NAME)
    print("Device:", model.device)
    print(
        "Embedding Dimension:",
        model.get_embedding_dimension()
    )

    return model


def split_into_sentences(text):

    # Keep punctuation attached to each sentence.
    sentences = re.split(
        r"(?<=[.!؟۔])\s+|\n+",
        text.strip()
    )

    return [sentence.strip() for sentence in sentences if sentence.strip()]


def cosine_distances(vectors):

    vectors = np.asarray(vectors, dtype=np.float32)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)

    similarities = np.sum(vectors[:-1] * vectors[1:], axis=1)

    return 1.0 - similarities


def semantic_aware_chunks(document, model):

    blocks = get_markdown_blocks(document)
    chunks = []

    pending_text = []
    pending_path = []

    def add_context(content, section_path):

        if section_path:
            context = " / ".join(section_path)
            return f"[بخش: {context}]\n\n{content}"

        return content

    def flush_text_group():

        nonlocal pending_text
        nonlocal pending_path

        if not pending_text:
            return

        combined_text = "\n\n".join(pending_text).strip()
        sentences = split_into_sentences(combined_text)

        if not sentences:
            pending_text = []
            pending_path = []
            return

        # A very long sentence is safely split before embedding.
        normalized_sentences = []

        for sentence in sentences:
            if len(sentence) > SEMANTIC_MAX_CHUNK_SIZE:
                normalized_sentences.extend(
                    split_long_text(sentence, SEMANTIC_MAX_CHUNK_SIZE)
                )
            else:
                normalized_sentences.append(sentence)

        sentences = normalized_sentences

        if len(sentences) == 1:
            raw_groups = [sentences]
        else:
            vectors = model.encode(
                sentences,
                batch_size=BGE_M3_BATCH_SIZE,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True
            )

            distances = cosine_distances(vectors)

            threshold = float(np.percentile(
                distances,
                SEMANTIC_BREAKPOINT_PERCENTILE
            ))

            raw_groups = []
            current_sentences = []
            current_size = 0

            for index, sentence in enumerate(sentences):

                # A semantic breakpoint is considered between the
                # previous sentence and this sentence.
                semantic_break = (
                    index > 0
                    and distances[index - 1] >= threshold
                    and current_size >= SEMANTIC_TARGET_CHUNK_SIZE
                )

                size_break = (
                    bool(current_sentences)
                    and current_size + len(sentence) + 1
                    > SEMANTIC_MAX_CHUNK_SIZE
                )

                if semantic_break or size_break:
                    raw_groups.append(current_sentences)
                    current_sentences = []
                    current_size = 0

                current_sentences.append(sentence)
                current_size += len(sentence) + 1

            if current_sentences:
                raw_groups.append(current_sentences)

        # Merge a very small final group into the previous group.
        if len(raw_groups) > 1:
            last_size = sum(len(x) for x in raw_groups[-1]) + len(raw_groups[-1]) - 1
            previous_size = sum(len(x) for x in raw_groups[-2]) + len(raw_groups[-2]) - 1

            if (
                last_size < SEMANTIC_MIN_CHUNK_SIZE
                and previous_size + last_size + 1 <= SEMANTIC_MAX_CHUNK_SIZE
            ):
                raw_groups[-2].extend(raw_groups[-1])
                raw_groups.pop()

        for group in raw_groups:

            content = " ".join(group).strip()
            content = add_context(content, pending_path)

            chunks.append({
                "content": content,
                "section_path": list(pending_path),
                "overlap_chars": 0
            })

        pending_text = []
        pending_path = []

    for block in blocks:

        content = block["content"].strip()
        section_path = block["section_path"]

        if not content:
            continue

        if block["block_type"] == "table":

            flush_text_group()

            table_content = add_context(content, section_path)

            chunks.append({
                "content": table_content,
                "section_path": list(section_path),
                "overlap_chars": 0
            })

            continue

        if pending_text and section_path != pending_path:
            flush_text_group()

        if not pending_text:
            pending_path = list(section_path)

        pending_text.append(content)

    flush_text_group()

    return chunks


# =========================================================
# Announcement chunking
# =========================================================


def announcement_chunks(document):

    text = document["text"].strip()

    if not text:
        return []

    max_size = ANNOUNCEMENT_MAX_CHUNK_SIZE

    # Short announcements stay in one complete chunk.
    if len(text) <= ANNOUNCEMENT_SINGLE_CHUNK_LIMIT:

        return [{
            "content": text,
            "section_path": ["متن کامل اطلاعیه"],
            "overlap_chars": 0,
            "part_index": 0,
            "total_parts": 1
        }]

    # Split long paragraphs with a STRICT maximum character limit.
    def split_paragraph(paragraph):

        paragraph = paragraph.strip()

        if not paragraph:
            return []

        if len(paragraph) <= max_size:
            return [paragraph]

        parts = []

        while len(paragraph) > max_size:

            split_pos = find_safe_split(
                paragraph,
                max_size
            )

            # Enforce the hard maximum.
            split_pos = min(split_pos, max_size)

            if split_pos <= 0:
                split_pos = max_size

            part = paragraph[:split_pos].strip()

            if part:
                parts.append(part)

            paragraph = paragraph[split_pos:].strip()

        if paragraph:
            parts.append(paragraph)

        return parts

    # Prefer paragraph boundaries.
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []

    current_paragraphs = []
    current_size = 0

    def flush():

        nonlocal current_paragraphs
        nonlocal current_size

        if not current_paragraphs:
            return

        content = "\n\n".join(
            current_paragraphs
        ).strip()

        if content:
            chunks.append({
                "content": content,
                "section_path": ["متن اطلاعیه"],
                "overlap_chars": 0
            })

        current_paragraphs = []
        current_size = 0

    for paragraph in paragraphs:

        paragraph_parts = split_paragraph(paragraph)

        for part in paragraph_parts:

            required_size = (
                len(part) +
                (2 if current_paragraphs else 0)
            )

            if (
                current_paragraphs
                and current_size + required_size > max_size
            ):
                flush()

                required_size = len(part)

            current_paragraphs.append(part)
            current_size += required_size

            # A paragraph part can never exceed max_size.
            if current_size >= max_size:
                flush()

    flush()

    # Add part information to every chunk.
    total_parts = len(chunks)

    for index, chunk in enumerate(chunks):

        chunk["part_index"] = index
        chunk["total_parts"] = total_parts

    return chunks


# =========================================================
# Chunk metadata
# =========================================================

def build_chunk(document,item,index,method):

    content = item["content"]

    chunk_id = make_id(
        f"{document['document_id']}|"
        f"{method}|"
        f"{index}|"
        f"{content}"
    )

    chunk = {

        "chunk_id": chunk_id,

        "document_id": document["document_id"],
        "source_id": document["source_id"],
        "source_uri": document["source_uri"],

        "source_title": document["source_title"],
        "source_type": document["source_type"],

        "publisher": document["publisher"],
        "permission_status": document["permission_status"],

        "language": document["language"],

        "retrieved_at": document["retrieved_at"],
        "published_at": document["published_at"],

        "document_hash": document["document_hash"],

        "section_path": item["section_path"],

        "chunk_index": index,

        "chunker": {
            "name": method,
            "version": CHUNKER_VERSION
        },

        "chunk_size_chars": len(content),

        "overlap_chars": item["overlap_chars"],

        "content": content
    }

    # Announcement-specific metadata
    if document["source_type"] == "announcement":

        chunk.update(document["extra"])

        chunk["parent_document_id"] = (
            document["document_id"]
        )

        chunk["part_index"] = item.get(
            "part_index",
            0
        )

        chunk["total_parts"] = item.get(
            "total_parts",
            1
        )

    return chunk


# =========================================================
# JSONL utilities
# =========================================================

def write_jsonl(path, records):

    path = Path(path)

    path.parent.mkdir(parents=True,exist_ok=True)

    with open(path,"w",encoding="utf-8") as file:

        for record in records:
            file.write(json.dumps(record,ensure_ascii=False) + "\n")


def read_jsonl(path):

    records = []

    with open(path,"r",encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:

                records.append(json.loads(line))

            except json.JSONDecodeError as error:

                print(
                    f"Invalid JSON in {path}, "
                    f"line {line_number}: {error}"
                )

    return records


# =========================================================
# Statistics
# =========================================================

def percentile(values, p):

    if not values:
        return 0

    ordered = sorted(values)

    index = round(
        (len(ordered) - 1) * p
    )

    return ordered[index]


def calculate_statistics(chunks):

    sizes = [
        len(chunk.get("content") or "")
        for chunk in chunks
    ]

    document_counts = Counter(
        chunk.get("document_id")
        for chunk in chunks
    )

    source_counts = Counter(
        chunk.get("source_type")
        for chunk in chunks
    )

    section_counts = sum(
        bool(chunk.get("section_path"))
        for chunk in chunks
    )

    ids = [
        chunk.get("chunk_id")
        for chunk in chunks
    ]

    overlaps = [
        chunk.get("overlap_chars", 0) or 0
        for chunk in chunks
    ]

    return {

        "total_chunks": len(chunks),
        "total_documents": len(document_counts),
        "source_counts": source_counts,
        "min_size": min(sizes) if sizes else 0,
        "max_size": max(sizes) if sizes else 0,
        "mean_size": (
            round(statistics.mean(sizes), 2)
            if sizes else 0
        ),
        "median_size": (
            statistics.median(sizes)
            if sizes else 0
        ),
        "p90_size": percentile(sizes, 0.90),
        "p95_size": percentile(sizes, 0.95),
        "small_chunks": sum(
            s < SMALL_CHUNK_LIMIT
            for s in sizes
        ),

        "under_200": sum(
            s < VERY_SMALL_CHUNK_LIMIT
            for s in sizes
        ),

        "empty_chunks": sum(
            s == 0
            for s in sizes
        ),

        "section_path_present": section_counts,

        "section_path_missing": (
            len(chunks) - section_counts
        ),

        "duplicate_ids": (
            len(ids) - len(set(ids))
        ),

        "overlap_distribution": Counter(overlaps),

        "chunks_per_document": document_counts,

        "sizes": sizes
    }


def print_comparison(fixed, structure, semantic):

    methods = {
        "Fixed-size": fixed,
        "Structure-aware": structure,
        "Semantic BGE-M3": semantic
    }

    stats = {}

    for name, records in methods.items():
        markdown_records = [
            c for c in records
            if c.get("source_type") == "markdown"
        ]
        stats[name] = calculate_statistics(markdown_records)

    print("\n" + "=" * 92)
    print("MARKDOWN CHUNKING COMPARISON")
    print("=" * 92)

    metrics = [
        ("Total chunks", "total_chunks"),
        ("Total documents", "total_documents"),
        ("Minimum size", "min_size"),
        ("Maximum size", "max_size"),
        ("Mean size", "mean_size"),
        ("Median size", "median_size"),
        ("P90 size", "p90_size"),
        ("P95 size", "p95_size"),
        ("Chunks under 100 chars", "small_chunks"),
        ("Chunks under 200 chars", "under_200"),
        ("Empty chunks", "empty_chunks"),
        ("Section path present", "section_path_present"),
        ("Section path missing", "section_path_missing"),
        ("Duplicate chunk IDs", "duplicate_ids")
    ]

    print(
        f"\n{'Metric':<30}"
        f"{'Fixed-size':>18}"
        f"{'Structure-aware':>20}"
        f"{'Semantic BGE-M3':>22}"
    )
    print("-" * 92)

    for label, key in metrics:
        print(
            f"{label:<30}"
            f"{stats['Fixed-size'][key]:>18}"
            f"{stats['Structure-aware'][key]:>20}"
            f"{stats['Semantic BGE-M3'][key]:>22}"
        )

    print("\nFixed-size overlap distribution")
    for value, count in sorted(stats["Fixed-size"]["overlap_distribution"].items()):
        print(f"{value} chars: {count} chunks")

    print("\nSmall chunk ratio (<100 chars)")
    for name, method_stats in stats.items():
        ratio = (
            method_stats["small_chunks"] / method_stats["total_chunks"] * 100
            if method_stats["total_chunks"] else 0
        )
        print(f"{name}: {ratio:.2f}%")

    print("=" * 92)

    return (
        stats["Fixed-size"],
        stats["Structure-aware"],
        stats["Semantic BGE-M3"]
    )


# =========================================================
# Announcement statistics
# =========================================================

def announcement_statistics(chunks):

    announcements = {}

    for chunk in chunks:

        if chunk.get("source_type") != "announcement":
            continue

        document_id = chunk["document_id"]

        announcements.setdefault(
            document_id,
            []
        ).append(chunk)

    sizes = [
        len(chunk["content"])
        for chunk in chunks
        if chunk.get("source_type") == "announcement"
    ]

    print("\n" + "=" * 60)
    print("ANNOUNCEMENT CHUNKING STATISTICS")
    print("=" * 60)

    print(
        "Total announcements:",
        len(announcements)
    )

    print(
        "Total announcement chunks:",
        len(sizes)
    )

    if sizes:

        print(
            "Average chunk size:",
            round(statistics.mean(sizes), 2)
        )

        print(
            "Maximum chunk size:",
            max(sizes)
        )

        print(
            "Minimum chunk size:",
            min(sizes)
        )


    oversized_chunks = sum(
        size > ANNOUNCEMENT_MAX_CHUNK_SIZE
        for size in sizes
    )

    print(
        "Chunks exceeding max size:",
        oversized_chunks
    )

    single_chunk = sum(
        len(parts) == 1
        for parts in announcements.values()
    )

    multiple_chunks = sum(
        len(parts) > 1
        for parts in announcements.values()
    )

    print(
        "Single-chunk announcements:",
        single_chunk
    )

    print(
        "Multi-chunk announcements:",
        multiple_chunks
    )

    print("=" * 60)


# =========================================================
# Markdown report
# =========================================================


def create_report(fixed_stats, structure_stats, semantic_stats, announcement_chunks, output_path):

    metrics = [
        ("تعداد کل Chunkها", "total_chunks"),
        ("تعداد کل اسناد", "total_documents"),
        ("حداقل اندازه", "min_size"),
        ("حداکثر اندازه", "max_size"),
        ("میانگین اندازه", "mean_size"),
        ("میانه اندازه", "median_size"),
        ("صدک ۹۰", "p90_size"),
        ("صدک ۹۵", "p95_size"),
        ("Chunk کمتر از ۱۰۰ کاراکتر", "small_chunks"),
        ("Chunk کمتر از ۲۰۰ کاراکتر", "under_200"),
        ("Chunk خالی", "empty_chunks"),
        ("دارای section_path", "section_path_present"),
        ("فاقد section_path", "section_path_missing"),
        ("شناسه تکراری", "duplicate_ids")
    ]

    lines = [
        "# Chunking Comparison Report",
        "",
        "## Overall Chunking Comparison",
        "",
        "آمار زیر شامل تمام اسناد Markdown و اطلاعیه‌ها در هر سه روش است.",
        "",
        "| شاخص | Fixed-size | Structure-aware | Semantic BGE-M3 |",
        "|---|---:|---:|---:|"
    ]

    for label, key in metrics:
        lines.append(
            f"| {label} | {fixed_stats[key]} | "
            f"{structure_stats[key]} | {semantic_stats[key]} |"
        )

    # Announcement-specific statistics
    announcement_groups = {}

    announcement_records = [
        chunk for chunk in announcement_chunks
        if chunk.get("source_type") == "announcement"
    ]

    for chunk in announcement_records:
        announcement_groups.setdefault(
            chunk["document_id"], []
        ).append(chunk)

    announcement_sizes = [
        len(chunk.get("content") or "")
        for chunk in announcement_records
    ]

    single_chunk = sum(
        len(parts) == 1
        for parts in announcement_groups.values()
    )

    multiple_chunks = sum(
        len(parts) > 1
        for parts in announcement_groups.values()
    )

    oversized_chunks = sum(
        size > ANNOUNCEMENT_MAX_CHUNK_SIZE
        for size in announcement_sizes
    )

    lines.extend([
        "",
        "## Semantic Chunking Configuration",
        "",
        f"- Model: `{BGE_M3_MODEL_NAME}`",
        f"- Breakpoint percentile: `{SEMANTIC_BREAKPOINT_PERCENTILE}`",
        f"- Minimum chunk size: `{SEMANTIC_MIN_CHUNK_SIZE}` characters",
        f"- Target chunk size: `{SEMANTIC_TARGET_CHUNK_SIZE}` characters",
        f"- Maximum chunk size: `{SEMANTIC_MAX_CHUNK_SIZE}` characters",
        "- Tables are kept as separate chunks.",
        "- Semantic chunking is applied to Markdown documents.",
        "- Announcements use the same announcement chunking policy in all three outputs.",
        "",
        "## Announcement Statistics",
        "",
        "| شاخص | مقدار |",
        "|---|---:|",
        f"| تعداد اطلاعیه‌ها | {len(announcement_groups)} |",
        f"| تعداد کل Chunkهای اطلاعیه | {len(announcement_records)} |",
        f"| میانگین اندازه Chunk | {round(statistics.mean(announcement_sizes), 2) if announcement_sizes else 0} |",
        f"| حداقل اندازه Chunk | {min(announcement_sizes) if announcement_sizes else 0} |",
        f"| حداکثر اندازه Chunk | {max(announcement_sizes) if announcement_sizes else 0} |",
        f"| Chunk بیشتر از {ANNOUNCEMENT_MAX_CHUNK_SIZE} کاراکتر | {oversized_chunks} |",
        f"| اطلاعیه تک‌Chunkی | {single_chunk} |",
        f"| اطلاعیه چندChunkی | {multiple_chunks} |",
        "",
        "## Chunking Policies",
        "",
        "- Markdown: Fixed-size, Structure-aware, and Semantic BGE-M3 comparison.",
        "- Fixed-size: Character-based chunks with overlap.",
        "- Structure-aware: Markdown section and table-aware chunks.",
        "- Semantic BGE-M3: Sentence embeddings and semantic-distance breakpoints.",
        f"- Announcements: One complete chunk when length is up to {ANNOUNCEMENT_SINGLE_CHUNK_LIMIT} characters.",
        f"- Long announcements: Split at paragraph boundaries, with a maximum chunk size of {ANNOUNCEMENT_MAX_CHUNK_SIZE} characters.",
        "- Oversized paragraphs are split when necessary."
    ])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    Path(output_path).write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


# =========================================================
# Main
# =========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--markdown",
        required=False,
        default="../../data/raw/crawl_data/markdown/",
        help="Directory containing Markdown files"
    )

    parser.add_argument(
        "--announcements",
        required=False,
        default="../../data/raw/crawl_data/interim/image_processing/documents.jsonl",
        help="Path to announcements JSONL"
    )

    parser.add_argument(
        "--output",
        default="../../data/processed"
    )

    parser.add_argument(
        "--compare-only",
        action="store_true"
    )

    args = parser.parse_args()

    output_dir = Path(args.output)

    fixed_path = output_dir / "chunks_fixed.jsonl"
    structure_path = output_dir / "chunks_structure.jsonl"
    semantic_path = output_dir / "chunks_semantic.jsonl"

    if not args.compare_only:

        print("Loading Markdown documents...")
        markdown_documents = load_markdown_files(args.markdown)

        print("Loading announcements...")
        announcement_documents = load_announcements(args.announcements)

        documents = markdown_documents + announcement_documents

        # Persist normalized source documents so the cleaned data is reusable.
        cleaned_documents_path = output_dir / "documents_cleaned.jsonl"
        write_jsonl(cleaned_documents_path, documents)
        print("Cleaned documents saved:", cleaned_documents_path)

        print("Loaded documents:", len(documents))
        print("Markdown:", len(markdown_documents))
        print("Announcements:", len(announcement_documents))

        # Load BGE-M3 once and reuse it for all Markdown documents.
        semantic_model = load_bge_m3_model()

        fixed_chunks = []
        structure_chunks = []
        semantic_chunks = []

        for document in documents:

            if document["source_type"] == "announcement":

                items = announcement_chunks(document)

                for index, item in enumerate(items):

                    fixed_chunks.append(
                        build_chunk(document, item, index, "announcement_document")
                    )
                    structure_chunks.append(
                        build_chunk(document, item, index, "announcement_document")
                    )
                    semantic_chunks.append(
                        build_chunk(document, item, index, "announcement_document")
                    )

            else:

                fixed_items = fixed_size_chunks(document)
                structure_items = structure_aware_chunks(document)
                semantic_items = semantic_aware_chunks(document, semantic_model)

                for index, item in enumerate(fixed_items):
                    fixed_chunks.append(
                        build_chunk(document, item, index, "fixed_size")
                    )

                for index, item in enumerate(structure_items):
                    structure_chunks.append(
                        build_chunk(document, item, index, "structure_aware")
                    )

                for index, item in enumerate(semantic_items):
                    semantic_chunks.append(
                        build_chunk(document, item, index, "semantic_bge_m3")
                    )

        write_jsonl(fixed_path, fixed_chunks)
        write_jsonl(structure_path, structure_chunks)
        write_jsonl(semantic_path, semantic_chunks)

        print("\nProcessing completed.")
        print("Fixed-size output chunks:", len(fixed_chunks))
        print("Structure-aware output chunks:", len(structure_chunks))
        print("Semantic BGE-M3 output chunks:", len(semantic_chunks))

    print("\nReading chunk files...")

    fixed_chunks = read_jsonl(fixed_path)
    structure_chunks = read_jsonl(structure_path)
    semantic_chunks = read_jsonl(semantic_path)

    fixed_stats, structure_stats, semantic_stats = print_comparison(
        fixed_chunks,
        structure_chunks,
        semantic_chunks
    )

    announcement_statistics(fixed_chunks)

    report_path = "../../reports/CHUNKING_EXPERIMENTS.md"

    create_report(fixed_stats,structure_stats,semantic_stats,fixed_chunks,report_path)

    print("\nReport created:", report_path)


if __name__ == "__main__":
    main()
