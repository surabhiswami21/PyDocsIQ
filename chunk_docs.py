
import json
import re
from pathlib import Path


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PYTHON_VERSION = "3.14.0"

DOCS_DIR = BASE_DIR / "docs" / f"python-{PYTHON_VERSION}"
OUTPUT_DIR = BASE_DIR / "processed"

OUTPUT_FILE = (
    OUTPUT_DIR / f"chunks-{PYTHON_VERSION}.json"
)

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# ==========================================
# 2. SPLIT DOCUMENT INTO SECTIONS
# ==========================================

def extract_sections(file_path):

    text = file_path.read_text(encoding="utf-8")

    lines = text.splitlines()

    sections = []

    current_title = file_path.stem
    current_content = []

    heading_chars = "=-~^\"'+`:#*"

    for i, line in enumerate(lines):

        stripped = line.strip()

        is_heading = (
            i + 1 < len(lines)
            and stripped
            and len(lines[i + 1].strip()) >= len(stripped)
            and len(set(lines[i + 1].strip())) == 1
            and lines[i + 1].strip()[0] in heading_chars
        )

        if is_heading:

            content = "\n".join(current_content).strip()

            if content:
                sections.append({
                    "section": current_title,
                    "text": content
                })

            current_title = stripped
            current_content = []

        else:
            current_content.append(line)

    content = "\n".join(current_content).strip()

    if content:
        sections.append({
            "section": current_title,
            "text": content
        })

    return sections


# ==========================================
# 3. SPLIT LARGE SECTIONS INTO CHUNKS
# ==========================================

def create_chunks(text):

    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):

            split_point = text.rfind(" ", start, end)

            if split_point > start:
                end = split_point

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


# ==========================================
# 4. PROCESS ALL RST DOCUMENTS
# ==========================================

def main():

    if not DOCS_DIR.exists():
        raise FileNotFoundError(
            f"Documentation folder not found: {DOCS_DIR}"
        )

    rst_files = sorted(DOCS_DIR.rglob("*.rst"))

    if not rst_files:
        raise FileNotFoundError(
            f"No RST files found inside {DOCS_DIR}"
        )

    all_chunks = []

    for file_path in rst_files:

        print(f"\nProcessing: {file_path}")

        sections = extract_sections(file_path)

        for section_data in sections:

            text_chunks = create_chunks(
                section_data["text"]
            )

            for chunk_text in text_chunks:

                all_chunks.append({
                    "text": chunk_text,
                    "section": section_data["section"],
                    "source": file_path.name,
                    "version": PYTHON_VERSION
                })

        print(
            f"Sections found: {len(sections)}"
        )

    # ======================================
    # 5. SAVE CHUNKS
    # ======================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n================================")
    print("DOCUMENT CHUNKING COMPLETED")
    print("================================")

    print(f"Python Version: {PYTHON_VERSION}")
    print(f"Documents processed: {len(rst_files)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Saved at: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
