from pathlib import Path


def load_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def split_into_chunks(text: str) -> list[str]:
    parts = text.split("\n\n")
    chunks = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            chunks.append(cleaned)
    return chunks


if __name__ == "__main__":
    text = load_text("data/notes.txt")
    chunks = split_into_chunks(text)
    print(f"Number of chunks: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"[{i}] {chunk}")
