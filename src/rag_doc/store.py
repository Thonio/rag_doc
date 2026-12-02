from pathlib import Path

import chromadb
from chromadb import Metadata

from rag_doc.chuncking import load_text, split_into_chunks
from rag_doc.embeddings import embed

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_DIR = Path(__file__).resolve().parent.parent.parent / "chroma_db"  # project root

client = chromadb.PersistentClient(path=str(DB_DIR))
collection = client.get_or_create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"},
)


def index_file(path: str | Path) -> int:
    source = str(path)  # Chroma metadata only accepts plain values, not Path objects
    chunks = split_into_chunks(load_text(path))
    vectors = embed(chunks).tolist()
    ids = [f"{source}-{i}" for i in range(len(chunks))]
    metadatas: list[Metadata] = [{"source": source} for _ in chunks]

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=vectors,
        metadatas=metadatas,
    )
    return len(chunks)


def search(question: str, k: int = 3) -> list[dict]:
    question_vector = embed([question]).tolist()
    result = collection.query(query_embeddings=question_vector, n_results=k)

    # Chroma types these fields as optional, so check them before indexing
    documents = result["documents"]
    metadatas = result["metadatas"]
    distances = result["distances"]
    if documents is None or metadatas is None or distances is None:
        return []

    hits = []
    for text, meta, distance in zip(documents[0], metadatas[0], distances[0]):
        hits.append({"text": text, "source": meta["source"], "score": 1 - distance})
    return hits


if __name__ == "__main__":
    count = index_file(DATA_DIR / "notes.txt")
    print(f"Indexed {count} chunks")

    for hit in search("When can I eat lunch?"):
        print(f"{hit['score']:.2f} [{hit['source']}] {hit['text']}")
