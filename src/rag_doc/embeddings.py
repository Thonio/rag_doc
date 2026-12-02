from pathlib import Path

from sentence_transformers import SentenceTransformer, util

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(texts: list[str]):
    return model.encode(texts)


if __name__ == "__main__":
    from rag_doc.chuncking import load_text, split_into_chunks

    chunks = split_into_chunks(load_text(DATA_DIR / "notes.txt"))
    chunk_vectors = embed(chunks)
    print(f"Vector shape: {chunk_vectors.shape}")

    question = "When can I eat lunch?"
    question_vector = embed([question])

    scores = util.cos_sim(question_vector, chunk_vectors)[0].tolist()
    for chunk, score in zip(chunks, scores):
        print(f"{score:.2f} {chunk}")
