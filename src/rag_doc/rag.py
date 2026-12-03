import os

from dotenv import load_dotenv
from openai import OpenAI

from src.rag_doc.store import search

load_dotenv()

client = OpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["GROQ_API_KEY"],
)

MODEL = "openai/gpt-oss-120b"
MIN_SCORE = 0.25

SYSTEM_PROMPT = (
    "You answer questions using only the context provided. "
    "If the answer is not in the context, say you don't know. "
    "Keep the answer short."
)


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(hit["text"] for hit in hits)
    return f"Context:\n{context}\n\nQuestion: {question}"


def answer(question: str) -> dict:
    hits = [h for h in search(question, k=3) if h["score"] >= MIN_SCORE]

    if not hits:
        return {"answer": "I don't know, I found nothing relevant.", "sources": []}

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, hits)},
        ],
    )
    return {
        "answer": response.choices[0].message.content,
        "sources": sorted({h["source"] for h in hits}),
    }


if __name__ == "__main__":
    result = answer("When can I eat lunch?")
    print(result["answer"])
    print("Sources:", result["sources"])
