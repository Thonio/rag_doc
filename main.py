from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from src.rag_doc.rag import answer
from src.rag_doc.store import DATA_DIR, index_file

app = FastAPI(title="RAG DOC")

DATA_DIR = Path("data").resolve()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


class IngestRequest(BaseModel):
    filename: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(body: IngestRequest):
    relative_path = f"data/{body.filename}"
    file_path = Path(relative_path).resolve()

    if DATA_DIR not in file_path.parents or not file_path.is_file():
        raise HTTPException(status_code=404, detail="File not found")

    count = index_file(relative_path)
    return {"filename": body.filename, "indexed_chunks": count}


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest):
    return answer(body.question)
