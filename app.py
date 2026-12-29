from functools import lru_cache
from fastapi import FastAPI
from pydantic import BaseModel, Field
from rag import answer, build_store, default_embeddings

app = FastAPI(title="Documentation Q&A Assistant")

@lru_cache
def store():
    return build_store(default_embeddings())

class Query(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.post("/ask")
def ask(q: Query):
    return answer(store(), q.question)
