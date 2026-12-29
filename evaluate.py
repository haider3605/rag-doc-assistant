"""Retrieval hit rate: is the expected file among the top-k chunks?"""
import json
from rag import build_store, default_embeddings

cases = json.load(open("questions.json"))
store = build_store(default_embeddings())
hits = 0
for c in cases:
    found = [d.metadata["source"] for d in store.similarity_search(c["question"], k=2)]
    ok = c["source"] in found
    hits += ok
    print("PASS" if ok else "FAIL", c["question"], found)
print(f"Hit rate: {hits}/{len(cases)}")
