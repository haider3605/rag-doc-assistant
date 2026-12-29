# Documentation Q&A Assistant (RAG)
Answers questions from your own .md/.txt files and cites the source.

## Run (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    export GROQ_API_KEY=your_key     # PowerShell: $env:GROQ_API_KEY="your_key"
    python evaluate.py               # retrieval hit rate
    uvicorn app:app --reload         # open http://127.0.0.1:8000/docs

## How it works
Load files, split into 600-character chunks, embed with all-MiniLM-L6-v2, index in Chroma (in memory),
retrieve the top 4 chunks, and ask the LLM to answer only from them.

## Limits
The sample docs are made-up test data. The hit rate on 3 questions is a smoke test, not a benchmark.
