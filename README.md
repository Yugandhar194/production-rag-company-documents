# Production RAG Q&A over Company Documents

A runnable reference implementation of a permission-aware hybrid Retrieval-Augmented Generation (RAG) system. It ingests PDF, DOCX, TXT and Markdown files; preserves Markdown heading context; indexes chunks in ChromaDB; combines semantic retrieval with BM25 using Reciprocal Rank Fusion (RRF); applies document ACLs before retrieved content reaches the answer generator; returns citations; and writes per-answer traces.

> **Dataset notice:** The included Northstar Labs sample documents use fictional company information and synthetic training data. Never put real confidential company files in a public repository. This is an educational reference implementation, not a security-certified production service.

## Architecture

1. Ingestion loads supported files and adjacent `*.meta.json` ACL sidecars, then chunks by Markdown heading/paragraph boundaries.
2. Embeddings are generated with `all-MiniLM-L6-v2` and stored in persistent ChromaDB.
3. Authorization is fail-closed: missing or malformed ACL metadata defaults to executive-only. Semantic and BM25 retrieval operate only on authorized chunks.
4. Semantic and BM25 rankings are combined using Reciprocal Rank Fusion (RRF).
5. The QA engine uses OpenAI when `OPENAI_API_KEY` is configured and deterministic extractive mode otherwise. Low-evidence questions are refused.
6. JSON traces record the role, access decision, retrieved authorized chunk scores, prompt representation, citations and latency.
7. A 30-question evaluation set includes answerable, unanswerable and permission-trap cases. GitHub Actions runs tests and retrieval/security evaluations.

## Setup

Use Python 3.10 or 3.11 (3.11 recommended).

```bash
git clone https://github.com/Yugandhar194/production-rag-company-documents.git
cd production-rag-company-documents
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` only if you want LLM-generated answers. Never commit secrets.

## Run

```bash
python rag_pipeline.py --ingest --data-dir data
python qa_engine.py --question "What is the daily meal limit for business travel?" --role employee
pytest -q tests
python evals/run_evals.py
```

The response includes `question`, `user_role`, `answer`, `citations`, `grounded` and `trace_id`. Local traces are written to `traces/`.

## Repository layout

- `rag_pipeline.py`: document loading, heading-aware chunking, ACL filtering, embeddings, ChromaDB and hybrid retrieval.
- `qa_engine.py`: grounded answer generation, citations, refusals and trace logging.
- `data/`: synthetic department documents and ACL sidecars.
- `evals/`: evaluation questions and retrieval/security metrics runner.
- `tests/`: unit tests for chunking and authorization defaults.
- `notebooks/`: retrieval and chunking experiments.
- `results/`: evaluation metric definitions and measured-result placeholders.
- `.github/workflows/`: CI workflow.

## Evaluation honesty

The evaluation runner reports retrieval Recall@5, MRR, retrieval latency p50/p95 and permission leak rate. It fails on permission leaks, Recall@5 below 0.80 or MRR below 0.70. Answer correctness, citation precision, faithfulness and end-to-end latency require a separate labeled evaluation; do not present target values as measured results.

## Security limitations

- The caller currently supplies `user_role`; production must authenticate users and derive roles from a trusted identity provider.
- Relevance thresholds need calibration on representative data; production should add claim-level evidence verification and adversarial tests.
- Traces can contain prompts and authorized excerpts; protect them with access controls and retention policies.
- Scanned PDFs need OCR. Complex PDF layouts and tables may need specialized extraction.
- Local ChromaDB is for the demo; production needs managed storage, backups, encryption and operational monitoring.

All sample company data is fictional.