# AI-Powered Scholarly Claim Verifier

Enter a claim. An AI agent searches Semantic Scholar and OpenAlex, reads each abstract, labels every paper
as supporting, contradicting or neutral, and returns a verdict with a citation map.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env             # then paste your Groq key after LLM_API_KEY=
uvicorn backend.main:app --reload
```

Open http://127.0.0.1:8000

## How it works

| Step | Module | What happens |
|------|--------|--------------|
| 1. Parse | `verifier.parse_claim` | LLM restates the claim and proposes up to 3 search queries |
| 2. Retrieve | `retrieval.py` | Semantic Scholar + OpenAlex searched in parallel, merged, de-duplicated by DOI/title |
| 3. Classify | `verifier.classify` | LLM labels each abstract supports / contradicts / neutral, quoting a sentence |
| 4. Check | `verifier.classify` | The quote must appear word for word in the abstract, otherwise confidence is halved |
| 5. Verdict | `verifier.aggregate` | Confidence- and citation-weighted vote gives Supported, Contradicted, Mixed or Insufficient |
| 6. Map | `frontend/index.html` | Claim at the centre, papers around it by stance, dashed lines for citations between them |

Results are cached in `cache.db` (SQLite) for 72 hours. Change the model with `LLM_MODEL` in `.env`. Any OpenAI-compatible provider works by changing `LLM_BASE_URL`.

## Limitations (good material for your Chapter 5)

- Judges abstracts only, not full papers.
- Free APIs have rate limits; add `SEMANTIC_SCHOLAR_API_KEY` and `CONTACT_EMAIL` for better throughput.
- Citation edges only appear where OpenAlex lists one retrieved paper among another's references.
- An LLM can misread nuance, so the interface shows its quoted evidence for you to check.
