"""Core pipeline: parse claim -> retrieve papers -> classify stance -> aggregate verdict."""
import asyncio
import math
import re
import time

import httpx

from . import config, llm, retrieval

STANCE_SYSTEM = (
    "You are a careful research assistant who judges how a paper's abstract relates to a claim. "
    "You only use the abstract you are given. You reply with a single JSON object and nothing else."
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip().lower()


async def parse_claim(client, claim: str):
    prompt = (
        f'Claim: "{claim}"\n\n'
        "Rewrite the claim as one clear, checkable statement and give up to 3 short academic search "
        "queries (3-8 words each, different angles) that would find papers testing it.\n"
        'Reply as JSON: {"claim": "...", "queries": ["...", "..."]}'
    )
    raw = await llm.chat(client, [
        {"role": "system", "content": STANCE_SYSTEM},
        {"role": "user", "content": prompt},
    ], max_tokens=250)
    try:
        data = llm.extract_json(raw)
        queries = [q.strip() for q in data.get("queries", []) if isinstance(q, str) and q.strip()][:3]
        return (data.get("claim") or claim).strip(), queries or [claim]
    except (ValueError, TypeError, AttributeError):
        return claim, [claim]


async def classify(client, sem, claim: str, paper: dict) -> dict:
    prompt = (
        f"Claim: {claim}\n\nPaper title: {paper['title']}\nAbstract: {paper['abstract'][:1800]}\n\n"
        "Does this abstract support the claim, contradict it, or is it neutral/unrelated?\n"
        "Rules:\n"
        '- Use "supports" or "contradicts" only if the abstract directly addresses the claim.\n'
        '- Otherwise answer "neutral".\n'
        "- evidence_sentence must be copied word for word from the abstract (empty string if neutral).\n"
        'Reply as JSON: {"stance": "supports|contradicts|neutral", "confidence": 0.0-1.0, '
        '"evidence_sentence": "...", "reason": "one short sentence"}'
    )
    result = {"stance": "neutral", "confidence": 0.0, "evidence_sentence": "",
              "verified_quote": False, "reason": "", "error": ""}
    async with sem:
        try:
            raw = await llm.chat(client, [
                {"role": "system", "content": STANCE_SYSTEM},
                {"role": "user", "content": prompt},
            ], max_tokens=300)
        except llm.LLMError as e:
            result["error"] = str(e)
            return result
    try:
        d = llm.extract_json(raw)
    except (ValueError, TypeError):
        result["error"] = "unreadable model reply"
        return result

    stance = str(d.get("stance", "neutral")).lower().strip()
    result["stance"] = stance if stance in ("supports", "contradicts", "neutral") else "neutral"
    try:
        conf = max(0.0, min(1.0, float(d.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5
    quote = str(d.get("evidence_sentence") or "").strip()
    # Anti-hallucination check: the quoted sentence must really appear in the abstract.
    result["verified_quote"] = bool(quote) and _norm(quote) in _norm(paper["abstract"])
    result["evidence_sentence"] = quote if result["verified_quote"] else ""
    if result["stance"] != "neutral" and not result["verified_quote"]:
        conf *= 0.5
    result["confidence"] = round(conf, 2)
    result["reason"] = str(d.get("reason") or "").strip()
    return result


def aggregate(evidence: list[dict]) -> dict:
    sup = con = 0.0
    n_sup = n_con = n_neu = 0
    for e in evidence:
        w = e["confidence"] * (1 + 0.25 * min(math.log10(1 + e["citations"]), 3))
        if e["stance"] == "supports":
            sup += w
            n_sup += 1
        elif e["stance"] == "contradicts":
            con += w
            n_con += 1
        else:
            n_neu += 1
    n = n_sup + n_con
    counts = {"supports": n_sup, "contradicts": n_con, "neutral": n_neu}
    if n < 2 or (sup + con) < 0.8:
        return {"label": "insufficient", "confidence": 0.0, "counts": counts}
    ratio = sup / (sup + con)
    margin = abs(ratio - 0.5) * 2
    if ratio >= 0.75:
        label = "supported"
    elif ratio <= 0.25:
        label = "contradicted"
    else:
        label = "mixed"
    if label == "mixed":
        conf = 0.3 + 0.05 * min(n, 8)
    else:
        conf = 0.25 + 0.08 * min(n, 7) + 0.3 * margin
    return {"label": label, "confidence": round(min(conf, 0.95), 2), "counts": counts}


async def summarize(client, claim, verdict, evidence) -> str:
    lines = [f"[{e['id']}] ({e['stance']}) {e['title']} ({e['year']}): {e['reason']}"
             for e in evidence if e["stance"] != "neutral"][:12]
    fallback = (f"{verdict['counts']['supports']} paper(s) support and "
                f"{verdict['counts']['contradicts']} contradict this claim based on retrieved abstracts.")
    if not lines:
        return fallback
    prompt = (
        f"Claim: {claim}\nVerdict: {verdict['label']}\nEvidence:\n" + "\n".join(lines) +
        "\n\nWrite 3-4 plain sentences summarising what the evidence shows and where it conflicts. "
        "Cite papers only as [id] using the ids above. Do not add facts that are not in the list."
    )
    try:
        return (await llm.chat(client, [
            {"role": "system", "content": "You write concise, neutral research summaries."},
            {"role": "user", "content": prompt},
        ], max_tokens=300, temperature=0.2)).strip()
    except llm.LLMError:
        return fallback


async def verify(client: httpx.AsyncClient, claim: str, max_papers: int = 12) -> dict:
    t0 = time.time()
    norm_claim, queries = await parse_claim(client, claim)
    papers = await retrieval.retrieve(client, queries, max_papers)

    sem = asyncio.Semaphore(config.LLM_CONCURRENCY)
    results = await asyncio.gather(*[classify(client, sem, norm_claim, p) for p in papers])
    if papers and all(r["error"] for r in results):
        raise llm.LLMError(results[0]["error"])

    evidence = []
    for i, (p, r) in enumerate(zip(papers, results), start=1):
        evidence.append({
            "id": i, "title": p["title"], "authors": p["authors"], "year": p["year"],
            "venue": p["venue"], "citations": p["citations"], "doi": p["doi"], "url": p["url"],
            "source": p["source"], **{k: r[k] for k in
                ("stance", "confidence", "evidence_sentence", "verified_quote", "reason")},
        })

    # Citation map edges: where OpenAlex shows one retrieved paper citing another.
    by_oa = {p["openalex_id"]: i for i, p in enumerate(papers, start=1) if p["openalex_id"]}
    edges = []
    for i, p in enumerate(papers, start=1):
        for ref in p["references"]:
            if ref in by_oa and by_oa[ref] != i:
                edges.append({"source": i, "target": by_oa[ref]})

    verdict = aggregate(evidence)
    verdict["summary"] = await summarize(client, norm_claim, verdict, evidence) if papers else \
        "No papers with abstracts were found for this claim. Try rewording it."
    return {
        "claim": claim, "normalized_claim": norm_claim, "queries": queries,
        "verdict": verdict, "evidence": evidence, "edges": edges,
        "meta": {"model": config.LLM_MODEL, "papers_read": len(papers),
                 "seconds": round(time.time() - t0, 1)},
    }
