"""Evidence retrieval from Semantic Scholar and OpenAlex (both free)."""
import asyncio
import re

import httpx

from . import config

S2_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
OA_URL = "https://api.openalex.org/works"


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def _clean_doi(d: str | None) -> str:
    return (d or "").replace("https://doi.org/", "").lower()


def _rebuild_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


async def search_semantic_scholar(client, query, limit):
    headers = {"x-api-key": config.S2_API_KEY} if config.S2_API_KEY else {}
    params = {
        "query": query,
        "limit": limit,
        "fields": "title,abstract,year,authors,citationCount,externalIds,url,venue",
    }
    try:
        r = await client.get(S2_URL, params=params, headers=headers, timeout=25)
        if r.status_code != 200:
            return []
        data = r.json().get("data") or []
    except (httpx.HTTPError, ValueError):
        return []
    out = []
    for p in data:
        ext = p.get("externalIds") or {}
        out.append({
            "title": p.get("title") or "",
            "abstract": p.get("abstract") or "",
            "year": p.get("year"),
            "authors": [a.get("name", "") for a in (p.get("authors") or [])][:4],
            "venue": p.get("venue") or "",
            "citations": p.get("citationCount") or 0,
            "doi": _clean_doi(ext.get("DOI")),
            "url": p.get("url") or "",
            "source": "Semantic Scholar",
            "openalex_id": "",
            "references": [],
        })
    return out


async def search_openalex(client, query, limit):
    params = {"search": query, "per-page": limit, "filter": "has_abstract:true"}
    if config.CONTACT_EMAIL:
        params["mailto"] = config.CONTACT_EMAIL
    try:
        r = await client.get(OA_URL, params=params, timeout=25)
        if r.status_code != 200:
            return []
        data = r.json().get("results") or []
    except (httpx.HTTPError, ValueError):
        return []
    out = []
    for w in data:
        loc = (w.get("primary_location") or {}).get("source") or {}
        doi = _clean_doi(w.get("doi"))
        out.append({
            "title": w.get("title") or "",
            "abstract": _rebuild_abstract(w.get("abstract_inverted_index")),
            "year": w.get("publication_year"),
            "authors": [(a.get("author") or {}).get("display_name", "")
                        for a in (w.get("authorships") or [])][:4],
            "venue": loc.get("display_name") or "",
            "citations": w.get("cited_by_count") or 0,
            "doi": doi,
            "url": f"https://doi.org/{doi}" if doi else (w.get("id") or ""),
            "source": "OpenAlex",
            "openalex_id": w.get("id") or "",
            "references": w.get("referenced_works") or [],
        })
    return out


async def retrieve(client: httpx.AsyncClient, queries: list[str], max_papers: int) -> list[dict]:
    per = max(5, max_papers // 2)
    tasks = []
    for q in queries:
        tasks.append(search_semantic_scholar(client, q, per))
        tasks.append(search_openalex(client, q, per))
    batches = await asyncio.gather(*tasks)

    # Round-robin across result lists so every query/source contributes, then de-duplicate.
    merged, seen = [], {}
    depth = max((len(b) for b in batches), default=0)
    for i in range(depth):
        for b in batches:
            if i >= len(b):
                continue
            p = b[i]
            if not p["title"]:
                continue
            key = p["doi"] or _norm_title(p["title"])
            if key in seen:
                old = seen[key]
                if not old["abstract"] and p["abstract"]:
                    old["abstract"] = p["abstract"]
                if not old["openalex_id"] and p["openalex_id"]:
                    old["openalex_id"], old["references"] = p["openalex_id"], p["references"]
                old["citations"] = max(old["citations"], p["citations"])
                continue
            seen[key] = p
            merged.append(p)
    with_abs = [p for p in merged if len(p["abstract"]) > 80]
    return with_abs[:max_papers]
