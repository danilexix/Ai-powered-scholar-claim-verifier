"""Run `python check_llm.py` to test your API key and model."""
import asyncio
import httpx
from backend import config, llm

async def main():
    key = config.LLM_API_KEY.strip()
    print("Key loaded:", "yes" if key else "NO - check that .env is in this folder")
    print("Provider:", config.LLM_BASE_URL)
    if not key:
        return
    h = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(timeout=90) as c:
        ids = await llm.discover(c, h)
        print(f"The provider lists {len(ids)} usable chat models. Testing...\n")
        working = []
        for m in dict.fromkeys([config.LLM_MODEL, *config.FALLBACK_MODELS, *ids[:6]]):
            r = await c.post(f"{config.LLM_BASE_URL}/chat/completions", headers=h, json={
                "model": m, "max_tokens": 400, "messages": [{"role": "user", "content": "Say OK"}]})
            ok = r.status_code == 200 and (r.json()["choices"][0]["message"].get("content") or "").strip()
            print(f"{'WORKS ' if ok else 'failed'}  {m}  (HTTP {r.status_code})" + ("" if ok else "  " + r.text[:120]))
            if ok:
                working.append(m)
        print("\nNext step:", f"LLM_MODEL={working[0]}  (put this in .env if it differs)" if working
              else "No model worked. Send me this output.")

asyncio.run(main())
