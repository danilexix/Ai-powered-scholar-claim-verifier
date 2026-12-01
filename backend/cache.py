import hashlib
import json
import sqlite3
import time
from contextlib import closing

from . import config


def _conn():
    c = sqlite3.connect(config.CACHE_DB)
    c.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT, ts REAL)")
    return c


def make_key(claim: str, max_papers: int) -> str:
    raw = f"{config.LLM_MODEL}|{max_papers}|{claim.strip().lower()}"
    return hashlib.sha256(raw.encode()).hexdigest()


def get(key: str):
    with closing(_conn()) as c:
        row = c.execute("SELECT v, ts FROM cache WHERE k=?", (key,)).fetchone()
    if row and time.time() - row[1] < config.CACHE_TTL_HOURS * 3600:
        return json.loads(row[0])
    return None


def put(key: str, value: dict):
    with closing(_conn()) as c:
        c.execute("REPLACE INTO cache VALUES (?,?,?)", (key, json.dumps(value), time.time()))
        c.commit()
