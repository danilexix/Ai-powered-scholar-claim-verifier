import os
from dotenv import load_dotenv

load_dotenv()

# Any OpenAI-compatible provider works (Groq by default).
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
FALLBACK_MODELS = [m.strip() for m in os.getenv("FALLBACK_MODELS", "llama-3.1-8b-instant").split(",") if m.strip()]
LLM_MIN_TOKENS = int(os.getenv("LLM_MIN_TOKENS", "600"))   # raise to 1500+ for "thinking" models
LLM_CONCURRENCY = int(os.getenv("LLM_CONCURRENCY", "3"))

S2_API_KEY = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "")
CACHE_DB = os.getenv("CACHE_DB", "cache.db")
CACHE_TTL_HOURS = int(os.getenv("CACHE_TTL_HOURS", "72"))
