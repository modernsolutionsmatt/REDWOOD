"""
REDWOOD Realtime Core (Local, $0) — v1.2 (Ollama compatibility fix)

Fixes your error:
  502 ... 404 Not Found for http://localhost:11434/v1/chat/completions

Cause:
  Your Ollama build exposes /api/chat (default), but NOT the OpenAI-compatible /v1/chat/completions route.

What v1.2 does:
  - Tries /v1/chat/completions first (newer Ollama)
  - If 404/405, automatically falls back to /api/chat (default Ollama)
  - Adds /api/llm_health to test Ollama quickly
  - Produces clearer actionable errors (Ollama not running / model missing)

RUN:
  cd ~/Downloads
  python3 -m pip install -U fastapi uvicorn httpx feedparser python-dateutil
  python3 -m uvicorn redwood_core_server_v12:app --app-dir ~/Downloads --host 127.0.0.1 --port 8012

Ollama setup (if needed):
  - Install Ollama
  - Ensure it's running (Ollama app open OR: `ollama serve`)
  - Pull a model once: `ollama pull llama3.2`
"""

from __future__ import annotations

import os
import time
import asyncio
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse

# Optional deps (don't hard-crash if missing)
try:
    import feedparser  # type: ignore
except Exception:
    feedparser = None  # type: ignore

try:
    from dateutil import parser as dtparse  # type: ignore
except Exception:
    dtparse = None  # type: ignore

APP_VERSION = "REDWOOD_CORE_1.2"
SEC_UA = os.getenv("SEC_USER_AGENT", "RedwoodCore contact@example.com")
# Prefer 127.0.0.1 to avoid any localhost resolution oddities
OLLAMA_BASE = os.getenv("OLLAMA_BASE", "http://127.0.0.1:11434").rstrip("/")

app = FastAPI(title="Redwood Realtime Core", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local tool
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Caches
# ---------------------------
_cik_cache: Dict[str, str] = {}
_cik_cache_loaded_at: float = 0.0
_news_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}
_insight_cache: Dict[str, Tuple[float, str, str]] = {}  # symbol -> (ts, provider, text)

# ---------------------------
# Utilities
# ---------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _parse_dt(s: str) -> Optional[datetime]:
    if not s:
        return None
    if dtparse is None:
        return None
    try:
        return dtparse.parse(s)  # type: ignore
    except Exception:
        return None

def _dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for it in items:
        key = (it.get("url") or "")[:240] or (it.get("title") or "")[:240]
        key = key.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out

def _sort_news(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def ts(it):
        d = it.get("published")
        if not d or dtparse is None:
            return 0
        try:
            return dtparse.parse(d).timestamp()  # type: ignore
        except Exception:
            return 0
    return sorted(items, key=ts, reverse=True)

async def _fetch_text(client: httpx.AsyncClient, url: str, headers: Optional[Dict[str, str]] = None, timeout: float = 10.0) -> str:
    r = await client.get(url, headers=headers, timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    return r.text

async def _fetch_json(client: httpx.AsyncClient, url: str, headers: Optional[Dict[str, str]] = None, params: Optional[Dict[str, str]] = None, timeout: float = 10.0) -> Any:
    r = await client.get(url, headers=headers, params=params, timeout=timeout, follow_redirects=True)
    r.raise_for_status()
    return r.json()

# ---------------------------
# SEC: ticker -> CIK mapping
# ---------------------------
async def get_cik_for_ticker(client: httpx.AsyncClient, ticker: str) -> Optional[str]:
    global _cik_cache_loaded_at, _cik_cache
    t = ticker.upper().strip()

    # refresh daily
    if not _cik_cache or (time.time() - _cik_cache_loaded_at) > 24 * 3600:
        url = "https://www.sec.gov/files/company_tickers.json"
        headers = {"User-Agent": SEC_UA, "Accept": "application/json"}
        try:
            data = await _fetch_json(client, url, headers=headers, timeout=12.0)
            tmp = {}
            for _, v in data.items():
                tk = str(v.get("ticker", "")).upper().strip()
                cik = str(v.get("cik_str", "")).strip()
                if tk and cik:
                    tmp[tk] = cik.zfill(10)
            _cik_cache = tmp
            _cik_cache_loaded_at = time.time()
        except Exception:
            return None

    return _cik_cache.get(t)

# ---------------------------
# Quote sources
# ---------------------------
async def tradier_quote(client: httpx.AsyncClient, symbol: str, token: str, env: str) -> Optional[Dict[str, Any]]:
    base = "https://api.tradier.com/v1" if env != "sandbox" else "https://sandbox.tradier.com/v1"
    url = f"{base}/markets/quotes"
    headers = {
        "Authorization": token if token.startswith("Bearer ") else f"Bearer {token}",
        "Accept": "application/json",
    }
    try:
        data = await _fetch_json(client, url, headers=headers, params={"symbols": symbol}, timeout=6.0)
        q = data.get("quotes", {}).get("quote")
        if isinstance(q, list):
            q = q[0] if q else None
        if not isinstance(q, dict):
            return None
        last = q.get("last")
        bid = q.get("bid")
        ask = q.get("ask")
        return {
            "last": float(last) if last is not None else None,
            "bid": float(bid) if bid is not None else None,
            "ask": float(ask) if ask is not None else None,
            "ts": utc_now_iso(),
            "source": "tradier",
        }
    except Exception:
        return None

async def stooq_quote(client: httpx.AsyncClient, symbol: str) -> Optional[Dict[str, Any]]:
    sym = symbol.lower() + ".us"
    url = "https://stooq.com/q/l/"
    try:
        r = await client.get(url, params={"s": sym, "f": "sd2t2ohlcv", "h": "", "e": "csv"}, timeout=10.0)
        r.raise_for_status()
        lines = [ln.strip() for ln in r.text.splitlines() if ln.strip()]
        if len(lines) < 2:
            return None
        header = lines[0].split(",")
        vals = lines[1].split(",")
        m = dict(zip(header, vals))
        close = m.get("Close")
        if close in (None, "N/A"):
            return None
        return {"last": float(close), "bid": None, "ask": None, "ts": utc_now_iso(), "source": "stooq"}
    except Exception:
        return None

# ---------------------------
# News sources
# ---------------------------
async def rss_items(client: httpx.AsyncClient, url: str, source: str, headers: Optional[Dict[str, str]] = None, limit: int = 25) -> List[Dict[str, Any]]:
    if feedparser is None:
        return []
    out: List[Dict[str, Any]] = []
    try:
        txt = await _fetch_text(client, url, headers=headers, timeout=12.0)
        parsed = feedparser.parse(txt)  # type: ignore
        for e in (parsed.entries or [])[:limit]:
            title = getattr(e, "title", "") or ""
            link = getattr(e, "link", "") or ""
            summary = getattr(e, "summary", "") or getattr(e, "description", "") or ""
            published = getattr(e, "published", "") or getattr(e, "updated", "") or ""
            dt = _parse_dt(published)
            out.append({
                "title": title.strip(),
                "url": link.strip(),
                "summary": (summary or "").replace("<br>", " ").replace("\n", " ").strip(),
                "published": (dt.astimezone(timezone.utc).isoformat(timespec="seconds") if dt else None),
                "source": source,
            })
    except Exception:
        return []
    return out

async def gdelt_items(client: httpx.AsyncClient, symbol: str, limit: int = 40) -> List[Dict[str, Any]]:
    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    q = f'{symbol} (stock OR shares OR earnings OR guidance OR downgrade OR upgrade OR "price target")'
    params = {
        "query": q,
        "mode": "ArtList",
        "format": "json",
        "sort": "HybridRel",
        "maxrecords": str(min(250, max(10, limit))),
    }
    try:
        data = await _fetch_json(client, url, params=params, timeout=12.0)
        arts = data.get("articles", []) or []
        out = []
        for a in arts[:limit]:
            title = a.get("title") or ""
            url_ = a.get("url") or ""
            seendate = a.get("seendate") or ""
            src = a.get("sourceCountry") or a.get("sourceCollection") or "gdelt"
            dt = _parse_dt(seendate)
            out.append({
                "title": title.strip(),
                "url": url_.strip(),
                "summary": (a.get("snippet") or "").strip(),
                "published": (dt.astimezone(timezone.utc).isoformat(timespec="seconds") if dt else None),
                "source": f"gdelt:{src}",
            })
        return out
    except Exception:
        return []

async def collect_news(symbol: str) -> List[Dict[str, Any]]:
    sym = symbol.upper().strip()

    # cache 15s
    cached = _news_cache.get(sym)
    if cached and (time.time() - cached[0]) < 15:
        return cached[1]

    yahoo = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={sym}&region=US&lang=en-US"
    google = f"https://news.google.com/rss/search?q={sym}%20stock&hl=en-US&gl=US&ceid=US:en"
    reddit = f"https://www.reddit.com/search.rss?q={sym}%20stock&sort=new"

    async with httpx.AsyncClient() as client:
        cik = await get_cik_for_ticker(client, sym)
        sec = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=8-K&output=atom" if cik else None

        tasks = [
            rss_items(client, yahoo, "yahoo", limit=25),
            rss_items(client, google, "google", limit=25),
            rss_items(client, reddit, "reddit", headers={"User-Agent": "RedwoodCore/1.2"}, limit=25),
            gdelt_items(client, sym, limit=40),
        ]
        if sec:
            tasks.append(rss_items(client, sec, "sec", headers={"User-Agent": SEC_UA}, limit=25))

        lists = await asyncio.gather(*tasks, return_exceptions=True)
        items: List[Dict[str, Any]] = []
        for r in lists:
            if isinstance(r, Exception):
                continue
            items.extend(r)

    items = _dedupe(items)
    items = _sort_news(items)
    items = items[:80]
    _news_cache[sym] = (time.time(), items)
    return items

# ---------------------------
# LLM (Ollama / Groq)
# ---------------------------
def make_vector_prompt(symbol: str, quote: Dict[str, Any], news: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    last = quote.get("last")
    bid = quote.get("bid")
    ask = quote.get("ask")
    px = f"last={last} bid={bid} ask={ask} source={quote.get('source')}"
    ctx = "\n".join([f"- {it.get('title','')}: {str(it.get('summary',''))[:160]}" for it in news[:25]])

    system = f"""You are Syndicate Alpha, an institutional quant AI.
Given {symbol} quote data and recent multi-source headlines, produce:
1) A 3-bullet edge (bias + volatility/IV implications + timing).
2) A 10-vector scan: for each vector below, say "Signal" or "No data" with 1 short clause max.
Vectors:
1 Codebase/GitHub, 2 SEC 8-K, 3 Engineering summits, 4 Supply chain, 5 Niche analysts, 6 Exec verbal slips,
7 PR smokescreen, 8 Game theory, 9 Talent migration, 10 Options IV divergence.
Hard rule: if no evidence, say "No data". No hallucinations. No promises. Be concise.
"""
    user = f"TICKER: {symbol}\nQUOTE: {px}\n\nHEADLINES:\n{ctx}\n"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]

async def _ollama_health(client: httpx.AsyncClient) -> Tuple[bool, str]:
    # Try a couple common endpoints
    for path in ("/api/version", "/api/tags"):
        try:
            r = await client.get(f"{OLLAMA_BASE}{path}", timeout=4.0)
            if r.status_code == 200:
                return True, path
        except Exception:
            continue
    return False, "unreachable"

async def _ollama_has_model(client: httpx.AsyncClient, model: str) -> bool:
    try:
        r = await client.get(f"{OLLAMA_BASE}/api/tags", timeout=6.0)
        if r.status_code != 200:
            return True  # can't verify; don't block
        data = r.json()
        models = data.get("models", []) or []
        want = model.lower().strip()
        for m in models:
            name = str(m.get("name", "")).lower()
            if name == want or name.startswith(want + ":"):
                return True
        return False
    except Exception:
        return True  # don't block

async def llm_ollama(messages: List[Dict[str, str]], model: str = "llama3.2") -> str:
    async with httpx.AsyncClient() as client:
        ok, hint = await _ollama_health(client)
        if not ok:
            return ("OLLAMA OFFLINE: Start Ollama (open the Ollama app or run `ollama serve`). "
                    f"Expected at {OLLAMA_BASE}.")
        if not await _ollama_has_model(client, model):
            return f"MODEL MISSING: Run `ollama pull {model}` then retry."

        # 1) Try OpenAI-compatible route (newer Ollama)
        v1_url = f"{OLLAMA_BASE}/v1/chat/completions"
        try:
            r = await client.post(v1_url, json={"model": model, "messages": messages, "temperature": 0.2}, timeout=60.0)
            if r.status_code in (404, 405):
                raise httpx.HTTPStatusError("v1 route not supported", request=r.request, response=r)
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["message"]["content"]
        except httpx.HTTPStatusError as e:
            # 2) Fallback: default Ollama API
            if e.response is not None and e.response.status_code not in (404, 405):
                raise

        chat_url = f"{OLLAMA_BASE}/api/chat"
        r2 = await client.post(chat_url, json={"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.2}}, timeout=60.0)
        r2.raise_for_status()
        j2 = r2.json()
        msg = j2.get("message", {}) or {}
        return msg.get("content") or ""

async def llm_groq(groq_key: str, messages: List[Dict[str, str]], model: str = "llama-3.3-70b-versatile") -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
    async with httpx.AsyncClient() as client:
        r = await client.post(url, headers=headers, json={"model": model, "messages": messages, "temperature": 0.15}, timeout=60.0)
        r.raise_for_status()
        j = r.json()
        return j["choices"][0]["message"]["content"]

# ---------------------------
# API
# ---------------------------
@app.get("/api/ping")
async def ping():
    return {"ok": True, "version": APP_VERSION, "ts": utc_now_iso(), "feedparser": bool(feedparser), "dateutil": bool(dtparse), "ollama_base": OLLAMA_BASE}

@app.get("/api/llm_health")
async def llm_health():
    async with httpx.AsyncClient() as client:
        ok, hint = await _ollama_health(client)
    return {"ok": ok, "hint": hint, "base": OLLAMA_BASE, "ts": utc_now_iso()}

@app.get("/")
async def home():
    # Serve HTML if placed next to this script
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "THE_PROPHET_v2_REDWOOD_REALTIME_FIX.html"),
        os.path.join(here, "THE_PROPHET_v2_REDWOOD_REALTIME.html"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return FileResponse(p, media_type="text/html")
    return HTMLResponse(
        "<h3>Redwood Core is running.</h3>"
        "<p>API: /api/ping /api/news /api/quote /api/insights /api/llm_health</p>"
    )

@app.post("/api/quote")
async def api_quote(payload: Dict[str, Any]):
    symbol = str(payload.get("symbol", "AMD")).upper().strip()
    token = str(payload.get("tradier_token", "")).strip()
    env = str(payload.get("tradier_env", "prod")).strip()

    async with httpx.AsyncClient() as client:
        q = await tradier_quote(client, symbol, token, env) if token else None
        if not q:
            q = await stooq_quote(client, symbol)
        if not q:
            return JSONResponse({"ok": False, "error": "No quote source returned data."}, status_code=502)
    return {"ok": True, **q}

@app.post("/api/news")
async def api_news(payload: Dict[str, Any]):
    symbol = str(payload.get("symbol", "AMD")).upper().strip()
    try:
        items = await collect_news(symbol)
        return {"ok": True, "items": items, "ts": utc_now_iso()}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=502)

@app.post("/api/insights")
async def api_insights(payload: Dict[str, Any]):
    symbol = str(payload.get("symbol", "AMD")).upper().strip()
    provider = str(payload.get("llm_provider", "ollama")).strip().lower()
    groq_key = str(payload.get("groq_key", "")).strip()
    token = str(payload.get("tradier_token", "")).strip()
    env = str(payload.get("tradier_env", "prod")).strip()
    ollama_model = str(payload.get("ollama_model", "llama3.2")).strip()

    # cache: 12s
    cached = _insight_cache.get(symbol)
    if cached and (time.time() - cached[0]) < 12 and cached[1] == provider:
        return {"ok": True, "text": cached[2], "source": provider, "cached": True, "ts": utc_now_iso()}

    # quote + news
    async with httpx.AsyncClient() as client:
        quote = await tradier_quote(client, symbol, token, env) if token else None
        if not quote:
            quote = await stooq_quote(client, symbol)
        if not quote:
            quote = {"last": None, "bid": None, "ask": None, "ts": utc_now_iso(), "source": "none"}

    news = await collect_news(symbol)
    messages = make_vector_prompt(symbol, quote, news)

    try:
        if provider == "groq":
            if not groq_key:
                text = "LLM Offline: Groq key missing."
                used = "groq"
            else:
                text = await llm_groq(groq_key, messages)
                used = "groq"
        else:
            text = await llm_ollama(messages, model=ollama_model)
            used = "ollama"

        _insight_cache[symbol] = (time.time(), used, text)
        return {"ok": True, "text": text, "source": used, "cached": False, "ts": utc_now_iso()}
    except Exception as e:
        return JSONResponse({"ok": False, "error": f"LLM error: {e}"}, status_code=502)
