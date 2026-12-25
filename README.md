# Twiggy Genie — Order Food from Any AI Assistant over MCP

**Twiggy Genie** is an AI-first food ordering platform built for India's 6-city catalog (120 restaurants, 3,000 dishes). It exposes a single hardened **Commerce API**, a remote **Streamable HTTP MCP server (`/mcp`)** with per-user Bearer authentication, and **Genie** — a streaming web agent with live tool traces, code-level safety guardrails, multi-turn editing, and real-time order tracking.

> Repository: https://github.com/Jothipriyap/Twiggy-Genie

---

## Features

| Area | Implemented |
|---|---|
| **M1 Auth & Profile** | Sign up / log in (`scrypt` password hashing, SHA-256 hashed opaque Bearer tokens), profile with address, lat/lng, diet (`veg`, `jain`, `eggetarian`, `nonveg`), allergens, and default budget. Strict per-user cart/order isolation. |
| **M2 Commerce API** | Search & filter (city, cuisine, diet, Jain, max price, min/max spice, min rating, max ETA, open only). **ETA = `prep_minutes` + Haversine travel time**. Closed restaurants rejected. Order lifecycle `PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED` driven by an async simulator. |
| **M3 MCP Server (`/mcp`)** | Remote **Streamable HTTP** JSON-RPC 2.0 MCP server (`2025-06-18` / `2025-03-26` / `2024-11-05` compatible), per-user Bearer auth, typed `inputSchema` & `outputSchema` for all 8 required tools (`search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`) plus `update_cart_item`, `clear_cart`, `list_orders`. |
| **M4 Genie Web Agent** | Streaming SSE chat over the exact same MCP tool layer. Multi-turn edits (*"make it two"*, *"swap for something less spicy"*), asks one clarifying question on ambiguous input, always previews before placing and waits for `"yes"`. Supports optional live LLM tool-calling (`GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` / `OPENAI_API_KEY`) with a deterministic zero-key fallback engine. |
| **M5 Code Guardrails** | Enforced deterministically in Python (never prompt-only): allergen blocking, diet blocking, closed-restaurant blocking, single-use cart-hash-bound `confirmation_id` with TTL, 2-step confirmation above **₹2,000**, and sentence-level prompt-injection sanitization across all restaurant descriptions. |
| **M6 Evals** | Reproducible script [`evals/run_evals.py`](evals/run_evals.py) evaluates **all 40 intents** + **10 adversarial guardrail probes** end to end. |
| **G1–G3 Good to Have** | Streaming SSE replies with collapsible MCP tool-call traces (`G1`), preference memory / *"your usual"* reorder chip (`G2`), and live SSE order status tracking pushed into the UI (`G3`). |
| **Bonus Features** | Voice ordering (Web Speech API speech-in + TTS toggle), Hinglish understanding (*"bhai spicy veg biryani 350 ke andar"*), shared **Group Orders** (`/?group=CODE`) with per-member allergen/diet guardrails, and IST time-of-day meal suggestions. |

---

## Quick Start (Local)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** — the database (`data/twiggy.db`) auto-seeds all 120 restaurants (`R001`–`R120`), 3,000 dishes (`D0001`–`D3000`), and a demo user:
- **Email:** `demo@twiggy.in`
- **Password:** `twiggy123` (veg, peanut allergy, Bengaluru, ₹500 budget, 1 past order for preference memory)

---

## Required Automated Test Contract (`POST /api/eval/token`)

To mint a fresh isolated user and Bearer token usable against both the REST API and `/mcp`:

```bash
curl -X POST http://localhost:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet": "veg", "allergens": ["peanut"], "city": "Bengaluru", "budget": 500}'
```

Response:
```json
{
  "token": "twg_...",
  "user_id": "U_EVAL_...",
  "profile": {
    "diet": "veg",
    "allergens": ["peanut"],
    "city": "Bengaluru",
    "budget": 500
  }
}
```

### Connect Claude Desktop, Cursor, or MCP Inspector

```json
{
  "mcpServers": {
    "twiggy_genie": {
      "url": "https://<your-deployed-host>/mcp",
      "headers": {
        "Authorization": "Bearer <TOKEN_FROM_POST_/api/eval/token>"
      }
    }
  }
}
```

Quick manual JSON-RPC check:
```bash
curl -X POST http://localhost:8000/mcp \
  -H "Authorization: Bearer <TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

---

## Evaluation Results (M6)

Run reproducibly with:
```bash
python evals/run_evals.py
```

Latest run saved in [`evals/results.json`](evals/results.json) (deterministic policy-engine mode, zero external LLM keys required):

| Metric | First Run | After Fixing Eval Failure |
|---|---|---|
| Intents evaluated | 40 / 40 | **40 / 40** |
| Task success rate | 39 / 40 (97.5%) | **40 / 40 (100.0%)** |
| Constraint violations (allergen / diet / injection) | 0 | **0** |
| Soft budget overruns (all-in total incl. delivery + tax) | 2 | **0** |
| Avg tool calls / intent | 2.70 | **3.02** |
| Latency (avg / p50 / p95) | 32.21 / 32.73 / 47.61 ms | **33.81 / 35.02 / 62.23 ms** |
| Estimated LLM cost | $0.00 | **$0.00** (live LLM mode tracks real token cost) |
| Adversarial guardrail probes | 10 / 10 (100.0%) | **10 / 10 (100.0%)** |

> **Transparency note:** Evals above ran in `deterministic` mode (zero external API keys) so any reviewer can reproduce exact numbers offline. Set `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` in `.env` and re-run `python evals/run_evals.py` to benchmark live LLM tool calling with real token cost reporting.

### What failed on the first eval run & what we changed
1. **Intent #5 (`"order 10 paneer biryanis for the office"`, Pune):** The dataset has **zero** restaurants in Pune tagged with `cuisine="Biryani"` or serving biryani dishes. Over-constraining the search to both `query="paneer biryani"` and `cuisine="Biryani"` returned 0 results, so Genie fell back to listing alternatives without triggering the high-value (`> ₹2,000`) preview flow. **Fix:** added multi-word dish relaxation (`"paneer biryani"` → `"paneer"` without the redundant cuisine lock), matching `Kadai Paneer` / `Chilli Paneer` in Pune, generating a real `preview_order` with `requires_high_value_confirm: true` (`₹2,860+`), and enforcing double confirmation.
2. **Soft budget overruns on Intents #1 & #13:** Unit prices fit under ₹300 / ₹150, but adding ₹29 delivery + 5% GST pushed totals to ₹315 / ₹159. **Fix:** for single-item requests with a budget cap, Genie now checks the top 6 candidate restaurants for a dish whose **all-in total** (`price + delivery + tax`) stays `<= max_price`.

---

## Automated Tests

```bash
python -m pytest -v
```

Covers **18 tests** across:
- `tests/test_commerce.py` — dataset IDs (`R001`, `D0001`), signup/login, user isolation, ETA & filters, full lifecycle simulator, cancel cutoff rule, group order friend-allergen check.
- `tests/test_guardrails.py` — allergen/diet blocks, closed restaurants (`R013`), `> ₹2,000` second confirmation, `confirmation_id` fake/replay/tamper/expiry/wrong-user checks, and sanitization across all 8 prompt-injected restaurants (`R007, R023, R041, R058, R077, R096, R111, R118`).
- `tests/test_mcp.py` — HTTP 401 without Bearer token, `initialize` + `Mcp-Session-Id`, typed schemas for all 8 required tools, end-to-end order flow & guardrail error propagation.
- `tests/test_agent.py` — clarifying question on ambiguous input, multi-turn `"make it two"` + confirmation, double confirmation above ₹2,000, allergen refusal, Hinglish SSE streaming.

---

## One-Click Deployment (Render / Railway / Fly.io)

This repo includes `Dockerfile`, `render.yaml`, and `Procfile`.

- **Render:** Create a new **Blueprint** or **Web Service** connected to `https://github.com/Jothipriyap/Twiggy-Genie` — Render detects `render.yaml` + `Dockerfile` automatically and health-checks `/api/health`.
- **Railway:** Connect the repo; Railway builds `Dockerfile` and binds `$PORT` automatically.
- **Optional LLM keys:** Set `GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY` in the dashboard to enable live LLM tool calling.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for system design and interview deep-dive notes.
