"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(BASE_DIR / "twiggy_genie_v1")))
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(BASE_DIR / "data" / "twiggy.db")))

ORDER_STAGE_SECONDS = float(os.getenv("ORDER_STAGE_SECONDS", "12"))
CONFIRMATION_TTL_SECONDS = int(os.getenv("CONFIRMATION_TTL_SECONDS", "300"))
HIGH_VALUE_THRESHOLD_INR = int(os.getenv("HIGH_VALUE_THRESHOLD_INR", "2000"))

AGENT_MODE = os.getenv("AGENT_MODE", "auto").strip().lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()

# Representative city centers (derived from dataset averages) for default user coordinates
CITY_COORDS: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9680, 77.5871),
    "Chennai": (13.0689, 80.2747),
    "Delhi": (28.6225, 77.2146),
    "Hyderabad": (17.3892, 78.4804),
    "Mumbai": (19.0590, 72.8782),
    "Pune": (18.5116, 73.8745),
}

DEFAULT_ADDRESS_BY_CITY: dict[str, str] = {
    "Bengaluru": "12th Main, Indiranagar, Bengaluru",
    "Chennai": "T. Nagar, Chennai",
    "Delhi": "Connaught Place, New Delhi",
    "Hyderabad": "Banjara Hills, Hyderabad",
    "Mumbai": "Bandra West, Mumbai",
    "Pune": "Koregaon Park, Pune",
}

CANONICAL_CITIES = list(CITY_COORDS.keys())
