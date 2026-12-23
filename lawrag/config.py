import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS = ROOT / "documents"
DATA = ROOT / "data"
PLACEHOLDER = "your-key-here"


def load():
    # Real environment variables win over .env
    load_dotenv(ROOT / ".env")
    if os.environ.get("ANTHROPIC_API_KEY", "").strip() in ("", PLACEHOLDER):
        # Drop the placeholder, so the SDK can find another sign-in or say none is set
        os.environ.pop("ANTHROPIC_API_KEY", None)


def sources():
    """The document list: id, title, type and where each one came from."""
    path = DOCUMENTS / "sources.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def phone():
    """(public address, Twilio token), or None when the phone line is off."""
    url = os.environ.get("PUBLIC_URL", "").strip().rstrip("/")
    token = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    return (url, token) if url and token else None
