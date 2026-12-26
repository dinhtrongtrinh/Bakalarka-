# Copy this file to config.py and fill in your local settings.
"""Configuration for the Czech customer message generator."""
ACTIVE_PROVIDER = "claude"  # gemini, groq, ollama, openai, claude
SENTENCES_PER_INTENT = 10   # At least 10 messages, distributed across five styles.
MIN_WORDS_PER_MESSAGE = 15  # Each example is a complete customer message.
MAX_WORDS_PER_MESSAGE = 60  # About 1–3 sentences, from a chat message to a short email.

import os
from pathlib import Path

# Set credentials through environment variables or fill in the fallback strings in config.py.

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or ""
GROQ_API_KEY = os.environ.get("GROQ_API_KEY") or ""
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or ""
CLAUDE_API_KEY = os.environ.get("CLAUDE_API_KEY") or ""
CLAUDE_WORKSPACE_ID = os.environ.get("CLAUDE_WORKSPACE_ID") or ""  # Set this if your key requires a workspace ID.

PROVIDERS = {
    "gemini": {
        "model": "gemini-3.8-flash",  # Gemini 2.5 access may vary by project.
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "api_key": GEMINI_API_KEY,
        "requires_key": True,
        "json_mode": True,
    },
    "groq": {
        "model": "llama-3.3-70b-versatile",
        "base_url": "https://api.groq.com/openai/v1",
        "api_key": GROQ_API_KEY,
        "requires_key": True,
        "json_mode": True,
    },
    "ollama": {
        "model": "qwen2.5:7b",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",  # The SDK needs a non-empty key for the local server.
        "requires_key": False,
        "json_mode": True,
    },
    "openai": {
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key": OPENAI_API_KEY,
        "requires_key": True,
        "json_mode": True,
    },
    "claude": {
        "model": "claude-haiku-5-5",
        "base_url": "https://api.anthropic.com/v1/",
        "api_key": CLAUDE_API_KEY,
        "requires_key": True,
        "json_mode": False,  # The Anthropic compatibility endpoint ignores response_format.
        "max_tokens": 8192,
        "default_headers": ({"anthropic-workspace-id": CLAUDE_WORKSPACE_ID}
                            if CLAUDE_WORKSPACE_ID.strip() else {}),
    },
}

ROOT = Path(__file__).resolve().parent
INTENTS_FILE = ROOT / "intents_tree.py"
OUTPUT_DIR = ROOT / "raw"
OVERWRITE = True           # Allow replacing output from the same model.
MAX_GENERATION_ROUNDS = 99999999   # Retry budget for invalid or duplicate messages.
REQUEST_TIMEOUT = 600.0     # Seconds per request, including slower local models.
API_RETRIES = 2             # SDK retries for temporary network or API errors.
REQUEST_PAUSE = 1.0
