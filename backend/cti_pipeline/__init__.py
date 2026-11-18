"""CTI data pipeline: converters, unification, datasets and loaders."""

from pathlib import Path

# Load API keys and passwords from backend/.env (see .env.example) before any
# converter or config module reads them. Variables already set in the shell win.
try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv missing: fall back to the shell environment
    pass
else:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
