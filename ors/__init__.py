"""OR Studio - Operations Research system with an LLM modelling assistant."""
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # python-dotenv optional
    pass

__version__ = "1.0.0"
