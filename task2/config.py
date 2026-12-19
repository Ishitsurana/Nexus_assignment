"""Configuration for Task 2 Investigation Agent."""

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
TASK2_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")


@dataclass(frozen=True)
class Task2Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("TASK2_GROQ_MODEL", "openai/gpt-oss-20b")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    data_dir: Path = TASK2_DIR / "data"
    index_dir: Path = TASK2_DIR / "data" / "index"
    chunk_size: int = 600
    chunk_overlap: int = 100
    max_agent_steps: int = 12


settings = Task2Settings()
