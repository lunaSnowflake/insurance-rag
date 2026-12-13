"""Load API keys from a .env file into the environment, with or without python-dotenv installed.

Format: one KEY=value per line (an optional leading `export `, optional quotes, # comments). Values already set in the shell win,
so `export KEY=...` still overrides the file. Searches the current folder, then the repo root. Never commit .env."""
import os
from pathlib import Path


def load_env(names=(".env",)):
    try:
        from dotenv import load_dotenv
        for n in names:
            load_dotenv(n, override=False)
            load_dotenv(Path(__file__).resolve().parents[2] / n, override=False)
        return
    except ImportError:
        pass
    for n in names:
        for p in (Path(n), Path(__file__).resolve().parents[2] / n):
            if p.is_file():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.removeprefix("export ").split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip("'\""))