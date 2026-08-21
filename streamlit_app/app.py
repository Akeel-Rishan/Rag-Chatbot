import sys
from pathlib import Path

# Redirect execution to the main RAG basics app.py
current_dir = Path(__file__).resolve().parent
parent_app = current_dir.parent / "app.py"

with open(parent_app, "r", encoding="utf-8") as f:
    code = f.read()

exec(compile(code, str(parent_app), 'exec'), globals())
