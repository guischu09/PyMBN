import os

# Figures are only written to files: use the non-interactive backend so no Tk window or thread is involved.
os.environ.setdefault("MPLBACKEND", "Agg")

from src.cli import app

if __name__ == "__main__":
    app()
