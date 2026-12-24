"""Launcher for the desktop application.

The network guard is installed BEFORE Qt and the models are loaded, so it
covers the whole lifetime of the process. The application opens no port: it is
a native window that calls the RAG pipeline in-process.

    python run_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from edgedoc import netguard  # noqa: E402
from edgedoc.config import load_config  # noqa: E402

cfg = load_config()
if cfg.security.netguard:
    netguard.activate()

import app  # noqa: E402  (imports Qt; must come after the guard)

if __name__ == "__main__":
    sys.exit(app.main(cfg))
