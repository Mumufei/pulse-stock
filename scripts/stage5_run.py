# -*- coding: utf-8 -*-
"""Thin Stage 5 entry point -> stage5.run.main."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage5.run import main

if __name__ == "__main__":
    main()
