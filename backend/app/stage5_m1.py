"""Read-only access to the latest Stage-5 M1 offline decision tickets."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DATA_PATH = Path(__file__).resolve().parent / "data" / "stage5_m1_latest.json"
_payload: dict[str, Any] | None = None


class Stage5M1DataError(RuntimeError):
    """Raised when the exported Stage-5 M1 payload is unavailable or invalid."""


def load_payload(force: bool = False) -> dict[str, Any]:
    global _payload
    if _payload is not None and not force:
        return _payload
    try:
        raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise Stage5M1DataError("Stage-5 M1 离线快照文件不存在") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise Stage5M1DataError("Stage-5 M1 离线快照文件无法读取") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("tickets"), dict):
        raise Stage5M1DataError("Stage-5 M1 离线快照格式无效")
    _payload = raw
    return _payload


def get_latest_ticket(stock_code: str) -> dict[str, Any] | None:
    """Return the latest ticket for a normalized six-digit stock code."""
    payload = load_payload()
    ticket = payload["tickets"].get(str(stock_code).zfill(6))
    return ticket if isinstance(ticket, dict) else None


def get_meta() -> dict[str, Any]:
    return dict(load_payload().get("meta") or {})


def reset_cache() -> None:
    """Test helper: force the next access to re-read the JSON file."""
    global _payload
    _payload = None
