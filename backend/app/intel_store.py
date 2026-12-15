"""SQLite local store and CloudBase PostgreSQL REST production store."""
from __future__ import annotations

import json
import hashlib
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import httpx

from app.intel import IntelItem, clean_text


def store_mode() -> str:
    return os.getenv("INTEL_STORE", "sqlite").strip().lower()


def db_path() -> Path:
    configured = os.getenv("STOCK_INTEL_DB_PATH")
    return Path(configured) if configured else Path(__file__).resolve().parents[1] / "data" / "stock_intel.db"


def _connect(path: Path | None = None) -> sqlite3.Connection:
    target = path or db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(target, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""
        CREATE TABLE IF NOT EXISTS stock_intel (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            stock_code TEXT NOT NULL,
            stock_name TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL,
            source_type TEXT NOT NULL DEFAULT 'news',
            source_id TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            raw_content TEXT NOT NULL,
            clean_content TEXT NOT NULL,
            content_kind TEXT NOT NULL DEFAULT 'full_text',
            url TEXT NOT NULL,
            original_pdf_url TEXT NOT NULL DEFAULT '',
            published_at TEXT NOT NULL,
            fetched_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')),
            content_hash TEXT NOT NULL UNIQUE,
            text_hash TEXT NOT NULL DEFAULT '',
            relevance_score REAL NOT NULL DEFAULT 0,
            heat_score REAL NOT NULL DEFAULT 0,
            heat_method TEXT NOT NULL DEFAULT 'freshness_and_relevance_estimate',
            source_metadata TEXT NOT NULL DEFAULT '{}'
        )
    """)
    # Upgrade an earlier classroom prototype SQLite schema in place.
    existing = {row["name"] for row in db.execute("PRAGMA table_info(stock_intel)")}
    additions = {
        "stock_name": "TEXT NOT NULL DEFAULT ''",
        "source_type": "TEXT NOT NULL DEFAULT 'news'",
        "source_id": "TEXT NOT NULL DEFAULT ''",
        "content_kind": "TEXT NOT NULL DEFAULT 'full_text'",
        "original_pdf_url": "TEXT NOT NULL DEFAULT ''",
        "relevance_score": "REAL NOT NULL DEFAULT 0",
        "heat_score": "REAL NOT NULL DEFAULT 0",
        "heat_method": "TEXT NOT NULL DEFAULT 'freshness_and_relevance_estimate'",
        "source_metadata": "TEXT NOT NULL DEFAULT '{}'",
        "text_hash": "TEXT NOT NULL DEFAULT ''",
    }
    for column, declaration in additions.items():
        if column not in existing:
            db.execute(f"ALTER TABLE stock_intel ADD COLUMN {column} {declaration}")
    # Backfill the second dedupe key for databases created before Phase 2 P1.
    # If old rows already share a source/text, retain both records and salt the
    # legacy duplicate's key so the new unique index can be installed safely.
    seen_text_hashes: set[tuple[str, str, str]] = set()
    legacy_rows = db.execute(
        "SELECT id, stock_code, source, clean_content, content_hash, text_hash FROM stock_intel ORDER BY id"
    ).fetchall()
    for row in legacy_rows:
        if row["text_hash"]:
            seen_text_hashes.add((row["stock_code"], row["source"], row["text_hash"]))
            continue
        text_hash = hashlib.md5((row["clean_content"] or "").encode("utf-8")).hexdigest()
        key = (row["stock_code"], row["source"], text_hash)
        if key in seen_text_hashes:
            text_hash = hashlib.md5(f"{text_hash}:{row['content_hash']}".encode("utf-8")).hexdigest()
            key = (row["stock_code"], row["source"], text_hash)
        seen_text_hashes.add(key)
        db.execute("UPDATE stock_intel SET text_hash = ? WHERE id = ?", (text_hash, row["id"]))
    db.execute("CREATE INDEX IF NOT EXISTS stock_intel_stock_published_idx ON stock_intel(stock_code, published_at DESC)")
    db.execute("CREATE INDEX IF NOT EXISTS stock_intel_stock_source_published_idx ON stock_intel(stock_code, source, published_at DESC)")
    db.execute("CREATE UNIQUE INDEX IF NOT EXISTS stock_intel_stock_source_text_hash_idx ON stock_intel(stock_code, source, text_hash)")
    db.execute("""
        CREATE TABLE IF NOT EXISTS stock_intel_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trigger_type TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT NOT NULL,
            status TEXT NOT NULL,
            summary TEXT NOT NULL DEFAULT '{}'
        )
    """)
    db.commit()
    return db


@contextmanager
def _session(path: Path | None = None):
    """Commit/rollback sqlite work and always release the file handle."""
    db = _connect(path)
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    else:
        db.commit()
    finally:
        db.close()


def _pg_config() -> tuple[str, str]:
    env_id = os.getenv("CLOUDBASE_ENV_ID", os.getenv("TCB_ENV", "")).strip()
    api_key = os.getenv("CLOUDBASE_APIKEY", "").strip()
    if not env_id or not api_key:
        raise RuntimeError("CloudBase PG is selected but CLOUDBASE_ENV_ID/CLOUDBASE_APIKEY are not configured")
    return f"https://{env_id}.api.tcloudbasegateway.com/v1/rdb/rest/stock_intel", api_key


def _source_metadata(item: IntelItem) -> dict:
    metadata = dict(item.source_metadata or {})
    if item.original_pdf_url:
        metadata.setdefault("original_pdf_url", item.original_pdf_url)
    return metadata


def _as_record(item: IntelItem) -> dict:
    return {
        "stock_code": item.stock_code,
        "stock_name": item.stock_name,
        "source": item.source,
        "source_type": item.source_type,
        "source_id": item.source_id,
        "title": item.title,
        "raw_content": item.raw_content,
        "clean_content": item.clean_content,
        "content_kind": item.content_kind,
        "url": item.url,
        "original_pdf_url": item.original_pdf_url,
        "published_at": item.published_at,
        "content_hash": item.content_hash,
        "text_hash": item.text_hash,
        "relevance_score": item.relevance_score,
        "heat_score": item.heat_score,
        "heat_method": item.heat_method,
        "source_metadata": _source_metadata(item),
    }


def insert_items(items: Iterable[IntelItem], path: Path | None = None) -> tuple[int, int]:
    rows = list(items)
    if store_mode() == "cloudbase_pg":
        base_url, api_key = _pg_config()
        inserted = 0
        with httpx.Client(timeout=15, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as client:
            for item in rows:
                response = client.post(base_url, json=_as_record(item))
                if response.status_code in (409, 422) and any(code in response.text.lower() for code in ("23505", "duplicate key", "unique constraint", "content_hash", "text_hash")):
                    continue
                response.raise_for_status()
                inserted += 1
        return len(rows), inserted

    inserted = 0
    with _session(path) as db:
        for item in rows:
            cursor = db.execute("""
                INSERT OR IGNORE INTO stock_intel
                (stock_code, stock_name, source, source_type, source_id, title,
                 raw_content, clean_content, content_kind, url, original_pdf_url,
                 published_at, content_hash, text_hash, relevance_score, heat_score, heat_method, source_metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                item.stock_code, item.stock_name, item.source, item.source_type, item.source_id,
                item.title, item.raw_content, item.clean_content, item.content_kind, item.url,
                item.original_pdf_url, item.published_at or "",
                item.content_hash, item.text_hash, item.relevance_score, item.heat_score, item.heat_method,
                json.dumps(_source_metadata(item), ensure_ascii=False),
            ))
            inserted += max(cursor.rowcount, 0)
    return len(rows), inserted


def list_items(
    query: str, limit: int = 50, offset: int = 0, source: str = "all", sort: str = "time", path: Path | None = None
) -> tuple[int, list[dict]]:
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    if store_mode() == "cloudbase_pg":
        base_url, api_key = _pg_config()
        params: dict[str, str | int] = {
            "select": "id,stock_code,stock_name,source,source_type,source_id,title,raw_content,clean_content,content_kind,url,original_pdf_url,published_at,fetched_at,content_hash,text_hash,relevance_score,heat_score,heat_method,source_metadata",
            "stock_code": f"eq.{query}", "limit": limit, "offset": offset,
            "order": {"time": "published_at.desc", "relevance": "relevance_score.desc,published_at.desc", "hot": "heat_score.desc,published_at.desc"}[sort],
        }
        if source != "all":
            params["source"] = f"eq.{source}"
        with httpx.Client(timeout=15, headers={"Authorization": f"Bearer {api_key}"}) as client:
            response = client.get(base_url, params=params)
            response.raise_for_status()
        rows = response.json()
        for row in rows:
            row["stock_name"] = clean_text(row.get("stock_name", ""))
        content_range = response.headers.get("content-range", "")
        try:
            total = int(content_range.rsplit("/", 1)[1])
        except (IndexError, ValueError):
            total = len(rows)
        return total, rows

    sort_sql = {"time": "published_at DESC, id DESC", "relevance": "relevance_score DESC, published_at DESC", "hot": "heat_score DESC, published_at DESC"}[sort]
    where = "stock_code = ?"
    values: list[object] = [query]
    if source != "all":
        where += " AND source = ?"
        values.append(source)
    with _session(path) as db:
        total = db.execute(f"SELECT COUNT(*) FROM stock_intel WHERE {where}", values).fetchone()[0]
        records = db.execute(f"""
            SELECT id, stock_code, stock_name, source, source_type, source_id, title,
                   raw_content, clean_content, content_kind, url, original_pdf_url,
                   published_at, fetched_at, content_hash, text_hash, relevance_score, heat_score,
                   heat_method, source_metadata
            FROM stock_intel WHERE {where} ORDER BY {sort_sql} LIMIT ? OFFSET ?
        """, (*values, limit, offset)).fetchall()
    result = [dict(row) for row in records]
    for row in result:
        row["stock_name"] = clean_text(row.get("stock_name", ""))
        try:
            row["source_metadata"] = json.loads(row["source_metadata"] or "{}")
        except (TypeError, json.JSONDecodeError):
            row["source_metadata"] = {}
    return total, result


def save_run(trigger_type: str, started_at: str, status: str, summary: dict, path: Path | None = None) -> None:
    completed_at = datetime.now(timezone.utc).isoformat()
    if store_mode() == "cloudbase_pg":
        base_url, api_key = _pg_config()
        with httpx.Client(timeout=15, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}) as client:
            response = client.post(
                base_url.rsplit("/", 1)[0] + "/stock_intel_runs",
                json={"trigger_type": trigger_type, "started_at": started_at, "completed_at": completed_at,
                      "status": status, "summary": summary},
            )
            response.raise_for_status()
        return
    with _session(path) as db:
        db.execute("INSERT INTO stock_intel_runs(trigger_type,started_at,completed_at,status,summary) VALUES (?,?,?,?,?)",
                   (trigger_type, started_at, completed_at, status, json.dumps(summary, ensure_ascii=False)))


def last_run(path: Path | None = None) -> dict | None:
    if store_mode() == "cloudbase_pg":
        base_url, api_key = _pg_config()
        params = {"select": "trigger_type,started_at,completed_at,status,summary", "order": "completed_at.desc", "limit": "1"}
        with httpx.Client(timeout=10, headers={"Authorization": f"Bearer {api_key}"}) as client:
            response = client.get(base_url.rsplit("/", 1)[0] + "/stock_intel_runs", params=params)
            response.raise_for_status()
        rows = response.json()
        return rows[0] if rows else None
    with _session(path) as db:
        row = db.execute("SELECT trigger_type,started_at,completed_at,status,summary FROM stock_intel_runs ORDER BY id DESC LIMIT 1").fetchone()
    if not row:
        return None
    result = dict(row)
    try:
        result["summary"] = json.loads(result["summary"] or "{}")
    except json.JSONDecodeError:
        result["summary"] = {}
    return result
