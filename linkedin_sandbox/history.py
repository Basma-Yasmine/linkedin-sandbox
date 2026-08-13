"""Local profile and score history storage."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from linkedin_sandbox.config import load_config

DEFAULT_HISTORY_PATH = Path("runs/sandbox_history.sqlite3")
LEGACY_HISTORY_PATH = Path("runs/sandbox_history.json")


@dataclass(frozen=True)
class HistoryStats:
    profile: str
    count: int
    average_reward: float
    best_reward: float | None
    latest_created_at: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "count": self.count,
            "average_reward": self.average_reward,
            "best_reward": self.best_reward,
            "latest_created_at": self.latest_created_at,
        }


class HistoryStore:
    def __init__(
        self,
        path: Path = DEFAULT_HISTORY_PATH,
        *,
        max_records: int | None = None,
        legacy_json_path: Path | None = LEGACY_HISTORY_PATH,
    ) -> None:
        self.path = path
        self.max_records = max_records or load_config().history_max_records
        self.legacy_json_path = legacy_json_path
        self._lock = threading.Lock()
        self._initialized = False

    def save_score(self, *, profile: str, scenario: dict[str, Any], result: dict[str, Any], label: str) -> dict[str, Any]:
        with self._lock:
            self._initialize_unlocked()
            record = {
                "id": uuid.uuid4().hex,
                "created_at": int(time.time()),
                "profile": normalize_profile(profile),
                "label": label or "Draft",
                "scenario": {
                    "action_type": scenario.get("action_type"),
                    "topic": scenario.get("topic"),
                    "persona": scenario.get("persona", {}),
                    "instruction": scenario.get("instruction"),
                },
                "reward": result.get("reward"),
                "summary": result.get("summary", {}),
                "engagement": result.get("engagement", {}),
                "diagnostics": result.get("diagnostics", {}),
                "content": result.get("content", ""),
            }
            self._insert_unlocked(record)
            self._trim_unlocked()
        return record

    def recent(self, *, profile: str, limit: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            self._initialize_unlocked()
            selected = normalize_profile(profile)
            return self._select_unlocked(
                "WHERE profile = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (selected, limit),
            )

    def all_for_profile(self, *, profile: str) -> list[dict[str, Any]]:
        with self._lock:
            self._initialize_unlocked()
            selected = normalize_profile(profile)
            return self._select_unlocked(
                "WHERE profile = ? ORDER BY created_at DESC, rowid DESC",
                (selected,),
            )

    def stats(self, *, profile: str) -> dict[str, Any]:
        with self._lock:
            self._initialize_unlocked()
            selected = normalize_profile(profile)
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT
                      COUNT(*) AS count,
                      AVG(reward) AS average_reward,
                      MAX(reward) AS best_reward,
                      MAX(created_at) AS latest_created_at
                    FROM history
                    WHERE profile = ?
                    """,
                    (selected,),
                ).fetchone()
        stats = HistoryStats(
            profile=selected,
            count=int(row["count"] or 0),
            average_reward=round(float(row["average_reward"] or 0.0), 4),
            best_reward=round(float(row["best_reward"]), 4) if row["best_reward"] is not None else None,
            latest_created_at=int(row["latest_created_at"]) if row["latest_created_at"] is not None else None,
        )
        return stats.as_dict()

    def delete(self, *, profile: str, record_id: str) -> bool:
        with self._lock:
            self._initialize_unlocked()
            selected = normalize_profile(profile)
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM history WHERE profile = ? AND id = ?",
                    (selected, record_id),
                )
                return cursor.rowcount > 0

    def clear_profile(self, *, profile: str) -> int:
        with self._lock:
            self._initialize_unlocked()
            selected = normalize_profile(profile)
            with self._connect() as connection:
                cursor = connection.execute("DELETE FROM history WHERE profile = ?", (selected,))
                return cursor.rowcount

    def _load(self) -> list[dict[str, Any]]:
        with self._lock:
            self._initialize_unlocked()
            return self._select_unlocked("ORDER BY created_at ASC, rowid ASC", ())

    def _initialize_unlocked(self) -> None:
        if self._initialized:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                  id TEXT PRIMARY KEY,
                  created_at INTEGER NOT NULL,
                  profile TEXT NOT NULL,
                  label TEXT NOT NULL,
                  scenario_json TEXT NOT NULL,
                  reward REAL NOT NULL,
                  summary_json TEXT NOT NULL,
                  engagement_json TEXT NOT NULL,
                  diagnostics_json TEXT NOT NULL,
                  content TEXT NOT NULL
                )
                """
            )
            connection.execute("CREATE INDEX IF NOT EXISTS idx_history_profile_created ON history(profile, created_at)")
        self._import_legacy_json_unlocked()
        self._initialized = True

    def _write(self, data: list[dict[str, Any]]) -> None:
        with self._lock:
            self._initialize_unlocked()
            with self._connect() as connection:
                connection.execute("DELETE FROM history")
            for item in data[-self.max_records :]:
                self._insert_unlocked(_normalize_record(item))

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _insert_unlocked(self, record: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO history (
                  id, created_at, profile, label, scenario_json, reward,
                  summary_json, engagement_json, diagnostics_json, content
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["created_at"],
                    record["profile"],
                    record["label"],
                    json.dumps(record.get("scenario", {}), sort_keys=True),
                    float(record.get("reward") or 0.0),
                    json.dumps(record.get("summary", {}), sort_keys=True),
                    json.dumps(record.get("engagement", {}), sort_keys=True),
                    json.dumps(record.get("diagnostics", {}), sort_keys=True),
                    record.get("content", ""),
                ),
            )

    def _trim_unlocked(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                DELETE FROM history
                WHERE rowid NOT IN (
                  SELECT rowid FROM history
                  ORDER BY created_at DESC, rowid DESC
                  LIMIT ?
                )
                """,
                (self.max_records,),
            )

    def _select_unlocked(self, clause: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        query = (
            "SELECT id, created_at, profile, label, scenario_json, reward, "
            "summary_json, engagement_json, diagnostics_json, content FROM history "
            f"{clause}"
        )
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [_row_to_record(row) for row in rows]

    def _import_legacy_json_unlocked(self) -> None:
        if self.legacy_json_path is None or self.path == self.legacy_json_path:
            return
        if not self.legacy_json_path.exists():
            return
        with self._connect() as connection:
            existing_count = connection.execute("SELECT COUNT(*) FROM history").fetchone()[0]
        if existing_count:
            return
        try:
            data = json.loads(self.legacy_json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if not isinstance(data, list):
            return
        for item in data[-self.max_records :]:
            if isinstance(item, dict):
                self._insert_unlocked(_normalize_record(item))


def normalize_profile(value: str | None) -> str:
    profile = re.sub(r"\s+", " ", (value or "Guest").strip())
    return profile[:60] or "Guest"


def _normalize_record(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(item.get("id") or uuid.uuid4().hex),
        "created_at": int(item.get("created_at") or time.time()),
        "profile": normalize_profile(str(item.get("profile", "Guest"))),
        "label": str(item.get("label", "Draft") or "Draft"),
        "scenario": item.get("scenario", {}) if isinstance(item.get("scenario", {}), dict) else {},
        "reward": float(item.get("reward") or 0.0),
        "summary": item.get("summary", {}) if isinstance(item.get("summary", {}), dict) else {},
        "engagement": item.get("engagement", {}) if isinstance(item.get("engagement", {}), dict) else {},
        "diagnostics": item.get("diagnostics", {}) if isinstance(item.get("diagnostics", {}), dict) else {},
        "content": str(item.get("content", "")),
    }


def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "profile": row["profile"],
        "label": row["label"],
        "scenario": json.loads(row["scenario_json"]),
        "reward": row["reward"],
        "summary": json.loads(row["summary_json"]),
        "engagement": json.loads(row["engagement_json"]),
        "diagnostics": json.loads(row["diagnostics_json"]),
        "content": row["content"],
    }
