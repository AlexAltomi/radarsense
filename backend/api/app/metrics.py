"""Classification summaries that the app sends: their accepted shape and their table.

The numbers are for monitoring. Anyone who can reach the server can send them, so every value is checked, and the
table keeps only the newest rows.
"""
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.registry import VERSION_PATTERN

MAX_ROWS = 10_000
MAX_LATENCY_MS = 60_000
MAX_PREDICTIONS = 100_000

SCHEMA = """CREATE TABLE IF NOT EXISTS metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    received_at TEXT NOT NULL,
    device TEXT NOT NULL,
    model_version TEXT NOT NULL,
    latency_p50_ms REAL NOT NULL,
    latency_p95_ms REAL NOT NULL,
    n_predictions INTEGER NOT NULL,
    n_gestures INTEGER NOT NULL
)"""


class Metrics(BaseModel):
    """One batch. Strict: no extra fields, no text or true/false where a number belongs, no NaN or infinity."""

    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, protected_namespaces=())

    device: str = Field(pattern=r"^[ -~]{1,64}$")  # Printable ASCII.
    model_version: str = Field(pattern=f"^{VERSION_PATTERN.pattern}$")
    latency_p50_ms: float = Field(ge=0, le=MAX_LATENCY_MS)
    latency_p95_ms: float = Field(ge=0, le=MAX_LATENCY_MS)
    n_predictions: int = Field(ge=1, le=MAX_PREDICTIONS)
    n_gestures: int = Field(ge=0)

    @model_validator(mode="after")
    def check_pairs(self) -> "Metrics":
        if self.latency_p50_ms > self.latency_p95_ms:
            raise ValueError("p50 is above p95")
        if self.n_gestures > self.n_predictions:
            raise ValueError("more gestures than predictions")
        return self


class MetricsStore:
    def __init__(self, db_path: Path, max_rows: int = MAX_ROWS):
        self.db_path = Path(db_path)
        self.max_rows = max_rows

    def add(self, m: Metrics) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as db, db:
            db.execute(SCHEMA)
            row_id = db.execute(
                "INSERT INTO metrics (received_at, device, model_version, latency_p50_ms, latency_p95_ms, "
                "n_predictions, n_gestures) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    m.device,
                    m.model_version,
                    m.latency_p50_ms,
                    m.latency_p95_ms,
                    m.n_predictions,
                    m.n_gestures,
                ),
            ).lastrowid
            db.execute("DELETE FROM metrics WHERE id <= ?", (row_id - self.max_rows,))
