"""The model registry: model files in one folder and one SQLite row per version.

A file is named after its SHA-256, so no text from a request ever becomes part of a path. All SQL values are passed
as parameters.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")

SCHEMA = """CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY,
    version TEXT NOT NULL UNIQUE COLLATE NOCASE,
    sha256 TEXT NOT NULL,
    path TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    test_macro_f1 REAL,
    created_at TEXT NOT NULL,
    card_json TEXT NOT NULL
)"""


class DuplicateVersion(Exception):
    """The version is already registered."""


class Registry:
    def __init__(self, models_dir: Path, db_path: Path):
        self.models_dir = Path(models_dir)
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.db_path)
        db.row_factory = sqlite3.Row
        db.execute(SCHEMA)
        return db

    def find(self, version: str) -> sqlite3.Row | None:
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM models WHERE version = ?", (version,)).fetchone()

    def latest(self) -> sqlite3.Row | None:
        """The model that was registered last."""
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM models ORDER BY id DESC LIMIT 1").fetchone()

    def all(self) -> list[sqlite3.Row]:
        """Every registered model, the one registered last first."""
        with closing(self._connect()) as db:
            return db.execute("SELECT * FROM models ORDER BY id DESC").fetchall()

    def file_of(self, row: sqlite3.Row) -> Path:
        return self.models_dir / row["path"]

    def add(self, model: bytes, card: dict) -> sqlite3.Row:
        """Store the model and its card. `card["version"]` must already be checked by the caller."""
        version = card["version"]
        if self.find(version) is not None:
            raise DuplicateVersion(version)
        digest = hashlib.sha256(model).hexdigest()
        name = f"{digest}.tflite"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        part = self.models_dir / f"{name}.part"
        part.write_bytes(model)
        part.replace(self.models_dir / name)

        test = card.get("test")
        macro_f1 = test.get("macro_f1") if isinstance(test, dict) else None
        if not isinstance(macro_f1, int | float):
            macro_f1 = None
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            with closing(self._connect()) as db, db:
                db.execute(
                    "INSERT INTO models (version, sha256, path, size_bytes, test_macro_f1, created_at, card_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (version, digest, name, len(model), macro_f1, created_at, json.dumps(card)),
                )
        except sqlite3.IntegrityError as e:
            raise DuplicateVersion(version) from e
        return self.find(version)
