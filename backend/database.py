import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = BASE_DIR / "backend" / "phishguard.db"


class ScanDatabase:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    url TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    phishing_probability REAL NOT NULL,
                    risk_score INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def log_scan(
        self,
        url: str,
        verdict: str,
        phishing_probability: float,
        risk_score: int,
        risk_level: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO scan_history
                    (url, verdict, phishing_probability, risk_score, risk_level, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (url, verdict, phishing_probability, risk_score, risk_level, now),
            )
            conn.commit()

    def get_history(self, limit: int = 20) -> Dict:
        with self._connect() as conn:
            stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_scans,
                    SUM(CASE WHEN verdict = 'phishing' THEN 1 ELSE 0 END) AS phishing_scans,
                    SUM(CASE WHEN verdict = 'legitimate' THEN 1 ELSE 0 END) AS legitimate_scans
                FROM scan_history
                """
            ).fetchone()

            rows = conn.execute(
                """
                SELECT id, url, verdict, phishing_probability, risk_score, risk_level, created_at
                FROM scan_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return {
            "total_scans": int(stats["total_scans"] or 0),
            "phishing_scans": int(stats["phishing_scans"] or 0),
            "legitimate_scans": int(stats["legitimate_scans"] or 0),
            "recent": [dict(r) for r in rows],
        }