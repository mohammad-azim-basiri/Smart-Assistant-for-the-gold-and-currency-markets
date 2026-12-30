import sqlite3
from contextlib import closing
from pathlib import Path


class MemoryStore:
    def __init__(self, path: str = "data/memory.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._run(
            "CREATE TABLE IF NOT EXISTS messages ("
            "id INTEGER PRIMARY KEY, session_id TEXT, "
            "role TEXT, content TEXT)"
        )

    def _run(self, sql: str, params: tuple = ()) -> list:
        with closing(sqlite3.connect(self.path)) as conn, conn:
            return conn.execute(sql, params).fetchall()

    def add(self, session_id: str, role: str, content: str) -> None:
        self._run(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )

    def recent(self, session_id: str, limit: int = 6) -> list[dict]:
        rows = self._run(
            "SELECT role, content FROM messages "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def clear(self, session_id: str) -> None:
        self._run("DELETE FROM messages WHERE session_id = ?", (session_id,))