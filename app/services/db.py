"""
Lightweight SQLite persistence for anonymous Dr. Stitch users.

Goals:
- No credentials, no external services.
- Track per-user (per-session) question counts.
- Optionally respect a "wants_login" preference.
- Unlock a virtual "login" after N questions (default: 4).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

DB_PATH = Path("app.db")


def get_db() -> sqlite3.Connection:
    """Open a connection to the local SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialise the SQLite schema if it doesn't exist."""
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                anon_id         TEXT UNIQUE NOT NULL,
                wants_login     INTEGER NOT NULL DEFAULT 1,  -- 1 = yes, 0 = no
                login_unlocked  INTEGER NOT NULL DEFAULT 0,  -- 1 after threshold questions
                question_count  INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS accounts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                username    TEXT UNIQUE NOT NULL,
                email       TEXT,
                created_at  TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def get_or_create_user(anon_id: Optional[str]) -> Dict[str, Any]:
    """
    Fetch an anonymous user record by anon_id, creating it if needed.

    anon_id is typically the chat session_id we already use in the API.
    """
    if anon_id is None:
        raise ValueError("anon_id must not be None for persistence")

    with get_db() as conn:
        cur = conn.execute("SELECT * FROM users WHERE anon_id = ?", (anon_id,))
        row = cur.fetchone()

        if row is None:
            conn.execute("INSERT INTO users (anon_id) VALUES (?)", (anon_id,))
            cur = conn.execute("SELECT * FROM users WHERE anon_id = ?", (anon_id,))
            row = cur.fetchone()

    return dict(row)


def record_question(
    anon_id: str,
    wants_login: Optional[bool] = None,
    threshold: int = 4,
) -> Tuple[Dict[str, Any], str]:
    """
    Record that a user has asked a question and return:
    - updated user record
    - a ChatGPT-style helper message about their "login" state
    """
    with get_db() as conn:
        if wants_login is not None:
            conn.execute(
                "UPDATE users SET wants_login = ? WHERE anon_id = ?",
                (1 if wants_login else 0, anon_id),
            )

        conn.execute(
            "UPDATE users SET question_count = question_count + 1 WHERE anon_id = ?",
            (anon_id,),
        )

        conn.execute(
            """
            UPDATE users
            SET login_unlocked = 1
            WHERE anon_id = ?
              AND wants_login = 1
              AND question_count >= ?
              AND login_unlocked = 0
            """,
            (anon_id, threshold),
        )

        cur = conn.execute("SELECT * FROM users WHERE anon_id = ?", (anon_id,))
        row = cur.fetchone()

    user = dict(row)
    helper = _chatgpt_style_message(user, threshold=threshold)
    return user, helper


def _chatgpt_style_message(user: Dict[str, Any], threshold: int) -> str:
    """Generate a friendly helper message based on user state."""
    wants_login = bool(user.get("wants_login", 1))
    login_unlocked = bool(user.get("login_unlocked", 0))
    q_count = int(user.get("question_count", 0))

    if not wants_login:
        return (
            "You chose to stay as a guest. You can keep asking questions without logging in. 😊"
        )

    if q_count < threshold:
        remaining = threshold - q_count
        return (
            "Got it. You’re currently using Dr. Stitch as a guest. "
            f"After {remaining} more questions, I’ll unlock login access for you."
        )

    if login_unlocked:
        return (
            "Nice work! You’ve asked enough questions for me to know you. "
            "Your login is now unlocked — you can sign in when you’re ready. 🔓"
        )

    # Fallback (should rarely happen)
    return "You can continue as a guest for now."


def create_account(username: str, email: Optional[str] = None) -> Dict[str, Any]:
    """
    Create a simple account record (no password) in the local database.
    Raises ValueError if the username already exists.
    """
    username = (username or "").strip()
    if not username:
        raise ValueError("Username is required")

    with get_db() as conn:
        cur = conn.execute(
            "SELECT id, username, email, created_at FROM accounts WHERE username = ?",
            (username,),
        )
        existing = cur.fetchone()
        if existing:
            raise ValueError("This username is already registered.")

        conn.execute(
            "INSERT INTO accounts (username, email) VALUES (?, ?)",
            (username, email),
        )
        cur = conn.execute(
            "SELECT id, username, email, created_at FROM accounts WHERE username = ?",
            (username,),
        )
        row = cur.fetchone()

    return dict(row)


