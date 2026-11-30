
import sqlite3
from pathlib import Path
from datetime import datetime

DB_FOLDER = Path(".billwise")
DB_FOLDER.mkdir(exist_ok=True)

DB_PATH = DB_FOLDER / "billwise.db"


def connect_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with connect_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS bills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider TEXT,
                consumer_id TEXT,
                bill_date TEXT,
                period_start TEXT,
                period_end TEXT,
                due_date TEXT,
                units REAL,
                amount REAL,
                tariff REAL,
                notes TEXT,
                created_at TEXT
            )
        """)
        conn.commit()


def save_bill(data):
    with connect_db() as conn:
        conn.execute("""
            INSERT INTO bills (
                provider, consumer_id, bill_date,
                period_start, period_end, due_date,
                units, amount, tariff, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data.get("provider"),
            data.get("consumer_id"),
            data.get("bill_date"),
            data.get("period_start"),
            data.get("period_end"),
            data.get("due_date"),
            data.get("units"),
            data.get("amount"),
            data.get("tariff"),
            data.get("notes"),
            datetime.now().isoformat()
        ))
        conn.commit()


def get_all_bills():
    with connect_db() as conn:
        rows = conn.execute(
            "SELECT * FROM bills ORDER BY id DESC"
        ).fetchall()

    return [dict(row) for row in rows]


def delete_bill(bill_id):
    with connect_db() as conn:
        conn.execute(
            "DELETE FROM bills WHERE id = ?",
            (bill_id,)
        )
        conn.commit()


def delete_all_bills():
    with connect_db() as conn:
        conn.execute("DELETE FROM bills")
        conn.commit()
