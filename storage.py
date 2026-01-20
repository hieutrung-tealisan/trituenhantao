import json
import os
import sqlite3
import threading
from datetime import datetime, timezone

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "license_plate.db")

_init_lock = threading.Lock()
_initialized_paths = set()


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def normalize_plate(plate_text):
    if not plate_text:
        return ""
    return "".join(ch for ch in plate_text if ch.isalnum()).upper()


def _to_json(value):
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=True)


def _ensure_parent_dir(db_path):
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def init_db(db_path=DB_PATH):
    with _init_lock:
        if db_path in _initialized_paths:
            return
        _ensure_parent_dir(db_path)
        conn = sqlite3.connect(db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    source TEXT NOT NULL,
                    plate_text TEXT NOT NULL,
                    plate_text_norm TEXT NOT NULL,
                    image_path TEXT,
                    bbox TEXT,
                    meta TEXT
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_plate_norm ON events(plate_text_norm)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS whitelist (
                    plate_text TEXT PRIMARY KEY,
                    plate_text_norm TEXT NOT NULL,
                    note TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_whitelist_norm ON whitelist(plate_text_norm)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS blacklist (
                    plate_text TEXT PRIMARY KEY,
                    plate_text_norm TEXT NOT NULL,
                    note TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_blacklist_norm ON blacklist(plate_text_norm)"
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id INTEGER,
                    ts TEXT NOT NULL,
                    plate_text TEXT NOT NULL,
                    plate_text_norm TEXT NOT NULL,
                    list_type TEXT NOT NULL,
                    source TEXT,
                    message TEXT
                )
                """
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_plate_norm ON alerts(plate_text_norm)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts(ts)"
            )
            conn.commit()
            _initialized_paths.add(db_path)
        finally:
            conn.close()


def insert_event(
    plate_text,
    source,
    image_path=None,
    bbox=None,
    meta=None,
    ts=None,
    db_path=DB_PATH,
):
    init_db(db_path)
    ts_value = ts or _utc_now_iso()
    plate_text_norm = normalize_plate(plate_text)
    bbox_json = _to_json(bbox)
    meta_json = _to_json(meta)

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO events (
                ts, source, plate_text, plate_text_norm, image_path, bbox, meta
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts_value,
                source,
                plate_text,
                plate_text_norm,
                image_path,
                bbox_json,
                meta_json,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def add_plate_to_list(list_name, plate_text, note=None, created_at=None, db_path=DB_PATH):
    if list_name not in ("whitelist", "blacklist"):
        raise ValueError("list_name must be 'whitelist' or 'blacklist'")
    init_db(db_path)
    created_at_value = created_at or _utc_now_iso()
    plate_text_norm = normalize_plate(plate_text)
    other_list = "blacklist" if list_name == "whitelist" else "whitelist"

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            f"DELETE FROM {other_list} WHERE plate_text_norm = ?",
            (plate_text_norm,),
        )
        cur.execute(
            f"""
            INSERT OR REPLACE INTO {list_name} (
                plate_text, plate_text_norm, note, created_at
            )
            VALUES (?, ?, ?, ?)
            """,
            (plate_text, plate_text_norm, note, created_at_value),
        )
        conn.commit()
    finally:
        conn.close()


def remove_plate_from_list(list_name, plate_text, db_path=DB_PATH):
    if list_name not in ("whitelist", "blacklist"):
        raise ValueError("list_name must be 'whitelist' or 'blacklist'")
    init_db(db_path)
    plate_text_norm = normalize_plate(plate_text)

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            f"DELETE FROM {list_name} WHERE plate_text_norm = ?",
            (plate_text_norm,),
        )
        conn.commit()
    finally:
        conn.close()


def is_plate_blacklisted(plate_text, db_path=DB_PATH):
    init_db(db_path)
    plate_text_norm = normalize_plate(plate_text)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT 1 FROM blacklist WHERE plate_text_norm = ? LIMIT 1",
            (plate_text_norm,),
        )
        return cur.fetchone() is not None
    finally:
        conn.close()


def is_plate_whitelisted(plate_text, db_path=DB_PATH):
    init_db(db_path)
    plate_text_norm = normalize_plate(plate_text)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT 1 FROM whitelist WHERE plate_text_norm = ? LIMIT 1",
            (plate_text_norm,),
        )
        return cur.fetchone() is not None
    finally:
        conn.close()


def get_list_items(list_name, db_path=DB_PATH):
    if list_name not in ("whitelist", "blacklist"):
        raise ValueError("list_name must be 'whitelist' or 'blacklist'")
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT plate_text FROM {list_name} ORDER BY created_at DESC"
        )
        return [row[0] for row in cur.fetchall()]
    finally:
        conn.close()


def query_events(
        plate_text=None,
        start_ts=None,
        end_ts=None,
        source=None,
        limit=50,
        db_path=DB_PATH,
):
    init_db(db_path)
    where = []
    params = []
    if plate_text:
        where.append("plate_text_norm = ?")
        params.append(normalize_plate(plate_text))
    if start_ts:
        where.append("ts >= ?")
        params.append(start_ts)
    if end_ts:
        where.append("ts <= ?")
        params.append(end_ts)
    if source:
        where.append("source = ?")
        params.append(source)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    # [THAY ĐỔI]: Thêm cột 'meta' vào câu SELECT
    sql = f"""
        SELECT ts, plate_text, source, image_path, meta
        FROM events
        {where_sql}
        ORDER BY ts DESC
        LIMIT ?
    """
    params.append(int(limit))

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()

        # [THAY ĐỔI]: Parse kết quả, lấy thêm meta
        results = []
        for row in rows:
            meta_data = {}
            if row[4]:  # Nếu cột meta có dữ liệu
                try:
                    meta_data = json.loads(row[4])
                except:
                    meta_data = {}

            results.append({
                "ts": row[0],
                "plate_text": row[1],
                "source": row[2],
                "image_path": row[3],
                "meta": meta_data  # Trả về dictionary meta
            })
        return results
    finally:
        conn.close()


def query_event_rows(start_ts=None, end_ts=None, source=None, limit=None, db_path=DB_PATH):
    init_db(db_path)
    where = []
    params = []
    if start_ts:
        where.append("ts >= ?")
        params.append(start_ts)
    if end_ts:
        where.append("ts <= ?")
        params.append(end_ts)
    if source:
        where.append("source = ?")
        params.append(source)

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""
    sql = f"""
        SELECT ts, plate_text, source
        FROM events
        {where_sql}
        ORDER BY ts ASC
    """
    if limit is not None:
        sql = f"{sql} LIMIT ?"
        params.append(int(limit))

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(sql, params)
        rows = cur.fetchall()
        return [
            {
                "ts": row[0],
                "plate_text": row[1],
                "source": row[2],
            }
            for row in rows
        ]
    finally:
        conn.close()


def get_event_stats(
    start_ts=None,
    end_ts=None,
    source=None,
    plate_text=None,
    top_limit=5,
    db_path=DB_PATH,
):
    init_db(db_path)
    where = []
    params = []
    if start_ts:
        where.append("ts >= ?")
        params.append(start_ts)
    if end_ts:
        where.append("ts <= ?")
        params.append(end_ts)
    if source:
        where.append("source = ?")
        params.append(source)
    if plate_text:
        where.append("plate_text_norm = ?")
        params.append(normalize_plate(plate_text))

    where_sql = f"WHERE {' AND '.join(where)}" if where else ""

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(f"SELECT COUNT(*) FROM events {where_sql}", params)
        total_events = cur.fetchone()[0]

        cur.execute(
            f"SELECT COUNT(DISTINCT plate_text_norm) FROM events {where_sql}",
            params,
        )
        unique_plates = cur.fetchone()[0]

        top_params = params + [int(top_limit)]
        cur.execute(
            f"""
            SELECT plate_text_norm, MIN(plate_text) AS sample_text, COUNT(*) AS cnt
            FROM events
            {where_sql}
            GROUP BY plate_text_norm
            ORDER BY cnt DESC
            LIMIT ?
            """,
            top_params,
        )
        top_rows = cur.fetchall()
        top_plates = [
            {"plate_text": row[1] or row[0], "count": row[2]}
            for row in top_rows
        ]

        return {
            "total_events": total_events,
            "unique_plates": unique_plates,
            "top_plates": top_plates,
        }
    finally:
        conn.close()


def _get_list_type(plate_text, db_path=DB_PATH):
    init_db(db_path)
    plate_text_norm = normalize_plate(plate_text)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT 1 FROM blacklist WHERE plate_text_norm = ? LIMIT 1",
            (plate_text_norm,),
        )
        if cur.fetchone():
            return "blacklist"
        cur.execute(
            "SELECT 1 FROM whitelist WHERE plate_text_norm = ? LIMIT 1",
            (plate_text_norm,),
        )
        if cur.fetchone():
            return "whitelist"
        return None
    finally:
        conn.close()


def create_alert_if_needed(
    event_id,
    plate_text,
    source,
    cooldown_seconds=30,
    message=None,
    ts=None,
    db_path=DB_PATH,
):
    list_type = _get_list_type(plate_text, db_path=db_path)
    if not list_type:
        return None

    init_db(db_path)
    plate_text_norm = normalize_plate(plate_text)
    now_ts = ts or _utc_now_iso()

    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT ts FROM alerts
            WHERE plate_text_norm = ? AND list_type = ?
            ORDER BY ts DESC LIMIT 1
            """,
            (plate_text_norm, list_type),
        )
        row = cur.fetchone()
        if row and cooldown_seconds and cooldown_seconds > 0:
            last_ts = datetime.fromisoformat(row[0])
            now_dt = datetime.fromisoformat(now_ts)
            if (now_dt - last_ts).total_seconds() < cooldown_seconds:
                return None

        cur.execute(
            """
            INSERT INTO alerts (
                event_id, ts, plate_text, plate_text_norm, list_type, source, message
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                now_ts,
                plate_text,
                plate_text_norm,
                list_type,
                source,
                message,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_alerts(limit=50, after_id=None, db_path=DB_PATH):
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        if after_id is not None:
            cur.execute(
                """
                SELECT id, ts, plate_text, list_type, source, message
                FROM alerts
                WHERE id > ?
                ORDER BY id ASC
                """,
                (after_id,),
            )
            rows = cur.fetchall()
        else:
            cur.execute(
                """
                SELECT id, ts, plate_text, list_type, source, message
                FROM alerts
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = list(reversed(cur.fetchall()))

        alerts = []
        for row in rows:
            alerts.append(
                {
                    "id": row[0],
                    "ts": row[1],
                    "plate_text": row[2],
                    "list_type": row[3],
                    "source": row[4],
                    "message": row[5],
                }
            )
        return alerts
    finally:
        conn.close()
