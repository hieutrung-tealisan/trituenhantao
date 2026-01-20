import json
import json
import os
import re
from datetime import datetime, timedelta, timezone

import requests

from storage import init_db, query_events, get_event_stats

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
ENV_PATH = os.path.join(BASE_DIR, ".env")
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest")
_ENV_LOADED = False


def _load_env_file():
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    if not os.path.exists(ENV_PATH):
        _ENV_LOADED = True
        return
    try:
        with open(ENV_PATH, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = value
    finally:
        _ENV_LOADED = True


def _load_api_key():
    _load_env_file()
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key.strip()
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            api_key = data.get("gemini_api_key")
            if api_key:
                return api_key.strip()
        except Exception:
            return None
    return None


def _call_gemini(prompt, model=DEFAULT_MODEL, timeout=30):
    api_key = _load_api_key()
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY or config.json")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    candidates = data.get("candidates", [])
    if not candidates:
        raise ValueError("Empty response from Gemini")
    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    if not parts:
        raise ValueError("Gemini response has no content")
    return parts[0].get("text", "")


def _extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON found in Gemini response")
    return json.loads(match.group(0))


def generate_report_text(report_data):
    payload = json.dumps(report_data, ensure_ascii=True)
    prompt = (
        "Ban la tro ly viet bao cao thong ke bien so xe. "
        "Hay tao mot bao cao ro rang va chi tiet tu du lieu JSON ben duoi. "
        "Yeu cau:\n"
        "- Viet tieng Viet co dau, giong bao cao chinh thuc.\n"
        "- Cau truc gom: Tong quan, Phan bo tinh/thanh, Xu huong thoi gian, Nhan xet/De xuat.\n"
        "- Neu du lieu bi gioi han (truncated) thi phai ghi ro.\n"
        "- Khong tu y them so lieu.\n"
        "Du lieu JSON:\n"
        f"{payload}\n"
    )
    return _call_gemini(prompt).strip()


def generate_report_chat_reply(report_data, conversation, user_text):
    payload = json.dumps(report_data or {}, ensure_ascii=True)
    history_lines = []
    for item in (conversation or [])[-6:]:
        role = item.get("role")
        content = item.get("content", "")
        label = "User" if role == "user" else "Assistant"
        history_lines.append(f"{label}: {content}")
    history = "\n".join(history_lines)
    prompt = (
        "You are an assistant answering questions about a license plate report. "
        "Use ONLY the JSON data; if missing, say you do not have it. "
        "Reply in Vietnamese.\n"
        "Report JSON:\n"
        f"{payload}\n"
        "Conversation:\n"
        f"{history}\n"
        f"User: {user_text}\n"
        "Assistant:"
    )
    return _call_gemini(prompt).strip()


def _build_prompt(user_text, now_str):
    return (
        "You are a strict JSON generator for Vietnamese queries about license plate history."
        " Return ONLY JSON.\n"
        "Schema:\n"
        "{\n"
        '  "action": "search_events" | "report",\n'
        '  "plate_text": string | null,\n'
        '  "time_range": "today" | "yesterday" | "last_24_hours" | "last_7_days" | "last_30_days" | null,\n'
        '  "start_time": "YYYY-MM-DD HH:MM:SS" | null,\n'
        '  "end_time": "YYYY-MM-DD HH:MM:SS" | null,\n'
        '  "source": "camera" | "video" | "photo" | null,\n'
        '  "limit": number\n'
        "}\n"
        "Rules:\n"
        "- If the user asks for statistics/report/top => action=report, else search_events.\n"
        "- If time is missing => time_range=last_24_hours.\n"
        "- Prefer time_range for relative phrases (today/yesterday/last 24 hours/this week).\n"
        "- Do not invent plate numbers.\n"
        f"Now: {now_str}\n"
        f"User: {user_text}\n"
    )


def _parse_time_range(dsl, now_local):
    time_range = dsl.get("time_range")
    start_time = dsl.get("start_time")
    end_time = dsl.get("end_time")

    if not time_range and not start_time and not end_time:
        time_range = "last_24_hours"

    if time_range == "today":
        start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end = now_local
        return start, end, "today"
    if time_range == "yesterday":
        end = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        start = end - timedelta(days=1)
        return start, end, "yesterday"
    if time_range == "last_7_days":
        start = now_local - timedelta(days=7)
        return start, now_local, "last_7_days"
    if time_range == "last_30_days":
        start = now_local - timedelta(days=30)
        return start, now_local, "last_30_days"
    if time_range == "last_24_hours":
        start = now_local - timedelta(hours=24)
        return start, now_local, "last_24_hours"

    parsed_start = None
    parsed_end = None
    local_tz = now_local.tzinfo
    for label, value in (("start", start_time), ("end", end_time)):
        if not value:
            continue
        try:
            dt_value = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
            if local_tz:
                dt_value = dt_value.replace(tzinfo=local_tz)
            if label == "start":
                parsed_start = dt_value
            else:
                parsed_end = dt_value
        except Exception:
            continue

    if not parsed_end:
        parsed_end = now_local
    if not parsed_start:
        parsed_start = parsed_end - timedelta(hours=24)
    return parsed_start, parsed_end, "custom_range"


def _to_utc_iso(dt_value):
    if dt_value.tzinfo is None:
        dt_value = dt_value.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return dt_value.astimezone(timezone.utc).isoformat()


def parse_query(user_text):
    now_local = datetime.now().astimezone()
    prompt = _build_prompt(user_text, now_local.strftime("%Y-%m-%d %H:%M:%S"))
    raw = _call_gemini(prompt)
    dsl = _extract_json(raw)

    action = dsl.get("action") or "search_events"
    if action not in ("search_events", "report"):
        action = "search_events"

    limit = dsl.get("limit") or 20
    try:
        limit = int(limit)
    except Exception:
        limit = 20
    limit = max(1, min(limit, 200))

    source = dsl.get("source")
    if source:
        source = source.lower()
        if source not in ("camera", "video", "photo"):
            source = None

    plate_text = dsl.get("plate_text")
    if plate_text is not None:
        plate_text = str(plate_text).strip()
        if not plate_text:
            plate_text = None

    start_local, end_local, time_label = _parse_time_range(dsl, now_local)
    return {
        "action": action,
        "plate_text": plate_text,
        "source": source,
        "limit": limit,
        "start_ts": _to_utc_iso(start_local),
        "end_ts": _to_utc_iso(end_local),
        "time_label": time_label,
    }


def answer_query(user_text):
    init_db()
    dsl = parse_query(user_text)
    action = dsl["action"]
    plate_text = dsl["plate_text"]
    source = dsl["source"]
    start_ts = dsl["start_ts"]
    end_ts = dsl["end_ts"]
    limit = dsl["limit"]
    time_label = dsl["time_label"]

    if action == "report":
        top_limit = max(1, min(limit, 10))
        stats = get_event_stats(
            start_ts=start_ts,
            end_ts=end_ts,
            source=source,
            plate_text=plate_text,
            top_limit=top_limit,
        )
        return {
            "action": "report",
            "time_label": time_label,
            "source": source,
            "plate_text": plate_text,
            "stats": stats,
        }

    rows = query_events(
        plate_text=plate_text,
        start_ts=start_ts,
        end_ts=end_ts,
        source=source,
        limit=limit,
    )
    return {
        "action": "search_events",
        "time_label": time_label,
        "source": source,
        "plate_text": plate_text,
        "rows": rows,
    }
