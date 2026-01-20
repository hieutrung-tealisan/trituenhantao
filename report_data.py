import re
from collections import Counter
from datetime import datetime, timedelta, timezone

from province_mapping import PROVINCE_BY_CODE, UNKNOWN_PROVINCE
from storage import init_db, normalize_plate, query_event_rows

TIME_RANGE_OPTIONS = {
    "today": "Hom nay",
    "last_24_hours": "24 gio gan day",
    "last_7_days": "7 ngay gan day",
    "last_30_days": "30 ngay gan day",
}


def _get_time_range(range_key):
    now_local = datetime.now().astimezone()
    if range_key == "today":
        start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        end = now_local
        return start, end, TIME_RANGE_OPTIONS["today"]
    if range_key == "last_7_days":
        start = now_local - timedelta(days=7)
        return start, now_local, TIME_RANGE_OPTIONS["last_7_days"]
    if range_key == "last_30_days":
        start = now_local - timedelta(days=30)
        return start, now_local, TIME_RANGE_OPTIONS["last_30_days"]

    start = now_local - timedelta(hours=24)
    return start, now_local, TIME_RANGE_OPTIONS["last_24_hours"]


def _to_utc_iso(dt_value):
    if dt_value.tzinfo is None:
        dt_value = dt_value.replace(tzinfo=datetime.now().astimezone().tzinfo)
    return dt_value.astimezone(timezone.utc).isoformat()


def _extract_province(plate_text):
    if not plate_text:
        return UNKNOWN_PROVINCE
    normalized = normalize_plate(plate_text)
    match = re.match(r"(\d{2})", normalized)
    if not match:
        return UNKNOWN_PROVINCE
    code = match.group(1)
    return PROVINCE_BY_CODE.get(code, UNKNOWN_PROVINCE)


def _format_local_date(ts_value):
    try:
        dt_value = datetime.fromisoformat(ts_value)
        if dt_value.tzinfo is not None:
            dt_value = dt_value.astimezone()
        return dt_value.strftime("%Y-%m-%d")
    except Exception:
        return "unknown"


def build_report_data(range_key="last_7_days", source=None, max_rows=50000):
    init_db()
    start_local, end_local, time_label = _get_time_range(range_key)
    start_ts = _to_utc_iso(start_local)
    end_ts = _to_utc_iso(end_local)

    rows = query_event_rows(
        start_ts=start_ts,
        end_ts=end_ts,
        source=source,
        limit=max_rows,
    )

    total_events = len(rows)
    plate_counter = Counter()
    plate_sample = {}
    province_counter = Counter()
    source_counter = Counter()
    daily_counter = Counter()

    for row in rows:
        plate_text = row.get("plate_text")
        norm_plate = normalize_plate(plate_text)
        if norm_plate:
            plate_counter[norm_plate] += 1
            if norm_plate not in plate_sample and plate_text:
                plate_sample[norm_plate] = plate_text
        province_counter[_extract_province(plate_text)] += 1
        source_counter[row.get("source") or "unknown"] += 1
        daily_counter[_format_local_date(row.get("ts", ""))] += 1

    unique_plates = len(plate_counter)
    top_plates = [
        {"plate_text": plate_sample.get(k, k), "count": v}
        for k, v in plate_counter.most_common(5)
    ]
    top_provinces = [
        {"province": k, "count": v}
        for k, v in province_counter.most_common(10)
    ]
    daily_counts = [
        {"date": k, "count": daily_counter[k]}
        for k in sorted(daily_counter.keys())
    ]

    truncated = max_rows is not None and total_events >= max_rows
    return {
        "time_range": range_key,
        "time_label": time_label,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "source": source,
        "total_events": total_events,
        "unique_plates": unique_plates,
        "source_counts": dict(source_counter),
        "province_counts": dict(province_counter),
        "top_provinces": top_provinces,
        "top_plates": top_plates,
        "daily_counts": daily_counts,
        "truncated": truncated,
        "sample_size": total_events,
    }
