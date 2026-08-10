"""Timezone helpers — everything internally is Singapore time (SGT, UTC+8)."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SINGAPORE = ZoneInfo("Asia/Singapore")
SEOUL = ZoneInfo("Asia/Seoul")


def now_sgt() -> datetime:
    """Return current time in Singapore (SGT)."""
    return datetime.now(SINGAPORE)


def to_sgt(dt: datetime) -> datetime:
    """Attach or convert a datetime to SGT."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=SINGAPORE)
    return dt.astimezone(SINGAPORE)


def is_kospi_open_time(dt: datetime) -> bool:
    """True if SGT is within the KOSPI continuous session window (09:00-15:30 SGT)."""
    sgt = to_sgt(dt)
    return sgt.weekday() < 5 and 9 <= sgt.hour < 15 or (sgt.hour == 15 and sgt.minute <= 30)


def next_kospi_session(dt: datetime) -> datetime:
    """Return the next KOSPI trading session date at 09:00 SGT."""
    sgt = to_sgt(dt)
    candidate = sgt.replace(hour=9, minute=0, second=0, microsecond=0)
    if candidate <= sgt:
        candidate = candidate + timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate = candidate + timedelta(days=1)
    return candidate


def kospi_holiday_list(year: int) -> list:
    """Minimal fixed South Korean holidays. Extend with a calendar feed for production."""
    fixed = [
        f"{year}-01-01",
        f"{year}-03-01",
        f"{year}-05-05",
        f"{year}-06-06",
        f"{year}-08-15",
        f"{year}-10-03",
        f"{year}-10-09",
        f"{year}-12-25",
    ]
    return fixed


# Backwards-compatible aliases used by legacy code paths.
now_sydney = now_sgt
SYDNEY = SINGAPORE
