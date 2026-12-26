"""Clinician-only clinic hours. A projection of Cal.com facts, never availability for booking."""
from datetime import date, datetime, time, timedelta, timezone
import os
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from fastapi import Depends, HTTPException, Request
import httpx

CY = ZoneInfo("Asia/Nicosia")
UTC = timezone.utc
CLINICS = ("limassol", "evrychou")


async def fetch_hours(day):
    url = urlsplit(os.getenv("RECEPTION_SCHEDULE_CONTEXT_URL", "").strip())
    key = os.getenv("CLINICAL_INGEST_KEY", "").strip()
    if (not key or url.scheme != "https" or not url.hostname or url.username is not None
            or url.path != "/private/schedule-context" or url.query or url.fragment):
        raise ValueError("unconfigured clinic hours")
    async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
        reply = await client.get(url._replace(path="/private/clinic-hours").geturl(),
                                 params={"anchor": day.isoformat()}, headers={"X-Clinical-Ingest-Key": key})
        reply.raise_for_status()
        return reply.json()


def instant(raw):
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None or dt.astimezone(CY).utcoffset() != dt.utcoffset():
        raise ValueError("invalid local timestamp")
    return dt.astimezone(UTC)


def intervals(block, start, end, schedule=False):
    """None means unverified. An empty list means verified and empty."""
    try:
        if block["coverage"] != "complete" or not isinstance(block["intervals"], list):
            return None
        merged = []
        for lo, hi in sorted((instant(a), instant(b)) for a, b in block["intervals"]):
            if hi <= lo or hi <= start or lo >= end or (schedule and (lo < start or hi > end)):
                return None
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        return merged
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


def subtract(windows, away):
    if windows is None or away is None:
        return None
    free = []
    for lo, hi in windows:
        for a, b in away:
            if a >= hi:
                break
            if b <= lo:
                continue
            if lo < a:
                free.append([lo, a])
            lo = max(lo, b)
            if lo >= hi:
                break
        if lo < hi:
            free.append([lo, hi])
    return free


def local(dt):
    return dt.astimezone(CY).isoformat()


def pairs(rows):
    return None if rows is None else [[local(a), local(b)] for a, b in rows]


def project(body, day, now):
    until = day + timedelta(days=28)
    observed = datetime.fromisoformat(body["observed_at"].replace("Z", "+00:00"))
    if (type(body["version"]) is not int or body["version"] != 1 or body["zone"] != CY.key
            or body["anchor"] != day.isoformat() or body["until"] != until.isoformat()
            or observed.utcoffset() != timedelta(0) or not timedelta(0) <= now - observed <= timedelta(minutes=5)
            or set(body["clinics"]) != set(CLINICS)):
        raise ValueError("unverified hours context")
    start, end = [datetime.combine(d, time.min, CY).astimezone(UTC) for d in (day, until)]
    away = intervals(body.get("cal_absences"), start, end)
    clinics = {}
    for key in CLINICS:
        item = body["clinics"][key]
        def work(kind):
            return subtract(intervals(item.get(kind), start, end, schedule=True), away)
        normal, urgent = work("ordinary"), work("protected_urgent")
        # Each period has its own return. A selected week may include a separate holiday.
        returns = [next((local(lo) for lo, hi in normal if lo >= stop), None)
                   for _, stop in away] if normal is not None else None
        clinics[key] = dict(returns=returns, ordinary=pairs(normal), urgent=pairs(urgent))
    return dict(anchor=day.isoformat(), until=until.isoformat(), observed_at=observed.isoformat(),
                absences=pairs(away), clinics=clinics,
                google_info=pairs(intervals(body.get("google_info"), start, end)))


def attach(router, secured, clinician):
    @router.get("/clinic-hours", dependencies=secured)
    async def clinic_hours(request: Request, actor=Depends(clinician)):
        try:
            raw, = request.query_params.getlist("anchor")
            day = date.fromisoformat(raw)
            if day.isoformat() != raw or day > date.max - timedelta(days=28):
                raise ValueError
        except ValueError:
            raise HTTPException(422, "Invalid anchor") from None
        try:
            result = project(await fetch_hours(day), day, datetime.now(UTC))
        except (httpx.HTTPError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
            raise HTTPException(503, "Clinic hours unavailable") from None
        if clinician(request) != actor:
            raise HTTPException(403, "Session changed")
        return result
