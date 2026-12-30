"""Clinician-key-protected Reception call peek and explicit handled action.

The Reception dashboard remains the call and handling-state owner. This
projection neither stores patient/call data nor creates clinical tasks. It is
OFF unless an operator separately enables the private server-to-server source.
"""
from __future__ import annotations

import os
import secrets
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Literal

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Response
from pydantic import BaseModel, Field, StrictBool

_SOURCE_URL = "https://ortho-reception-backend-v2.onrender.com/private/cockpit/reception-calls"
_HANDLED_URL = _SOURCE_URL + "/handled"
_REQUESTS_URL = "https://ortho-reception-backend-v2.onrender.com/private/cockpit/reception-requests"
_MAX_BYTES = 2_000_000
_MAX_ROWS = 200


def _require_clinical_key(x_clinical_key: str | None = Header(default=None, alias="X-Clinical-Key")) -> None:
    """The already-established single-clinician key/session, no new actor owner."""
    expected = os.getenv("CLINICAL_DATA_KEY", "")
    if not expected:
        raise HTTPException(503, "Clinical access is disabled")
    if not x_clinical_key or not secrets.compare_digest(x_clinical_key, expected):
        raise HTTPException(401, "Clinical sign-in required")


def _settings() -> str:
    if os.getenv("RECEPTION_CALLS_READ_ENABLED") != "1":
        raise HTTPException(503, "Reception call peek is not activated")
    key = os.getenv("RECEPTION_CALLS_SOURCE_KEY", "")
    if not key:
        raise HTTPException(503, "Reception call source not configured")
    return key


async def _fetch_calls(source_key: str) -> dict[str, Any]:
    """Fetch only from the fixed, HTTPS Reception-owned scoped endpoint."""
    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
            response = await client.get(
                _SOURCE_URL,
                headers={"X-Cockpit-Calls-Key": source_key, "Accept": "application/json"},
            )
        if response.status_code != 200 or len(response.content) > _MAX_BYTES:
            raise ValueError("Reception source not qualified")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid Reception source")
        return data
    except (httpx.HTTPError, ValueError, TypeError):
        # Do not put source responses or credentials into logs/errors.
        raise HTTPException(503, "Reception call source unavailable") from None


async def _set_handled(source_key: str, todo_id: str) -> None:
    try:
        async with httpx.AsyncClient(timeout=5.0, follow_redirects=False) as client:
            result = await client.post(_HANDLED_URL, json={"todo_id": todo_id, "handled": True},
                headers={"X-Cockpit-Calls-Key": source_key, "Accept": "application/json"})
        if result.status_code != 200 or len(result.content) > 4096:
            raise ValueError("Reception handling not confirmed")
        body = result.json()
        if not isinstance(body, dict) or body.get("handled") is not True or body.get("todo_id") != todo_id:
            raise ValueError("Reception handling not confirmed")
    except (httpx.HTTPError, ValueError, TypeError):
        raise HTTPException(503, "Reception handling unavailable") from None


def _value(obj: dict, key: str, limit: int) -> str:
    v = obj.get(key)
    return v.strip()[:limit] if isinstance(v, str) else ""


def _timestamp(raw: str) -> datetime | None:
    try:
        value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return value.astimezone(timezone.utc) if value.tzinfo else None
    except (TypeError, ValueError):
        return None


def _project(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = data.get("calls")
    if not isinstance(rows, list) or len(rows) > _MAX_ROWS:
        raise HTTPException(503, "Reception call coverage unavailable")
    projected = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        when = _timestamp(_value(row, "logged_at", 64))
        if when is None:
            raise HTTPException(503, "Reception call coverage unavailable")
        # The Reception dashboard can legitimately contain calls without a
        # call ID. Keep these actual rows visible without minting an identity.
        call_id = _value(row, "call_id", 120)
        first = _value(row, "first_name", 100)
        last = _value(row, "last_name", 100)
        name = " ".join(p for p in (first, last) if p)
        if not name:
            name = _value(row, "caller_name", 160) or "Άγνωστος καλών"
        narrative_status = _value(row, "call_narrative_status", 24)
        narrative = _value(row, "call_narrative", 700) if narrative_status == "complete" else ""
        empty_note = _value(row, "call_narrative", 700) if narrative_status == "no_content" else ""
        fallback = (_value(row, "display_message", 700)
                    or _value(row, "message_clean", 700)
                    or _value(row, "reason_for_call", 300))
        summary = narrative or fallback or empty_note or "Δεν υπάρχει ακόμη διαθέσιμη σύνοψη."
        kind = _value(row, "type", 32)
        handled = row.get("handled")
        todo_id = row.get("todo_id")
        if "handled" not in row or "todo_id" not in row or handled not in (True, False, None) or (todo_id is not None and
                (not isinstance(todo_id, str) or not todo_id or len(todo_id) > 220)):
            raise HTTPException(503, "Reception handled state unavailable")
        # Reception tracks completion in its own separate todo/handled state.
        # A message or callback request is not proof of an open obligation.
        projected.append({
            "call_id": call_id or None, "logged_at": when.isoformat(),
            "name": name, "phone": _value(row, "phone", 40),
            "summary": summary, "summary_missing": not bool(narrative or fallback),
            "summary_no_content": bool(empty_note and not fallback),
            "summary_pending": narrative_status in ("pending", "processing", "retrying"),
            "kind": kind, "handled": handled, "todo_id": todo_id,
        })
    projected.sort(key=lambda x: x["logged_at"], reverse=True)
    # Only a small, transient protected peek. Complete state stays in Reception.
    return projected



def _review_excerpt(narrative: str) -> str:
    """Return source wording only for conservative, explicitly provisional text indications."""
    for sentence in re.findall(r"[^.!?;…\n]+(?:[.!?;…]|$)", narrative[:5000]):
        sentence=sentence.strip()
        folded = "".join(c for c in unicodedata.normalize("NFD", sentence.casefold())
                         if not unicodedata.combining(c))
        match = re.search(r"\bεκκρεμ\w*|\b(?:σε\s+αναμονη|αναμενεται)\s+(?:(?:η|το|την|του|τησ|για)\s+){0,2}(?:επιβεβαιωσ|απαντησ|επικοινωνι|αποτελεσμα|ραντεβου)\w*", folded)
        if not match:
            continue
        before = folded[:match.start()]
        if (re.search(r"\b(?:δεν|χωρισ|καμια|καμιασ|ουδεμια)\s+(?:(?:υπαρχ|υφιστα|προκυ|παραμεν|εμειν|αφη|εχει|εχουν)\w*\s+)?(?:(?!και\b|αλλα\b|ομως\b)\w+\s+){0,2}$", before) or
            re.search(r"\bδεν\s+(?:υπαρχ|υφιστα|προκυ)\w*\s+(?:(?!αλλα\b|ομως\b)\w+\s+){0,3}και\s+$", before)):
            continue
        if re.search(r"\bεκκρεμ\w*(?:\s+\w+){0,3}\s+(?:επιλυθ|διευθετηθ|ολοκληρωθ|κλειστ)\w*", folded):
            continue
        start=max(0,match.start()-120)
        return ("…" if start else "")+sentence[start:start+350].strip()
    return ""


def _validated_calls(data: dict[str, Any]) -> list[dict[str, Any]]:
    rows = data.get("calls")
    calls = _project(data)
    count, coverage, total = data.get("unhandled_count"), data.get("coverage"), data.get("total")
    if (not isinstance(rows,list) or
        type(total) is not int or total != len(rows) or coverage not in
        ("available_call_log_max_200", "ambiguous_call_identity") or
        (count is not None and (type(count) is not int or not 0 <= count <= total)) or
        (coverage == "ambiguous_call_identity" and count is not None) or
        (coverage == "available_call_log_max_200" and count is None)):
        raise HTTPException(503, "Reception count coverage unavailable")
    return calls


def _review_projection(data: dict[str, Any], before: dict, after: dict) -> dict:
    _validated_calls(data)
    if any(not isinstance(row,dict) for row in data["calls"]):
        raise HTTPException(503,"Reception call coverage unavailable")
    if data["coverage"] == "available_call_log_max_200" and (
        any(type(row.get("handled")) is not bool for row in data["calls"]) or
        data["unhandled_count"] != sum(row["handled"] is False for row in data["calls"])
    ):
        raise HTTPException(503,"Reception call status coverage unavailable")
    if (before.get("coverage") != "known_reception_requests" or
        after.get("coverage") != "known_reception_requests"):
        return {"source":"call_summary_review", "coverage":"partial", "items":[]}
    if any(not isinstance(row.get("todo_id"),str) or not isinstance(row.get("handled"),bool)
           for snapshot in (before,after) for row in snapshot["requests"]):
        return {"source":"call_summary_review", "coverage":"partial", "items":[]}
    def fingerprint(snapshot):
        return sorted((r["todo_id"],r["handled"]) for r in snapshot["requests"])
    if fingerprint(before) != fingerprint(after):
        return {"source":"call_summary_review", "coverage":"partial", "items":[]}
    request_ids = {row["todo_id"] for row in after["requests"]}
    raw_calls = data["calls"]
    ids = Counter(row.get("call_id") for row in raw_calls if isinstance(row.get("call_id"),str) and row["call_id"])
    items=[]
    partial=data["coverage"] != "available_call_log_max_200"
    for raw in raw_calls:
        call_id=raw.get("call_id")
        todo=raw.get("todo_id")
        if (not isinstance(call_id,str) or not call_id or call_id!=call_id.strip() or
            ids[call_id]!=1 or not isinstance(todo,str) or todo!="td_"+call_id or
            type(raw.get("handled")) is not bool):
            partial=True
            continue
        # A handled call no longer needs a derived summary-review indication.
        # Independently recorded open requests remain owned by Reception.
        if raw["handled"] is True:
            continue
        if raw.get("call_narrative_status") != "complete":
            continue
        text=raw.get("call_narrative")
        if not isinstance(text,str):
            partial=True
            continue
        if len(text)>5000:
            partial=True
        excerpt=_review_excerpt(text)
        if not excerpt:
            continue
        if todo in request_ids:
            continue
        when=_timestamp(_value(raw,"logged_at",64))
        if when is None:
            raise HTTPException(503,"Reception call coverage unavailable")
        name=" ".join(filter(None,(_value(raw,"first_name",100),_value(raw,"last_name",100))))
        name = name or _value(raw, "caller_name", 160)
        if not name or name == "Άγνωστος καλών":
            phone = _value(raw, "phone", 40)
            name = f"Άγνωστος καλών · {phone}" if phone else "Άγνωστος καλών"
        items.append({"name":name,"logged_at":when.isoformat(),"excerpt":excerpt,"call_handled":raw["handled"]})
    items.sort(key=lambda row:row["logged_at"],reverse=True)
    return {"source":"call_summary_review", "coverage":"partial" if partial else "available", "items":items}

class SetHandledRequest(BaseModel):
    todo_id: str = Field(min_length=1, max_length=220)
    handled: Literal[True]


class SetRequestHandled(BaseModel):
    todo_id: str = Field(min_length=1, max_length=220)
    handled: StrictBool


class ReceptionRequest(BaseModel):
    todo_id: str | None = Field(max_length=220)
    name: str = Field(max_length=220)
    phone: str = Field(max_length=40)
    logged_at: str = Field(max_length=64)
    summary: str = Field(max_length=700)
    types: list[Literal["osteoporosis", "prescription", "referral", "results", "medication", "documents",
                        "appointment", "callback", "message"]] = Field(min_length=1, max_length=3)
    narrative: str = Field(default="", max_length=5000)
    original: str = Field(default="", max_length=5000)
    legacy_notice: StrictBool = False
    transfer_notice: StrictBool = False
    delivery_issue: StrictBool = False
    incomplete_booking: StrictBool = False
    repeat: int = Field(default=0, ge=0)
    urgent: StrictBool
    booking_confirmed: StrictBool
    handled: StrictBool | None


class ReceptionRequestCount(BaseModel):
    source: Literal["reception_requests"]
    coverage: Literal["ambiguous_identity", "known_reception_requests"]
    actionable_count: int | None = Field(default=None, ge=0, strict=True)
    uncertain_count: int | None = Field(default=None, ge=0, strict=True)
    unhandled_count: int | None = Field(ge=0, strict=True)


class ReceptionRequests(ReceptionRequestCount):
    requests: list[ReceptionRequest]


class RequestBooking(BaseModel):
    uid: str = Field(min_length=1, max_length=160)
    start: datetime
    end: datetime
    day: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    clinic: str = Field(max_length=80)
    reason: str = Field(max_length=1000)
    future: StrictBool


class RequestMatch(BaseModel):
    bookings: list[RequestBooking]
    possible: StrictBool
    reference_issue: str = Field(max_length=200)
    duplicate_days: list[str]


class ScheduleCheck(BaseModel):
    todo_id: str = Field(pattern=r"^schedule_check_[a-f0-9]{64}$")
    name: str = Field(max_length=220)
    day: str
    bookings: list[RequestBooking] = Field(min_length=2)
    handled: StrictBool


class PossibleScheduleGroup(BaseModel):
    name: str = Field(max_length=220)
    day: str
    count: int = Field(ge=2)


class RequestCalendar(BaseModel):
    possible_groups: list[PossibleScheduleGroup]
    checks: list[ScheduleCheck]
    matches: dict[str, RequestMatch]
    coverage_start: str
    coverage_end: str
    fetched_at: datetime


async def _requests_source(key: str, *, count_only=False, action=None, calendar=False) -> dict:
    headers = {"X-Cockpit-Calls-Key": key, "Accept": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=12.0 if calendar else 5.0, follow_redirects=False) as client:
            if calendar and action is None:
                reply = await client.get(_REQUESTS_URL + "/context", headers=headers)
            elif action is None:
                reply = await client.get(_REQUESTS_URL, params={"count_only": str(count_only).lower()},
                                         headers=headers)
            else:
                reply = await client.post(_REQUESTS_URL + ("/context/handled" if calendar else "/handled"), json=action.model_dump(), headers=headers)
        if action is not None and reply.status_code == 404:
            raise HTTPException(409, "Reception request changed")
        if reply.status_code != 200 or len(reply.content) > _MAX_BYTES:
            raise ValueError("Invalid Reception requests response")
        data = reply.json()
        if calendar and action is None:
            return RequestCalendar.model_validate(data).model_dump(mode="json")
        if action is not None:
            if not isinstance(data, dict) or data.get("todo_id") != action.todo_id or data.get("handled") is not action.handled:
                raise ValueError("Invalid Reception request receipt")
            return action.model_dump()
        payload = (ReceptionRequestCount if count_only else ReceptionRequests).model_validate(data)
        if (payload.unhandled_count is None) != (payload.coverage == "ambiguous_identity"):
            raise ValueError("Incomplete Reception request count")
        if isinstance(payload, ReceptionRequests):
            ids = [row.todo_id for row in payload.requests if row.todo_id]
            if (len(ids) != len(set(ids)) or any(
                not _timestamp(row.logged_at) or (row.handled is None) != (row.todo_id is None)
                for row in payload.requests
            ) or (payload.unhandled_count is not None and
                  sum(row.handled is False for row in payload.requests) != payload.unhandled_count)):
                raise ValueError("Inconsistent Reception request identities")
        return payload.model_dump()
    except (httpx.HTTPError, ValueError, TypeError):
        raise HTTPException(503, "Reception requests unavailable") from None


def build_reception_calls_router() -> APIRouter:
    router = APIRouter(prefix="/clinical/reception-calls", tags=["clinical-reception-calls"])

    @router.get("/peek", dependencies=[Depends(_require_clinical_key)])
    async def peek(response: Response, missing_only: bool = False) -> dict[str, Any]:
        response.headers["Cache-Control"] = "private, no-store"
        key = _settings()
        data = await _fetch_calls(key)
        calls = _validated_calls(data)
        count = data.get("unhandled_count")
        coverage = data.get("coverage")
        missing = [row for row in calls if row["summary_missing"] and row["handled"] is not True]
        return {
            "source": "reception_dashboard",
            "coverage": coverage,
            "is_unread_count": False,
            "unhandled_count": count,
            "missing_summary_count": None if any(row["handled"] is None for row in missing) else len(missing),
            "calls": missing if missing_only else calls[:4],
        }

    @router.get("/summary-review", dependencies=[Depends(_require_clinical_key)])
    async def summary_review(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "private, no-store"
        key = _settings()
        before = await _requests_source(key)
        data = await _fetch_calls(key)
        after = await _requests_source(key)
        return _review_projection(data,before,after)

    @router.post("/handled", dependencies=[Depends(_require_clinical_key)])
    async def set_handled(body: SetHandledRequest, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "private, no-store"
        key = _settings()
        await _set_handled(key, body.todo_id)
        return {"handled": True}

    @router.get("/requests", dependencies=[Depends(_require_clinical_key)])
    async def requests(response: Response, count_only: bool = False) -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        return await _requests_source(_settings(), count_only=count_only)

    @router.get("/requests/context", dependencies=[Depends(_require_clinical_key)])
    async def request_calendar(response: Response) -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        return await _requests_source(_settings(), calendar=True)

    @router.post("/requests/context/handled", dependencies=[Depends(_require_clinical_key)])
    async def calendar_handled(body: SetRequestHandled, response: Response) -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        return await _requests_source(_settings(), action=body, calendar=True)

    @router.post("/requests/handled", dependencies=[Depends(_require_clinical_key)])
    async def request_handled(body: SetRequestHandled, response: Response) -> dict:
        response.headers["Cache-Control"] = "private, no-store"
        return await _requests_source(_settings(), action=body)

    return router
