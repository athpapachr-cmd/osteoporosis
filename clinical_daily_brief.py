"""Temporary clinician preparation. No writes to charts, appointments or tasks."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from collections import Counter
from datetime import date, timedelta, timezone
from typing import Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

import clinical_visit_brief as brief
import clinical_visit_preparation_store as vault
from clinical_data import ClinicalPendingORM, PatientORM, SYNTHETIC_161_PATIENT_IDS
from clinical_pending_one_tap import project_lifecycle
from clinical_staff_auth import StaffActor
from clinical_visit_preparation import projection_digest, source_projection


class Day(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_date: date


class ChartDay(Day):
    patient_id: str = Field(strict=True, min_length=1, max_length=120)


class Detail(brief.ChartBookingIntent):
    target_date: date
    context: str = Field(pattern=r"^[a-f0-9]{64}$")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    history: bool
    pending: bool
    questions: bool
    focus: str = Field(max_length=1000)
    material: str = Field(max_length=1000)
    ask: str = Field(max_length=3500)
    plan: str = Field(max_length=2500)


class Save(Detail):
    token: str = Field(pattern=r"^[a-f0-9]{64}$")
    action: Literal["save", "complete", "clear"]
    review: Review
    acknowledge: bool


def _conflict():
    raise HTTPException(409, "Refresh the current day before continuing")


def _stamp(signing, label, *values):
    data = json.dumps([label, *values], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hmac.new(signing, b"daily-brief-v1\0" + data.encode(), hashlib.sha256).hexdigest()


def _now(db):
    return vault._now(db).replace(tzinfo=timezone.utc)


def _check_day(target, now, started):
    local = now.astimezone(brief.CYPRUS).date()
    if local != started or target not in (local, local + timedelta(days=1)):
        _conflict()


def _uid(value):
    return value if value.startswith("cal.com:") else "cal.com:" + value


def _bookings(schedule, target):
    counts = Counter(_uid(b.uid) for b in schedule.appointments)
    rows = []
    for b in schedule.appointments:
        start, end = brief._utc(b.start_at), brief._utc(b.end_at)
        if b.start_at.tzinfo is None or b.end_at.tzinfo is None or not start or not end or start >= end:
            _conflict()
        if start.astimezone(brief.CYPRUS).date() != target:
            continue
        uid = _uid(b.uid)
        if counts[uid] != 1 or len(uid) > 160 or not uid[8:].strip():
            _conflict()
        rows.append(b.model_copy(update={"uid": uid}))
    return sorted(rows, key=lambda b: b.start_at)


def _decode(row, key):
    raw = AESGCM(key).decrypt(row.nonce, row.ciphertext, vault._aad(row))
    return json.loads(raw)


def _evidence(db, patient, source, instant):
    projection = source_projection(db, patient, source, instant)
    pending = db.scalars(select(ClinicalPendingORM).where(
        ClinicalPendingORM.patient_id == patient,
        ClinicalPendingORM.status.in_(tuple(brief.OPEN_PENDING))
    ).order_by(ClinicalPendingORM.updated_at.desc(), ClinicalPendingORM.id.asc()).limit(21)).all()
    tasks = [{"id": item.id, "text": item.description, "owner": item.responsible_role,
              "trigger": item.trigger_text, "review": item.review_date, "status": item.status,
              "source": item.source_encounter_id, "updated": brief._utc(item.updated_at).isoformat(),
              "lifecycle": project_lifecycle(db, item)} for item in pending[:20]]
    if any(brief._utc(item.updated_at) > instant for item in pending[:20]):
        projection["partial"] = True
        tasks = [t for t in tasks if brief._utc(t["updated"]) <= instant]
    stamps = {
        "booking": brief._booking_observation(source),
        "visit": projection_digest({"previous": projection["previous"], "items": [
            f for f in projection["items"] if f["kind"] not in ("reason", "obligation_other")]}),
        "tasks": projection_digest({"tasks": tasks}),
        "coverage": str(projection["partial"]),
    }
    return projection, tasks, stamps


def _store(db, row, key, day, encryption, value):
    if row is None:
        row = vault.PreparationDraft(booking_key=key, booking_date=day.isoformat(),
                                     expires_at=vault._expiry(day))
        db.add(row)
    row.generation = secrets.token_hex(32)
    row.nonce = os.urandom(12)
    row.ciphertext = AESGCM(encryption).encrypt(
        row.nonce, json.dumps(value, ensure_ascii=False).encode(), vault._aad(row))
    db.flush()
    return row


def _state(db, actor, source, req, keys, started):
    day = req.target_date
    saving, detail = isinstance(req, Save), isinstance(req, Detail)
    query = select(brief.BookingPatientLinkORM).where(
        brief.BookingPatientLinkORM.namespace == brief.NAMESPACE,
        brief.BookingPatientLinkORM.booking_uid == source.uid)
    link = db.scalar(query.with_for_update() if detail else query)
    # A chart cannot discover other bookings, even if a display name is shared.
    scoped = isinstance(req, ChartDay)
    if scoped and (not link or link.patient_id != req.patient_id):
        return None
    result = {"booking": brief._booking_card(source), "state": "unlinked"}
    if (not source.patient_display_name.strip() or not link or link.state != "chart_linked"
            or link.patient_id in SYNTHETIC_161_PATIENT_IDS
            or not hmac.compare_digest(link.evidence_type, brief._chart_reference(source))):
        if detail:
            _conflict()
        brief._record_access(db, actor, source.uid, "brief_schedule", "allowed")
        return None if scoped else result

    encryption, signing = keys
    patient = link.patient_id
    key = _stamp(signing, "review", actor.principal_id, source.uid, str(day), patient, link.revision)
    context = _stamp(signing, "context", key, brief._booking_observation(source))
    if detail and not hmac.compare_digest(req.context, context):
        _conflict()
    if detail:
        vault._marker(db, signing)
    row = db.get(vault.PreparationDraft, key, with_for_update=saving)
    instant = _now(db)
    _check_day(day, instant, started)
    if row and (row.booking_date != day.isoformat() or row.expires_at != vault._expiry(day)
                or row.expires_at <= instant.replace(tzinfo=None)):
        _conflict()
    saved = _decode(row, encryption) if row else {}
    projection, tasks, stamps = _evidence(db, patient, source, instant)
    previous = saved.get("stamps", {})
    delta = [k for k in stamps if previous and previous.get(k) != stamps[k]]
    token = _stamp(signing, "version", context, stamps, row.generation if row else None)
    if saving:
        if not hmac.compare_digest(token, req.token):
            _conflict()
        if req.action == "clear":
            # A fresh empty generation prevents older tabs restoring cleared notes.
            saved, delta = {}, []
            row = _store(db, row, key, day, encryption, saved)
        else:
            review = req.review
            complete = req.action == "complete"
            if complete and (projection["partial"] or not all((review.history, review.pending,
                    review.questions)) or (delta and not req.acknowledge)):
                _conflict()
            # Saving unfinished edits must not acknowledge intervening changes.
            if complete:
                previous, delta = stamps, []
            saved = dict(review=review.model_dump(), stamps=previous or stamps, complete=complete,
                         saved_at=instant.isoformat())
            row = _store(db, row, key, day, encryption, saved)
        token = _stamp(signing, "version", context, stamps, row.generation if row else None)
    state = ("partial" if projection["partial"] else "changed" if delta else
             "ready" if saved.get("complete") else "todo")
    checked = [k for k in ("history", "pending", "questions") if saved.get("review", {}).get(k)]
    result.update(state=state, context=context, changes=delta, checked=checked,
                  saved_at=saved.get("saved_at"), pending_count=len(tasks))
    if detail:
        chart = db.get(PatientORM, patient)
        if not chart:
            _conflict()
        result.update(token=token, chart_dob=(chart.demographics_json or {}).get("dob"), review=saved.get("review"), patient_id=patient,
                      chart_name=(chart.demographics_json or {}).get("full_name") or "Κλινικός φάκελος",
                      items=projection["items"], previous=projection["previous"], tasks=tasks,
                      partial=projection["partial"])
        # Optional AI proposals are read only if every current binding still agrees.
        draft = db.get(vault.PreparationDraft, vault._opaque(signing, source.uid))
        if (draft and draft.ciphertext and draft.booking_date == str(day)
                and draft.expires_at > instant.replace(tzinfo=None) and not projection["partial"]):
            ai = _decode(draft, encryption)
            if (ai.get("uid"), ai.get("day"), ai.get("patient_id"), ai.get("revision"),
                ai.get("source"), ai.get("observation"), ai.get("generation")) == (
                    source.uid, str(day), patient, link.revision, projection_digest(projection),
                    stamps["booking"], draft.generation):
                result.update(questions=ai["questions"], ai_status=ai["ai_status"])
    brief._record_access(db, actor, source.uid, "brief_" + (req.action if saving else "open" if detail else "status"),
                         "allowed", patient, link.revision)
    return result


def attach(router, engine, secured, clinician):
    async def run(req, request, actor):
        day = req.target_date
        started = brief._utcnow().astimezone(brief.CYPRUS).date()
        if day not in (started, started + timedelta(days=1)):
            _conflict()
        rows = _bookings(await brief._fresh_schedule(day), day)
        if isinstance(req, Detail):
            rows = [item for item in rows if item.uid == req.booking_uid]
            if len(rows) != 1:
                _conflict()
        if clinician(request) != actor:
            _conflict()
        try:
            with Session(engine) as db, db.begin():
                if engine.dialect.name == "postgresql":
                    if not isinstance(req, Save):
                        db.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
                    db.execute(text("SET LOCAL lock_timeout = '2s'"))
                    if isinstance(req, Save):
                        db.execute(text("LOCK TABLE clinical_encounters, clinical_pending_items, clinical_pending_checkpoint_events IN SHARE MODE"))
                keys = vault.keys()
                if not isinstance(req, Detail):
                    vault._marker(db, keys[1])
                data = [item for b in rows
                        if (item := _state(db, actor, b, req, keys, started)) is not None]
                db.flush()
                _check_day(day, _now(db), started)
                clinician(request)
        except (SQLAlchemyError, InvalidTag, ValueError, TypeError):
            raise HTTPException(503, "Daily briefing unavailable") from None
        return data[0] if isinstance(req, Detail) else {"day": day, "rows": data}

    @router.post("/visit-brief/daily", dependencies=secured)
    async def daily(req: Day, request: Request, actor: StaffActor = Depends(clinician)):
        return await run(req, request, actor)

    @router.post("/visit-brief/daily-chart", dependencies=secured)
    async def chart_day(req: ChartDay, request: Request, actor: StaffActor = Depends(clinician)):
        return await run(req, request, actor)

    @router.post("/visit-brief/daily-read", dependencies=secured)
    async def read(req: Detail, request: Request, actor: StaffActor = Depends(clinician)):
        return await run(req, request, actor)

    @router.post("/visit-brief/daily-save", dependencies=secured)
    async def save(req: Save, request: Request, actor: StaffActor = Depends(clinician)):
        return await run(req, request, actor)
