"""Clinician-only projections and append-only adjuncts to the signed record."""
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from typing import Literal
from zoneinfo import ZoneInfo
import hmac
import re
import unicodedata

from fastapi import Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, UUID4
from sqlalchemy import Column, DateTime, JSON, String, UniqueConstraint, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from clinical_data import grounded_heidi_visit_focus, heidi_advice_grounded
from clinical_data import (
    ClinicalBase, ClinicalPendingORM, EncounterORM, LabSnapshotORM, PatientORM,
    SYNTHETIC_161_PATIENT_IDS, utcnow,
)
from clinical_pending_one_tap import actor_for, installed, project_lifecycle
from clinical_visit_amendments import digest

ZONE = ZoneInfo("Asia/Nicosia")
TEST_IDS = (*SYNTHETIC_161_PATIENT_IDS, "cockpit-cp1-test")
ACTIVE = ("open", "awaiting_patient", "awaiting_result")
STATUSES = ("completed", "amended")


class ChartEntry(ClinicalBase):
    __tablename__ = "clinical_chart_entries_v2"
    __table_args__ = (UniqueConstraint("patient_id", "base_version"),)
    id = Column(String, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    base_version = Column(String, nullable=False)
    actor = Column(String, nullable=False)
    body = Column(JSON, nullable=False)
    created_at = Column(DateTime, nullable=False)


class Entry(BaseModel):
    model_config = {"extra": "forbid", "str_strip_whitespace": True}
    request_id: UUID4
    version: str = Field(pattern=r"^[a-f0-9]{64}$")
    kind: Literal["call", "task", "task_update", "done", "review", "keep", "dismiss", "restore",
                  "measurement", "assessment", "problem_link", "problem_unlink", "problem_rename", "booking_problem"]
    problem_id: str = Field(default="", max_length=36)
    module_id: Literal["", "osteoporosis"] = ""
    text: str = Field(default="", max_length=2000)
    proposal: str = Field(default="", max_length=2000)
    source: str = Field(default="", max_length=180)
    visit: str = Field(default="", max_length=180)
    revision: int = Field(default=0, ge=0, strict=True)
    day: date | None = None
    unit: str = Field(default="", max_length=32)
    value: str = Field(default="", pattern=r"^-?[0-9]{1,8}([.][0-9]{1,6})?$")
    origin: Literal["", "Εργαστήριο", "Πόρισμα", "Αναφορά ασθενούς", "Ιατρείο"] = ""
    waiting: Literal["", "Ασθενής", "Κέντρο", "Γραμματεία", "Συνάδελφος"] = ""
    task_category: Literal["appointment", "results", "referral", "documents", "surgery", "message", "medication", "other"] | None = None
    task_priority: Literal["normal", "high"] | None = None
    instructions: str | None = Field(default=None, max_length=2000)


ASSIGNMENT_FIELDS = ("task_category", "task_priority", "instructions")


def assignment_projection(history):
    """Project one logical chart task from its append-only events."""
    tasks = {}
    for event in history:
        kind = event.get("kind")
        if kind == "task" and event.get("waiting") == "Γραμματεία":
            tasks[event["id"]] = dict(id=event["id"], text=event["text"], day=event.get("day"),
                created_at=event["at"], status="open", completed_at=None,
                **{key: event.get(key) for key in ASSIGNMENT_FIELDS})
        elif kind == "task_update" and event.get("source") in tasks:
            tasks[event["source"]].update({key: event[key] for key in ASSIGNMENT_FIELDS if key in event})
        elif kind == "done" and event.get("source") in tasks:
            tasks[event["source"]].update(status="done", completed_at=event["at"])
    return list(tasks.values())


def real(patient):
    return patient.patient_id not in TEST_IDS and not (patient.demographics_json or {}).get("synthetic_scenario")


def entries(db, pid):
    return list(db.scalars(select(ChartEntry).where(ChartEntry.patient_id == pid)
                           .order_by(ChartEntry.created_at, ChartEntry.id)))


def entry_view(row):
    return dict(row.body, id=row.id, at=row.created_at.replace(tzinfo=timezone.utc).isoformat())


def snapshot(db, pid, lock=False):
    def read(stmt):
        return db.scalars(stmt.with_for_update() if lock else stmt)

    latest = read(select(EncounterORM).where(
        EncounterORM.patient_id == pid, EncounterORM.status.in_(STATUSES)
    ).order_by(EncounterORM.encounter_date.desc(), EncounterORM.created_at.desc(),
               EncounterORM.id.desc()).limit(1)).first()
    labs = list(read(select(LabSnapshotORM).where(LabSnapshotORM.patient_id == pid)
                     .order_by(LabSnapshotORM.lab_date, LabSnapshotORM.id)))
    history = entries(db, pid)
    signed = (latest.payload_json or {}).get("_visit_capture_v1") or {} if latest else {}
    visit = latest.id if latest else ""
    rev = signed.get("revision", 0)
    results = [{"id": x.id, "date": x.lab_date, "values": x.values_json or {},
                "stamp": digest([x.id, x.updated_at, x.values_json])} for x in labs]
    version = digest([pid, visit, rev, [r["stamp"] for r in results], [e.id for e in history]])
    history_view = [entry_view(r) for r in history]
    return dict(patient_id=pid, version=version, visit=visit, revision=rev,
                labs=results, entries=history_view, problems=chart_problems(history_view),
                assignments=assignment_projection(history_view))


def problem_key(text):
    return " ".join(unicodedata.normalize("NFC", text).lower().replace("ς", "σ").split())


def chart_problems(history):
    problems = {}
    for entry in history:
        kind = entry["kind"]
        if kind not in ("problem_link", "problem_unlink", "problem_rename"):
            continue
        key = entry["problem_id"]
        if key not in problems:
            problems[key] = dict(id=key, name=entry["text"], module_id=entry["module_id"], visits=[])
        problem = problems[key]
        if kind == "problem_rename":
            problem["name"] = entry["text"]
        elif kind == "problem_link":
            problem["visits"].append(entry["source"])
        else:
            problem["visits"].remove(entry["source"])
    return list(problems.values())


def validate_problem(body, state, db):
    problems = state["problems"]
    match = next((p for p in problems if problem_key(p["name"]) == problem_key(body.text)), None)
    if body.day or body.waiting or len(body.text) > 100 or not body.text or body.module_id and body.kind != "problem_link":
        raise HTTPException(422, "Invalid problem")
    if body.kind == "booking_problem":
        if not match or match["id"] != body.problem_id or not match["visits"] or not re.fullmatch(r"[a-f0-9]{64}", body.source):
            raise HTTPException(409, "Booking problem unavailable")
        return
    if body.kind == "problem_rename":
        if body.source or not any(p["id"] == body.problem_id for p in problems) or (match and match["id"] != body.problem_id):
            raise HTTPException(409, "Problem name unavailable")
        return
    target = db.get(EncounterORM, body.source) if body.source else None
    if not target or target.patient_id != state["patient_id"] or target.status not in STATUSES:
        raise HTTPException(409, "Visit unavailable")
    signed = (target.payload_json or {}).get("_visit_capture_v1") or {}
    if not signed.get("signed") or not signed.get("candidate"):
        raise HTTPException(409, "Unsigned visit")
    if not match:
        if body.kind != "problem_link" or body.problem_id:
            raise HTTPException(409, "Problem changed")
        return
    linked = body.source in match["visits"]
    if body.problem_id != match["id"] or body.module_id or linked == (body.kind == "problem_link"):
        raise HTTPException(409, "Problem link changed")


def validate(body, state, db=None):
    if body.version != state["version"] or (body.visit, body.revision) != (state["visit"], state["revision"]):
        raise HTTPException(409, "Refresh chart")
    kind = body.kind
    prior = {r["id"]: r for r in state["entries"]}
    if (body.problem_id or body.module_id) and kind not in ("problem_link", "problem_unlink", "problem_rename", "booking_problem"):
        raise HTTPException(422, "Unexpected problem")
    if kind not in ("done", "task_update") and not body.text:
        raise HTTPException(422, "Missing text")
    provided = body.model_fields_set.intersection(ASSIGNMENT_FIELDS)
    if provided and (kind not in ("task", "task_update") or kind == "task" and body.waiting != "Γραμματεία"):
        raise HTTPException(422, "Unexpected assignment fields")
    if kind == "task_update" and (not provided or body.text or body.day or body.waiting or body.proposal):
        raise HTTPException(422, "Invalid assignment update")
    if body.proposal and kind != "keep":
        raise HTTPException(422, "Unexpected proposal")
    if kind == "review" and not body.visit:
        raise HTTPException(409, "No visit")
    if kind == "measurement":
        if not (body.value and body.unit and body.day and body.origin and len(body.text) <= 100
                and date(1900, 1, 1) <= body.day <= datetime.now(ZONE).date()):
            raise HTTPException(422, "Invalid measurement")
    elif body.value or body.unit or body.origin:
        raise HTTPException(422, "Invalid fields")
    if kind == "assessment":
        if not any(body.source == lab["stamp"] for lab in state["labs"]) and (
                prior.get(body.source, {}).get("kind") != "measurement"):
            raise HTTPException(409, "Measurement changed")
    elif kind in ("problem_link", "problem_unlink", "problem_rename", "booking_problem"):
        validate_problem(body, state, db)
    elif kind == "task_update":
        target = prior.get(body.source, {})
        if target.get("kind") != "task" or target.get("waiting") != "Γραμματεία" or any(
                r["kind"] == "done" and r["source"] == body.source for r in prior.values()):
            raise HTTPException(409, "Assignment changed")
    elif kind == "done":
        if prior.get(body.source, {}).get("kind") != "task" or any(
                r["kind"] == "done" and r["source"] == body.source for r in prior.values()):
            raise HTTPException(409, "Task changed")
    elif kind in ("keep", "dismiss", "restore"):
        if body.source and not any(
            r["kind"] in ("keep", "dismiss", "restore") and r["id"] == body.source
            and r["visit"] == body.visit and r["revision"] == body.revision for r in prior.values()
        ):
            raise HTTPException(409, "Reminder changed")
    elif body.source:
        raise HTTPException(422, "Unexpected reference")


def registry(db):
    result = {}
    for p in db.scalars(select(PatientORM).where(PatientORM.patient_id.not_in(TEST_IDS))):
        if not real(p):
            continue
        d = p.demographics_json or {}
        result[p.patient_id] = dict(id=p.patient_id, name=d.get("full_name") or d.get("name") or "Χωρίς όνομα",
                                    dob=d.get("dob"), phone=str(d.get("phone") or "")[-4:], tasks=[])
    # One row per patient, no individual chart fetches or draft fields.
    rank = func.row_number().over(partition_by=EncounterORM.patient_id, order_by=(
        EncounterORM.encounter_date.desc(), EncounterORM.created_at.desc(), EncounterORM.id.desc()))
    ranked = select(EncounterORM.id, rank.label("n")).where(EncounterORM.status.in_(STATUSES)).subquery()
    for v in db.scalars(select(EncounterORM).join(ranked, ranked.c.id == EncounterORM.id).where(ranked.c.n == 1)):
        if v.patient_id not in result:
            continue
        signed = (v.payload_json or {}).get("_visit_capture_v1") or {}
        c = signed.get("candidate") or {} if signed.get("signed") else {}
        result[v.patient_id].update(last=v.encounter_date, reason=(c.get("reason_for_visit") or {}).get("text"),
                                    next_day=(c.get("next_contact") or {}).get("when"))
    pending_assignment_storage = installed(db.connection())
    for t in db.scalars(select(ClinicalPendingORM).where(ClinicalPendingORM.status.in_(ACTIVE))):
        if t.patient_id in result:
            result[t.patient_id]["tasks"].append(dict(id=t.id, text=t.description, status=t.status,
                due=t.review_date, owner=(t.external_dependency_json or {}).get("actor"),
                responsible_role=t.responsible_role, kind=t.item_type,
                assignment=project_lifecycle(db,t).get("assignment") if t.responsible_role=="secretary" and pending_assignment_storage else None,
                assignment_storage_ready=pending_assignment_storage if t.responsible_role=="secretary" else None))
    extra = {}
    closed = set()
    for e in db.scalars(select(ChartEntry).where(ChartEntry.body["kind"].as_string().in_(("task", "task_update", "done")))
                        .order_by(ChartEntry.created_at, ChartEntry.id)):
        if e.patient_id not in result:
            continue
        if e.body["kind"] == "done":
            closed.add((e.patient_id, e.body["source"]))
        elif e.body["kind"] == "task_update":
            task = extra.get((e.patient_id, e.body["source"]))
            if task is not None:
                task.update({key: e.body[key] for key in ASSIGNMENT_FIELDS if key in e.body})
        else:
            extra[e.patient_id, e.id] = dict(e.body)
    for (pid, key), t in extra.items():
        if (pid, key) not in closed:
            item = dict(id=key, text=t["text"], personal=True, due=t.get("day"),
                        status="awaiting_result" if t.get("waiting") else "open", owner=t.get("waiting"))
            if t.get("waiting") == "Γραμματεία":
                item.update({field: t.get(field) for field in ASSIGNMENT_FIELDS})
            result[pid]["tasks"].append(item)
    return list(result.values())


def attach_patients(router, engine, protected):
    def doctor(request: Request, response: Response):
        response.headers["Cache-Control"] = "private, no-store"
        return actor_for(request, None)

    secured = [*protected, Depends(doctor)]

    @router.get("/patients-v2", dependencies=secured)
    def patients_v2():
        with Session(engine) as db:
            return registry(db)

    @router.get("/chart-assignments", dependencies=secured)
    def chart_assignments():
        with Session(engine) as db:
            patients = {p.patient_id: p for p in db.scalars(select(PatientORM)) if real(p)}
            grouped = {}
            for entry in db.scalars(select(ChartEntry).where(ChartEntry.body["kind"].as_string().in_(
                    ("task", "task_update", "done"))).order_by(ChartEntry.created_at, ChartEntry.id)):
                if entry.patient_id in patients:
                    grouped.setdefault(entry.patient_id, []).append(entry_view(entry))
            items = []
            for pid, history in grouped.items():
                d = patients[pid].demographics_json or {}
                name = d.get("full_name") or d.get("name") or "Χωρίς όνομα"
                items.extend(dict(item, patient_id=pid, patient_name=name, source="chart")
                             for item in assignment_projection(history))
            return {"source": "chart_assignments", "items": items}

    @router.get("/patients-v2/agenda", dependencies=secured)
    async def patient_agenda(tomorrow: bool = False, actor=Depends(doctor)):
        from clinical_visit_brief import (
            _fresh_schedule, _record_access, _chart_reference, BookingPatientLinkORM, NAMESPACE,
        )
        from clinical_calendar import ClinicalAppointmentClassificationORM
        day = datetime.now(ZONE).date() + timedelta(days=int(tomorrow))
        schedule = await _fresh_schedule(day)
        pairs = [(r.uid if r.uid.startswith("cal.com:") else "cal.com:" + r.uid, r)
                 for r in schedule.appointments]
        counts = Counter(uid for uid, _ in pairs)
        slots = []
        with Session(engine) as db:
            for uid, item in pairs:
                if not item.start_at.tzinfo or not item.end_at.tzinfo or item.end_at <= item.start_at:
                    raise HTTPException(503, "Unqualified agenda")
                if item.start_at.astimezone(ZONE).date() != day:
                    continue
                pid = None
                if counts[uid] == 1 and item.uid.strip() and len(uid) <= 160 and item.patient_display_name.strip():
                    link = db.get(BookingPatientLinkORM, (NAMESPACE, uid))
                    if (link and link.state == "chart_linked" and link.evidence_type
                            and hmac.compare_digest(link.evidence_type, _chart_reference(item.model_copy(update={"uid": uid})))):
                        patient = db.get(PatientORM, link.patient_id)
                        if patient and real(patient):
                            pid = link.patient_id
                            _record_access(db, actor, uid, "chart_link_read", "allowed", pid, link.revision)
                label = db.get(ClinicalAppointmentClassificationORM, uid)
                slots.append(dict(uid=uid, date=day, time=item.start_at.astimezone(ZONE).strftime("%H:%M"),
                                  patient=pid, name=item.patient_display_name, reason=item.reason,
                                  review=bool(label and label.visit_kind == "review"), ambiguous=counts[uid] != 1))
            db.commit()
        return dict(day=day, slots=sorted(slots, key=lambda x: x["time"]))

    @router.get("/patient/{pid}/workspace", dependencies=secured)
    def read_workspace(pid: str):
        with Session(engine) as db:
            patient_lock(db, pid, False)
            return snapshot(db, pid)

    @router.post("/patient/{pid}/workspace", dependencies=secured)
    async def append_workspace(pid: str, request: Request, actor=Depends(doctor)):
        try:
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > 16000:
                    raise ValueError()
            body = Entry.model_validate_json(bytes(raw))
        except ValueError:
            raise HTTPException(422, "Invalid entry") from None
        key = str(body.request_id)
        payload = body.model_dump(mode="json", exclude={"request_id", "version"})
        for field in ASSIGNMENT_FIELDS:
            if field not in body.model_fields_set:
                payload.pop(field, None)
        if body.kind == "problem_link" and not body.problem_id:
            payload["problem_id"] = key
        if not body.problem_id and not body.module_id and body.kind not in ("problem_link", "problem_unlink", "problem_rename", "booking_problem"):
            payload.pop("problem_id")
            payload.pop("module_id")
        with Session(engine) as db:
            patient_lock(db, pid, True)
            existing = db.get(ChartEntry, key)
            if existing:
                if (existing.patient_id, existing.actor, existing.body, existing.base_version) != (
                        pid, actor.principal_id, payload, body.version):
                    raise HTTPException(409, "Request conflict")
            else:
                validate(body, snapshot(db, pid, True), db)
                db.add(ChartEntry(id=key, patient_id=pid, actor=actor.principal_id,
                                  body=payload, base_version=body.version, created_at=utcnow()))
                try:
                    db.commit()
                except IntegrityError:
                    db.rollback()
                    raise HTTPException(409, "Refresh chart") from None
            return snapshot(db, pid)


def patient_lock(db, pid, lock):
    stmt = select(PatientORM).where(PatientORM.patient_id == pid)
    patient = db.scalar(stmt.with_for_update() if lock else stmt)
    if not patient or not real(patient):
        raise HTTPException(404, "Patient unavailable")


def review_workspace(db, pid, visit, actor, token, intent):
    state = snapshot(db, pid, True)
    if (visit, intent.revision) != (state["visit"], state["revision"]):
        raise HTTPException(409, "Refresh chart")
    binding = dict(kind="ai_review", visit=visit, revision=intent.revision,
                   fingerprint=digest([token, actor.role]))
    existing = db.get(ChartEntry, str(intent.request_id))
    if existing:
        if ((pid, actor.principal_id, intent.version) !=
                (existing.patient_id, existing.actor, existing.base_version)
                or any(existing.body.get(k) != v for k, v in binding.items())):
            raise HTTPException(409, "Request conflict")
        return state, binding, len(existing.body["suggestions"])
    if state["version"] != intent.version:
        raise HTTPException(409, "Refresh chart")
    return state, binding, None


def new_questions(candidate, state, suggestions):
    def key(text):
        value = " ".join(unicodedata.normalize("NFC", text).lower().split())
        return value.rstrip("?;").rstrip()

    seen = {key(x.text) for x in grounded_heidi_visit_focus(candidate)}
    choices = {}
    for event in state["entries"]:
        if (event["visit"], event["revision"]) != (state["visit"], state["revision"]):
            continue
        if event["kind"] == "ai_review":
            seen.update(key(x["text"]) for x in event["suggestions"])
        elif event["kind"] in ("keep", "dismiss", "restore"):
            root = event["source"] or event["id"]
            original = choices[root][0] if root in choices else key(event["proposal"] or event["text"])
            choices[root] = original, event
    for original, latest in choices.values():
        seen.add(original)
        if latest["kind"] != "dismiss":
            seen.add(key(latest["text"]))
    items = []
    for item in suggestions:
        identity = key(item.text)
        if (identity and identity not in seen and item.evidence_basis == "saved_visit"
                and item.source_anchors and item.provenance == ["heidi_today"]
                and item.purpose == candidate.reason_for_visit.text and heidi_advice_grounded(candidate, item)):
            items.append(item.model_dump(mode="json"))
            seen.add(identity)
    return items


def append_review(db, intent, actor, state, binding, items):
    pid = state["patient_id"]
    db.add(ChartEntry(id=str(intent.request_id), patient_id=pid, actor=actor.principal_id,
                      body=dict(binding, suggestions=items), base_version=intent.version, created_at=utcnow()))
    try:
        db.flush()
        updated = snapshot(db, pid)
        db.commit()
        return updated
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "Refresh chart") from None
