"""Clinical Pending checkpoint owner, extended from #166; explicit schema installation.
Normal chart writes reuse protected clinical access; staff sessions retain strict role checks.
"""
from __future__ import annotations

import os
import secrets
import re
from contextlib import contextmanager
from datetime import date, datetime
from zoneinfo import ZoneInfo
from typing import Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import Column, DateTime, Integer, JSON, String, UniqueConstraint, select, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import DeclarativeBase, Session

from clinical_staff_auth import StaffActor, require_staff_clinician, STAFF_COOKIE
from clinical_data import (
    ClinicalPendingORM, EncounterORM, PatientORM, utcnow,
)


class PendingEventBase(DeclarativeBase):
    pass


class PendingCheckpointEventORM(PendingEventBase):
    __tablename__ = "clinical_pending_checkpoint_events"
    __table_args__ = (UniqueConstraint("pending_id", "revision", name="uq_clinical_pending_checkpoint_event_revision"),)

    id = Column(String(36), primary_key=True)
    idempotency_key = Column(String(100), nullable=False, unique=True)
    pending_id = Column(String(36), nullable=False, index=True)
    patient_id = Column(String(120), nullable=False, index=True)
    checkpoint_key = Column(String(64), nullable=False)
    plan_version = Column(Integer, nullable=False)
    kind = Column(String(32), nullable=False)
    retracts_event_id = Column(String(36), nullable=True)
    revision = Column(Integer, nullable=False)
    recorded_at = Column(DateTime, nullable=False)
    actor_principal_id = Column(String(64), nullable=False)
    actor_role = Column(String(32), nullable=False)
    plan_json = Column(JSON, nullable=True)


class CheckpointAction(BaseModel):
    model_config = {"extra": "forbid"}
    checkpoint_key: str = Field(min_length=1, max_length=64)
    observation: Literal["yes_confirmed", "not_yet_observed", "retracted"]
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")
    retracts_event_id: Optional[str] = Field(default=None, max_length=36)
    encounter_id: Optional[str] = Field(default=None, min_length=1, max_length=180)



class VisitCaptureCheckpointStep(BaseModel):
    key: str
    question: str
    meaning: str
    required: Literal[True] = True
    attesting_role: Literal["clinician"] = "clinician"

class VisitCaptureCheckpointPlan(BaseModel):
    version: Literal[1] = 1
    steps: list[VisitCaptureCheckpointStep]

PLANS = {
    "examination": [("ordered", "Ζητήθηκε η εξέταση;", "Ζητήθηκε η εξέταση"),
                    ("performed", "Πραγματοποιήθηκε η εξέταση;", "Πραγματοποιήθηκε η εξέταση"),
                    ("received", "Παραλήφθηκαν τα αποτελέσματα;", "Παραλήφθηκαν τα αποτελέσματα"),
                    ("reviewed", "Έγινε ιατρική αξιολόγηση;", "Έγινε ιατρική αξιολόγηση")],
    "material_images": [("received", "Παραλήφθηκε το CD;", "Παραλήφθηκε το CD"),
                        ("images_reviewed", "Εξετάστηκαν οι εικόνες;", "Εξετάστηκαν οι εικόνες")],
    "document": [("received", "Παραλήφθηκε το έγγραφο;", "Παραλήφθηκε το έγγραφο"),
                 ("report_read", "Διαβάστηκε το πόρισμα;", "Διαβάστηκε το πόρισμα")],
    "completion": [("completed", "Ολοκληρώθηκε η ενέργεια;", "Ολοκληρώθηκε η ενέργεια")],
}

class PendingLifecycleAction(BaseModel):
    model_config = {"extra": "forbid"}
    action: Literal["cancel", "restore", "delete_permanently"]
    expected_revision: int = Field(ge=0)
    cancellation_event_id: str | None = Field(default=None, max_length=36)
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")

class WorklistChoice(BaseModel):
    """Where to revisit a task. Does not confirm any clinical step."""
    model_config = {"extra": "forbid", "strict": True}
    mode: Literal["visit", "attention", "information", "default", "next_visit", "waiting", "review", "undo"]
    not_performed: bool = False
    reminder: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")


class PendingMetadataEdit(BaseModel):
    """Explicit clinician correction of current task metadata, not a visit edit."""
    model_config = {"extra": "forbid"}
    item_type: str = Field(min_length=1, max_length=120)
    review_date: str | None
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")

    @field_validator("review_date")
    @classmethod
    def real_calendar_date(cls, value):
        if value is not None:
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                raise ValueError("Invalid calendar date")
            try:
                if date.fromisoformat(value).isoformat() != value:
                    raise ValueError("Invalid calendar date")
            except ValueError:
                raise ValueError("Invalid calendar date") from None
        return value


class AssignmentMetadataEdit(BaseModel):
    model_config = {"extra": "forbid"}
    task_category: Literal["appointment", "results", "referral", "documents", "surgery", "message", "medication", "other"] | None
    task_priority: Literal["normal", "high"] | None
    instructions: str | None = Field(max_length=2000)
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")


class AdoptPlan(BaseModel):
    model_config = {"extra": "forbid"}
    expected_revision: int = Field(default=0, ge=0)
    template: Literal["material_images", "document", "completion", "examination"]
    first_checkpoint_key: str | None = Field(default=None,max_length=64)
    first_observation: Literal["yes_confirmed", "not_yet_observed"] | None = None
    idempotency_key: str = Field(min_length=16, max_length=100, pattern=r"^[a-zA-Z0-9_-]+$")

def installed(engine):
    return inspect(engine).has_table(PendingCheckpointEventORM.__tablename__)

def actor_for(request, patient):
    # Presence, not truthiness: an invalid/empty staff cookie never falls back.
    if STAFF_COOKIE in request.cookies:
        return require_staff_clinician(request)
    expected = os.environ.get("CLINICAL_DATA_KEY", "")
    supplied = request.headers.get("x-clinical-key", "")
    if expected and secrets.compare_digest(supplied, expected):
        return StaffActor("shared-clinical-key", "shared_clinical_key")
    raise HTTPException(401, "Clinical sign-in required")

def can_write(request, patient):
    try:
        actor_for(request, patient)
        return True
    except HTTPException:
        return False

def _signed_source(session, row):
    source=session.get(EncounterORM,row.source_encounter_id)
    payload=source.payload_json if source else None
    signed=payload.get("_visit_capture_v1") if isinstance(payload,dict) else None
    if (not source or source.patient_id!=row.patient_id or source.status not in ("completed","amended")
            or not isinstance(signed,dict) or signed.get("signed") is not True or not signed.get("signed_at")):
        raise HTTPException(409,"Pending source is not signed")
    return signed

def _current_member(session,row):
    signed=_signed_source(session,row)
    ids=signed.get("pending_ids");candidate=signed.get("candidate")
    items=candidate.get("pending") if isinstance(candidate,dict) else None
    if (not isinstance(ids,list) or not isinstance(items,list) or len(ids)!=len(items)
            or any(not isinstance(i,str) or not i for i in ids)
            or len(set(ids))!=len(ids) or ids.count(row.id)!=1):
        raise HTTPException(409,"Pending is not a current signed member")
    item=items[ids.index(row.id)]
    if not isinstance(item,dict) or not isinstance(item.get("item_type"),str) or not item["item_type"].strip():
        raise HTTPException(409,"Pending signed membership is malformed")
    # Audited metadata may change the row's category/date without changing
    # its signed identity. Never compare those mutable values to the source.

def _lock_conflict(error):
    code=getattr(error.orig,"sqlite_errorcode",None)
    return ((isinstance(code,int) and code & 255 in (5,6)) or
            (getattr(error.orig,"sqlstate",None) or getattr(error.orig,"pgcode",None))
            in ("40001","40P01","55P03"))

def _events(session,row):
    return session.scalars(select(PendingCheckpointEventORM).where(
        PendingCheckpointEventORM.pending_id==row.id,PendingCheckpointEventORM.patient_id==row.patient_id
    ).order_by(PendingCheckpointEventORM.revision)).all()

def _approved_plan(events):
    plans=[e for e in events if e.kind=="plan_approved"]
    if not plans:return None
    if len(plans)!=1:raise HTTPException(409,"Ambiguous plan")
    return VisitCaptureCheckpointPlan.model_validate(plans[0].plan_json)

def _revision(events):return max((e.revision for e in events),default=0)

def _effective(events):
    retracted={e.retracts_event_id for e in events if e.kind=="retracted"}
    confirmed={e.checkpoint_key:e for e in events if e.kind=="yes_confirmed" and e.id not in retracted}
    not_yet={e.checkpoint_key:e.recorded_at for e in events if e.kind=="not_yet_observed"}
    return confirmed,not_yet

def project_lifecycle(session,row,events=None):
    if events is None:
        events=_events(session,row)
    # Later clinical events always supersede an earlier display preference.
    route = {}
    # A revision-bound undo reverses just the immediately preceding routing
    # event. Both remain in the audit trail, neither changes checkpoint truth.
    effective = []
    for event in events:
        if event.kind=="assignment_metadata":
            continue
        if event.kind=="worklist" and (event.plan_json or {}).get("mode")=="undo":
            if effective and effective[-1].kind=="worklist":
                effective.pop()
        else:
            effective.append(event)
    if effective and effective[-1].kind == "worklist" and row.status in ("open","awaiting_patient","awaiting_result"):
        value = effective[-1].plan_json or {}
        if value.get("mode") in ("visit", "attention", "information", "next_visit", "waiting", "review"):
            route = {"worklist": {"mode": value["mode"], "reminder": value.get("reminder")}}
            if value.get("not_performed") is True:
                route["worklist"]["not_performed"] = True
    checks = [e.recorded_at.isoformat()+"Z" for e in effective if e.kind=="worklist"
              and (e.plan_json or {}).get("not_performed") is True]
    if checks:
        route["not_performed_checks"] = checks
    active=next((e for e in reversed(events) if e.kind in ("cancelled","reopened")),None)
    assignment=next((e.plan_json for e in reversed(events) if e.kind=="assignment_metadata"),None)
    return {**route, "assignment":assignment, "revision":_revision(events), "cancellation_event_id":active.id if active and active.kind=="cancelled" and row.status=="cancelled" else None}

def project_checkpoint(session,row,events=None):
    if events is None:
        events=_events(session,row)
    plan=_approved_plan(events)
    if plan is None or row.status=="deleted":return None
    confirmed,not_yet=_effective(events)
    steps=[dict(key=step.key,question=step.question,meaning=step.meaning,
        state="confirmed" if step.key in confirmed else "not_yet" if step.key in not_yet else "unknown",
        event_id=confirmed[step.key].id if step.key in confirmed else None,
        encounter_id=(confirmed[step.key].plan_json or {}).get("encounter_id") if step.key in confirmed else None,
        recorded_at=(confirmed[step.key].recorded_at.isoformat()+"Z") if step.key in confirmed else None,
        observed_not_yet_at=not_yet[step.key].isoformat()+"Z" if step.key in not_yet else None)
        for step in plan.steps]
    labels={step.key:step.meaning for step in plan.steps}
    return {"pending_id":row.id,"patient_id":row.patient_id,"source_encounter_id":row.source_encounter_id,
        "revision":_revision(events),"plan_version":plan.version,"status":row.status,"steps":steps,
        "next_checkpoint":next((step for step in steps if step["state"]!="confirmed"),None),
        "confirmed_keys":list(confirmed),"completed":all(step.key in confirmed for step in plan.steps),
        "history":[{"id":e.id,"checkpoint_key":e.checkpoint_key,"kind":e.kind,"recorded_at":e.recorded_at.isoformat()+"Z",
            "label":("Αναίρεση · " if e.kind=="retracted" else "Όχι ακόμη · " if e.kind=="not_yet_observed" else "")+labels.get(e.checkpoint_key,"Παρακολούθηση υποχρέωσης"),
            "retracts_event_id":e.retracts_event_id} for e in events if e.kind not in ("plan_approved","cancelled","reopened","permanently_deleted","metadata_corrected","worklist","assignment_metadata")]}

def cancel_pending(db,row,actor,expected_revision,idempotency_key):
    """Same cancellation owner, also used inside an atomic visit amendment."""
    _signed_source(db,row)
    if _revision(_events(db,row))!=expected_revision or row.status not in ("open","awaiting_patient","awaiting_result","resolved"):
        raise HTTPException(409,"Pending cannot be cancelled")
    metadata={"previous_status":row.status,"previous_resolution_event_id":row.resolution_event_id}
    event=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key=idempotency_key,pending_id=row.id,
        patient_id=row.patient_id,checkpoint_key="__lifecycle__",plan_version=1,kind="cancelled",
        retracts_event_id=None,revision=expected_revision+1,recorded_at=utcnow(),
        actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=metadata)
    row.status="cancelled";row.resolution_event_id=None;row.updated_at=event.recorded_at
    db.add(event)
    return event

@contextmanager
def pending_write_session(engine):
    """One transaction for Pending writes and their existing amendment owner."""
    with Session(engine) as db:
        try:
            if engine.dialect.name=="sqlite":
                # SQLite has no row locks: reserve its writer before reads.
                db.connection().exec_driver_sql("BEGIN IMMEDIATE")
            yield db
        except OperationalError as error:
            db.rollback()
            if _lock_conflict(error):
                raise HTTPException(409,"Pending changed; reload") from None
            raise

def attach_pending_one_tap_routes(router,engine,protected):
    def load(db,patient_id,pending_id,request,allow_deleted=False):
        if not installed(db.connection()):raise HTTPException(503,"Checkpoint storage is not installed")
        identity=db.execute(select(ClinicalPendingORM.patient_id,ClinicalPendingORM.source_encounter_id)
            .where(ClinicalPendingORM.id==pending_id)).first()
        if not identity or identity.patient_id!=patient_id:raise HTTPException(404,"Pending not found")
        patient=db.get(PatientORM,patient_id)
        # Same order as visit amendment: Encounter, then Pending. Discovery
        # above is not authorization; refresh and recheck after both locks.
        source=db.scalar(select(EncounterORM).where(EncounterORM.id==identity.source_encounter_id)
            .with_for_update().execution_options(populate_existing=True))
        row=db.scalar(select(ClinicalPendingORM).where(ClinicalPendingORM.id==pending_id)
            .with_for_update().execution_options(populate_existing=True))
        if not patient or not row or row.patient_id!=patient_id:raise HTTPException(404,"Pending not found")
        if not source or row.source_encounter_id!=source.id or source.patient_id!=patient_id:
            raise HTTPException(409,"Pending source changed; reload")
        actor=actor_for(request,patient);_signed_source(db,row)
        if row.status=="deleted" and not allow_deleted:raise HTTPException(409,"Pending was permanently deleted")
        return row,actor

    def replay(db,row,actor,key,kind,checkpoint,retract=None,plan=None,check_plan=True,expected_revision=None):
        e=db.scalar(select(PendingCheckpointEventORM).where(PendingCheckpointEventORM.idempotency_key==key))
        if e is None:return None
        if (e.patient_id!=row.patient_id or e.pending_id!=row.id or e.actor_principal_id!=actor.principal_id or e.actor_role!=actor.role
            or e.kind!=kind or e.checkpoint_key!=checkpoint or e.retracts_event_id!=retract or (check_plan and e.plan_json!=plan) or (expected_revision is not None and e.revision!=expected_revision+1)):
            raise HTTPException(409,"Idempotency conflict")
        return {"event_id":e.id,"replayed":True,"current":project_checkpoint(db,row)}

    def commit(db):
        try:db.commit()
        except IntegrityError:
            db.rollback();raise HTTPException(409,"Checkpoint changed; reload") from None

    @router.post("/patient/{patient_id}/pending/{pending_id}/worklist",dependencies=protected)
    def route_obligation(patient_id:str,pending_id:str,action:WorklistChoice,request:Request):
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request)
            _current_member(db,row)
            desired={"mode":action.mode,"reminder":action.reminder}
            if action.not_performed:
                if action.mode not in ("next_visit","review","waiting"):
                    raise HTTPException(422,"Choose a follow-up for this observation")
                desired["not_performed"]=True
            prior=replay(db,row,actor,action.idempotency_key,"worklist","__worklist__",
                         plan=desired,expected_revision=action.expected_revision)
            if prior:
                return {"replayed":True,"event_id":prior["event_id"],"lifecycle":project_lifecycle(db,row)}
            events=_events(db,row)
            if row.status not in ("open","awaiting_patient","awaiting_result") or _revision(events)!=action.expected_revision:
                raise HTTPException(409,"Reload active obligation")
            today=datetime.now(ZoneInfo("Asia/Nicosia")).date().isoformat()
            if action.mode=="undo":
                last=next((e for e in reversed(events) if e.kind!="assignment_metadata"),None)
                if (not last or last.kind!="worklist" or last.actor_principal_id!=actor.principal_id
                        or last.actor_role!=actor.role or (last.plan_json or {}).get("mode") in ("undo","information")):
                    raise HTTPException(409,"Reload active obligation")
            if action.mode in ("visit","review"):
                try:
                    valid=bool(action.reminder and date.fromisoformat(action.reminder).isoformat()==action.reminder)
                except ValueError:
                    valid=False
                if not valid or action.reminder<today or (action.mode=="visit" and action.reminder==today):
                    raise HTTPException(422,"Select a future reminder")
                if action.mode=="visit" and row.review_date and row.review_date<=today:
                    raise HTTPException(409,"Current deadline takes precedence")
            elif action.reminder is not None:
                raise HTTPException(422,"Unexpected reminder")
            event=PendingCheckpointEventORM(
                id=str(uuid4()),idempotency_key=action.idempotency_key,pending_id=row.id,
                patient_id=patient_id,checkpoint_key="__worklist__",plan_version=1,kind="worklist",
                revision=action.expected_revision+1,recorded_at=utcnow(),
                actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=desired)
            row.updated_at=event.recorded_at
            db.add(event)
            result={"replayed":False,"event_id":event.id,"lifecycle":project_lifecycle(db,row,[*events,event])}
            commit(db)
            return result

    @router.post("/patient/{patient_id}/pending/{pending_id}/assignment-metadata",dependencies=protected)
    def edit_assignment(patient_id:str,pending_id:str,action:AssignmentMetadataEdit,request:Request):
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request)
            desired=action.model_dump(include={"task_category","task_priority","instructions"})
            prior=replay(db,row,actor,action.idempotency_key,"assignment_metadata","__assignment__",
                         plan=desired,expected_revision=action.expected_revision)
            if prior:
                return {"replayed":True,"event_id":prior["event_id"],"lifecycle":project_lifecycle(db,row)}
            _current_member(db,row)
            events=_events(db,row)
            if row.responsible_role!="secretary" or row.status not in ("open","awaiting_patient","awaiting_result") or _revision(events)!=action.expected_revision:
                raise HTTPException(409,"Reload active secretary assignment")
            event=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key=action.idempotency_key,
                pending_id=row.id,patient_id=patient_id,checkpoint_key="__assignment__",plan_version=1,
                kind="assignment_metadata",revision=action.expected_revision+1,recorded_at=utcnow(),
                actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=desired)
            row.updated_at=event.recorded_at
            db.add(event)
            result={"replayed":False,"event_id":event.id,"lifecycle":project_lifecycle(db,row,[*events,event])}
            commit(db)
            return result

    @router.post("/patient/{patient_id}/pending/{pending_id}/metadata",dependencies=protected)
    def correct_metadata(patient_id:str,pending_id:str,action:PendingMetadataEdit,request:Request):
        """One exact Pending row, its signed source and the existing event audit."""
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request)
            existing=db.scalar(select(PendingCheckpointEventORM).where(
                PendingCheckpointEventORM.idempotency_key==action.idempotency_key))
            desired={"item_type":action.item_type,"review_date":action.review_date}
            if existing is not None:
                metadata=existing.plan_json or {}
                if (existing.patient_id!=patient_id or existing.pending_id!=pending_id
                    or existing.actor_principal_id!=actor.principal_id
                    or existing.actor_role!=actor.role
                    or existing.kind!="metadata_corrected"
                    or existing.checkpoint_key!="__metadata__"
                    or existing.revision!=action.expected_revision+1
                    or metadata.get("after")!=desired):
                    raise HTTPException(409,"Metadata correction idempotency conflict")
                return {"replayed":True,"event_id":existing.id,
                        "current":{"item_type":row.item_type,"review_date":row.review_date,
                                   "status":row.status,"revision":project_lifecycle(db,row)["revision"]}}
            allowed={"investigation","test","result","document","follow_up","referral","other"}
            # Current-category eligibility applies only to a NEW event.
            if action.item_type!=row.item_type and action.item_type not in allowed:
                raise HTTPException(422,"Unsupported obligation category")
            if row.status not in ("open","awaiting_patient","awaiting_result","resolved"):
                raise HTTPException(409,"Inactive obligation cannot be edited")
            events=_events(db,row)
            if _revision(events)!=action.expected_revision:
                raise HTTPException(409,"Obligation was updated; reopen it before saving")
            before={"item_type":row.item_type,"review_date":row.review_date}
            if before==desired:
                return {"unchanged":True,"replayed":False,
                        "current":{**before,"status":row.status,"revision":_revision(events)}}
            now=utcnow()
            event=PendingCheckpointEventORM(
                id=str(uuid4()),idempotency_key=action.idempotency_key,
                pending_id=row.id,patient_id=patient_id,
                checkpoint_key="__metadata__",plan_version=1,kind="metadata_corrected",
                revision=action.expected_revision+1,recorded_at=now,
                actor_principal_id=actor.principal_id,actor_role=actor.role,
                plan_json={"before":before,"after":desired}
            )
            row.item_type=desired["item_type"]
            row.review_date=desired["review_date"]
            row.updated_at=now
            db.add(event)
            commit(db)
            return {"replayed":False,"event_id":event.id,
                    "current":{**desired,"status":row.status,
                               "revision":project_lifecycle(db,row)["revision"]}}

    @router.post("/patient/{patient_id}/pending/{pending_id}/checkpoint-plan",dependencies=protected)
    def adopt(patient_id:str,pending_id:str,action:AdoptPlan,request:Request):
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request)
            plan=VisitCaptureCheckpointPlan(steps=[VisitCaptureCheckpointStep(key=k,question=q,meaning=m) for k,q,m in PLANS[action.template]]).model_dump(mode="json")
            # The initial explicit observation is part of the replay identity.
            initial_key=action.first_checkpoint_key or plan["steps"][0]["key"]
            if initial_key not in {step["key"] for step in plan["steps"]} or (action.first_checkpoint_key and not action.first_observation):
                raise HTTPException(422,"Invalid initial checkpoint")
            plan["initial_checkpoint_key"] = initial_key
            plan["initial_observation"] = action.first_observation
            prior=replay(db,row,actor,action.idempotency_key,"plan_approved","__approved_plan__",plan=plan)
            if prior:return prior
            _current_member(db,row)
            if action.template == "examination" and row.item_type not in ("test", "investigation"):
                raise HTTPException(409, "Not an examination")
            if row.status not in ("open","awaiting_patient","awaiting_result"):raise HTTPException(409,"Plan cannot be adopted")
            events=_events(db,row)
            if _approved_plan(events) or _revision(events)!=action.expected_revision:
                raise HTTPException(409,"Plan cannot be adopted")
            plan_revision=_revision(events)+1 if events else 0
            event=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key=action.idempotency_key,pending_id=row.id,
                patient_id=patient_id,checkpoint_key="__approved_plan__",plan_version=1,kind="plan_approved",revision=plan_revision,
                recorded_at=utcnow(),actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=plan)
            db.add(event)
            if action.first_observation:
                observed=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key="first-"+event.id,pending_id=row.id,
                    patient_id=patient_id,checkpoint_key=initial_key,plan_version=1,kind=action.first_observation,revision=plan_revision+1,
                    recorded_at=utcnow(),actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=None)
                db.add(observed)
                complete=action.first_observation=="yes_confirmed" and len(plan["steps"])==1
                row.status="resolved" if complete else "open" if action.first_observation=="yes_confirmed" else row.status
                row.resolution_event_id=observed.id if complete else None;row.updated_at=observed.recorded_at
            commit(db)
            return {"event_id":event.id,"replayed":False,"current":project_checkpoint(db,row)}

    @router.post("/patient/{patient_id}/pending/{pending_id}/checkpoint",dependencies=protected)
    def confirm(patient_id:str,pending_id:str,action:CheckpointAction,request:Request):
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request)
            metadata = {"encounter_id": action.encounter_id} if action.encounter_id else None
            prior=replay(db,row,actor,action.idempotency_key,action.observation,action.checkpoint_key,action.retracts_event_id,plan=metadata)
            if prior:return prior
            _current_member(db,row)
            events=_events(db,row);plan=_approved_plan(events)
            if not plan or _revision(events)!=action.expected_revision:raise HTTPException(409,"Checkpoint revision changed")
            if action.checkpoint_key not in {s.key for s in plan.steps}:raise HTTPException(422,"Unknown checkpoint")
            if row.status not in ("open","awaiting_patient","awaiting_result","resolved"):raise HTTPException(409,"Pending is not eligible")
            if metadata:
                if action.observation != "yes_confirmed" or action.checkpoint_key not in ("performed", "reviewed"):
                    raise HTTPException(422, "Unexpected encounter")
                target = db.get(EncounterORM, action.encounter_id)
                source = db.get(EncounterORM, row.source_encounter_id)
                if (not target or target.patient_id != patient_id or target.status not in ("completed", "amended")
                        or target.encounter_date < source.encounter_date):
                    raise HTTPException(409, "Visit unavailable")
                signed = (target.payload_json or {}).get("_visit_capture_v1") or {}
                if not signed.get("signed") or not signed.get("candidate"):
                    raise HTTPException(409, "Unsigned visit")
            confirmed,_=_effective(events)
            if action.observation=="retracted":
                previous=confirmed.get(action.checkpoint_key)
                if not previous or previous.id!=action.retracts_event_id:raise HTTPException(409,"Confirmation is no longer active")
                del confirmed[action.checkpoint_key]
            else:
                if action.retracts_event_id or action.checkpoint_key in confirmed or row.status=="resolved":raise HTTPException(409,"Checkpoint already confirmed")
                if action.observation=="yes_confirmed":confirmed[action.checkpoint_key]=True
            event=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key=action.idempotency_key,pending_id=row.id,
                patient_id=patient_id,checkpoint_key=action.checkpoint_key,plan_version=plan.version,kind=action.observation,
                retracts_event_id=action.retracts_event_id,revision=action.expected_revision+1,recorded_at=utcnow(),
                actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=metadata)
            complete=all(step.key in confirmed for step in plan.steps)
            row.status="resolved" if complete else "open" if confirmed or action.observation=="retracted" else row.status
            row.resolution_event_id=event.id if complete else None;row.updated_at=event.recorded_at
            db.add(event);commit(db)
            return {"event_id":event.id,"replayed":False,"current":project_checkpoint(db,row)}

    @router.post("/patient/{patient_id}/pending/{pending_id}/lifecycle",dependencies=protected)
    def lifecycle(patient_id:str,pending_id:str,action:PendingLifecycleAction,request:Request):
        with pending_write_session(engine) as db:
            row,actor=load(db,patient_id,pending_id,request,allow_deleted=True)
            permanent=action.action=="delete_permanently"
            if row.status=="deleted" and not permanent:raise HTTPException(409,"Pending was permanently deleted")
            kind={"cancel":"cancelled","restore":"reopened","delete_permanently":"permanently_deleted"}[action.action]
            prior=replay(db,row,actor,action.idempotency_key,kind,"__lifecycle__",action.cancellation_event_id,
                         check_plan=False,expected_revision=action.expected_revision if permanent else None)
            if prior:return prior
            if action.action=="restore":_current_member(db,row)
            events=_events(db,row)
            if _revision(events)!=action.expected_revision:raise HTTPException(409,"Pending revision changed")
            if action.action=="cancel":
                if action.cancellation_event_id or row.status not in ("open","awaiting_patient","awaiting_result","resolved"):
                    raise HTTPException(409,"Pending cannot be cancelled")
                event=cancel_pending(db,row,actor,action.expected_revision,action.idempotency_key)
                commit(db)
                return {"event_id":event.id,"replayed":False,"current":project_checkpoint(db,row),"lifecycle":project_lifecycle(db,row)}
            else:
                current=next((e for e in reversed(events) if e.kind in ("cancelled","reopened","permanently_deleted")),None)
                if row.status!="cancelled" or not current or current.kind!="cancelled" or current.id!=action.cancellation_event_id:
                    raise HTTPException(409,"Cancellation is no longer active")
                metadata=None
                if permanent:
                    row.status="deleted";row.resolution_event_id=None
                else:
                    row.status=current.plan_json["previous_status"]
                    row.resolution_event_id=current.plan_json.get("previous_resolution_event_id")
            event=PendingCheckpointEventORM(id=str(uuid4()),idempotency_key=action.idempotency_key,pending_id=row.id,
                patient_id=patient_id,checkpoint_key="__lifecycle__",plan_version=1,kind=kind,
                retracts_event_id=action.cancellation_event_id,revision=action.expected_revision+1,recorded_at=utcnow(),
                actor_principal_id=actor.principal_id,actor_role=actor.role,plan_json=metadata)
            row.updated_at=event.recorded_at;db.add(event);commit(db)
            return {"event_id":event.id,"replayed":False,"current":project_checkpoint(db,row),"lifecycle":project_lifecycle(db,row)}
