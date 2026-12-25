"""Only synthetic local clinical records, real authentication and persistence."""
from datetime import timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

import clinical_visit_brief as brief
import clinical_visit_preparation_store as vault
from clinical_calendar import ActualSchedule
from clinical_data import ClinicalPendingORM
from test_clinical_visit_preparation import prep_storage, link, request_body
from test_cockpit_appointment_chart import fixture, PATH, selection
from test_cockpit_synthetic_161 import setup

NOTES = dict(history=True, pending=True, questions=True, focus="Δοκιμή", material="Εικόνες",
             ask="Συνθετική ερώτηση", plan="Συνθετική σημείωση")


@pytest.fixture
def daily(fixture, monkeypatch):
    app, engine, c, patient, state = fixture
    for name in ("CLINICIAN_KEY", "SECRETARY_KEY", "SESSION_SECRET"):
        monkeypatch.setenv("COCKPIT_STAFF_" + name, name * 5)
    monkeypatch.setenv("COCKPIT_STAFF_AUTH_ENABLED", "1")
    assert c.post("/clinical/login", json={"key": "CLINICIAN_KEY" * 5}).status_code == 200

    async def schedule(target):
        return ActualSchedule(fetched_at=brief._utcnow(), coverage_start=target, coverage_end=target,
                              appointments=[state["source"]] * state.get("copies", 1))

    monkeypatch.setattr(brief, "_fresh_schedule", schedule)
    body = request_body(state)

    def call(endpoint="daily", code=200, **values):
        args = dict(target_date=body["target_date"]) if endpoint in ("daily", "daily-chart") else body
        res = c.post(PATH + endpoint, json={**args, **values})
        assert res.status_code == code, res.text[:250]
        if code == 200:
            assert "no-store" in res.headers["cache-control"]
            return res.json()
    return call, c, engine, patient, state


def test_binding_and_denial(daily):
    call, c, engine, patient, state = daily
    assert call()["rows"][0]["state"] == "unlinked"
    link(c, state)
    row = call()["rows"][0]
    assert "patient_id" not in row and "items" not in row
    state["copies"] = 2
    call(code=409)
    state["copies"] = 1
    state["source"] = state["source"].model_copy(update={"patient_display_name": "Άλλο δείγμα"})
    assert call()["rows"][0]["state"] == "unlinked"
    call("daily-read", 409, context=row["context"])
    c.post("/clinical/login", json={"key": "SECRETARY_KEY" * 5})
    assert c.post(PATH+"daily", json={"target_date": request_body(state)["target_date"]}).status_code in (401,403)


def test_carry_and_changed_source(daily, monkeypatch):
    call, c, engine, patient, state = daily
    link(c, state)
    ctx = call()["rows"][0]["context"]
    read = call("daily-read", context=ctx)
    assert read["previous"]["source_encounter_id"] == patient["source_encounter_id"]
    assert read["tasks"] and read["state"] == "todo"
    save = dict(context=ctx, review=NOTES, action="complete", acknowledge=False, token=read["token"])
    saved = call("daily-save", **save)
    assert saved["state"] == "ready"
    call("daily-save", 409, **save)
    with Session(engine) as db:
        item = db.scalar(select(vault.PreparationDraft).where(vault.PreparationDraft.booking_key != vault.MARKER))
        assert NOTES["plan"].encode() not in item.ciphertext
        assert db.get(ClinicalPendingORM, patient["pending_id"]).status in brief.OPEN_PENDING
    future = brief._utcnow() + timedelta(days=1)
    monkeypatch.setattr(brief, "_utcnow", lambda: future)
    monkeypatch.setattr(vault, "_now", lambda db: future.replace(tzinfo=None))
    assert call()["rows"][0]["state"] == "ready"
    with Session(engine) as db:
        db.get(ClinicalPendingORM, patient["pending_id"]).description = "Νέο συνθετικό στοιχείο"
        db.commit()
    call("daily-save", 409, **{**save, "token":saved["token"]})
    changed = call("daily-read", context=ctx)
    assert changed["changes"] == ["tasks"] and changed["review"] == NOTES
    save.update(token=changed["token"])
    call("daily-save", 409, **save)
    save.update(acknowledge=True)
    assert call("daily-save", **save)["state"] == "ready"
    state["source"] = state["source"].model_copy(update={"reason":"Νέος λόγος"})
    call("daily-read", 409, context=ctx)
    next_row = call()["rows"][0]
    assert next_row["changes"] == ["booking"]
    assert call("daily-read",context=next_row["context"])["review"] == NOTES
    revoke = dict(booking_uid="chart-fixture", expected_revision=1, request_id=str(uuid4()))
    assert c.post(PATH+"chart-unlink",json=revoke).status_code == 200
    call("daily-read", 409, context=next_row["context"])
    link(c, state)
    assert call("daily-read", context=call()["rows"][0]["context"])["review"] is None


def test_partial_clear_and_expiry(daily, monkeypatch):
    call, c, engine, patient, state = daily
    link(c, state)
    ctx = call()["rows"][0]["context"]
    read = call("daily-read", context=ctx)
    save = dict(context=ctx, review={**NOTES,"pending":False}, action="save",
                acknowledge=False, token=read["token"])
    partial = call("daily-save", **save)
    assert partial["checked"] == ["history","questions"] and partial["state"] == "todo"
    save.update(token=partial["token"], action="complete")
    call("daily-save",409,**save)
    assert call("daily-save",**{**save,"action":"clear"})["review"] is None
    empty = call("daily-read",context=ctx)
    assert empty["review"] is None and empty["state"]=="todo" and empty["token"] != read["token"]
    call("daily-save",409,**{**save,"action":"save","token":read["token"]})
    assert call("daily-read",context=ctx)["review"] is None
    monkeypatch.setattr(vault, "_now", lambda db: (brief._utcnow()+timedelta(days=2)).replace(tzinfo=None))
    call("daily-read",409,context=ctx)


def test_missing_sources_and_ai_isolation(daily, monkeypatch):
    import clinical_visit_preparation as prep

    call, c, engine, patient, state = daily
    link(c, state)
    ctx = call()["rows"][0]["context"]
    read = call("daily-read", context=ctx)
    save = dict(context=ctx, review=NOTES, action="save", acknowledge=False, token=read["token"])
    saved = call("daily-save", **save)
    async def questions(facts):
        return "ready", [{"text":"Συνθετική ερώτηση;", "source_ids":[facts[0]["source_id"]]}]
    monkeypatch.setattr(prep, "prepare_questions", questions)
    req = {**request_body(state),"first_batch":False}
    assert c.post(PATH+"prepare-tomorrow",json=req).status_code==200
    updated = call("daily-read",context=ctx)
    assert updated["questions"] and updated["review"] == NOTES and updated["token"] == saved["token"]
    state["copies"]=2
    call("daily-read",409,context=ctx)
    state["copies"]=1
    original = prep.source_projection
    import clinical_daily_brief as module
    monkeypatch.setattr(module, "source_projection", lambda *args: {**original(*args),"partial":True})
    partial = call("daily-read",context=ctx)
    assert partial["state"]=="partial" and "questions" not in partial
    call("daily-save",409,**{**save,"action":"complete","acknowledge":True,"token":partial["token"]})
    monkeypatch.delenv("VISIT_PREPARATION_KEY")
    call(code=503)


def test_single_doctor_production_login_and_scope(daily, monkeypatch):
    from test_cockpit_synthetic_161 import KEY
    from clinical_staff_auth import STAFF_COOKIE
    call, c, engine, patient, state = daily
    link(c, state)
    staff = call()["rows"][0]["context"]
    monkeypatch.delenv("COCKPIT_STAFF_AUTH_ENABLED")
    assert c.post("/clinical/login", json={"key":KEY}).status_code==200
    ctx = call()["rows"][0]["context"]
    assert staff != ctx
    call("daily-read",409,context=staff)
    read = call("daily-read",context=ctx)
    saved = call("daily-save", context=ctx, token=read["token"], action="complete",
                 review=NOTES, acknowledge=False)
    assert saved["state"] == "ready" and call("daily-read",context=ctx)["review"] == NOTES
    with Session(engine) as db:
        event = db.scalar(select(brief.VisitBriefStaffAuditORM).where(
            brief.VisitBriefStaffAuditORM.event=="brief_complete"))
        assert event.principal_id == "shared-clinical-key"
    assert TestClient(c.app).post(PATH+"daily",json={"target_date":request_body(state)["target_date"]}).status_code==401
    c.cookies.set(STAFF_COOKIE,"invalid",path="/clinical")
    assert c.post(PATH+"daily",json={"target_date":request_body(state)["target_date"]}).status_code in (401,403,503)

def test_chart_day_requires_verified_link_and_clinician(daily):
    call, c, engine, patient, state = daily
    def rows():
        return call("daily-chart", patient_id="outside-synthetic-scope")["rows"]
    assert rows() == []
    link(c, state)
    assert call("daily-chart", patient_id="unrelated")["rows"] == []
    assert rows() == call()["rows"] and len(rows()) == 1
    assert not {"patient_id", "review", "items"}.intersection(rows()[0])
    state["source"] = state["source"].model_copy(update={"patient_display_name": "Άλλο δείγμα"})
    assert rows() == []
    c.post("/clinical/login", json={"key": "SECRETARY_KEY" * 5})
    assert c.post(PATH+"daily-chart", json={"target_date": request_body(state)["target_date"],
        "patient_id": "outside-synthetic-scope"}).status_code in (401, 403)
