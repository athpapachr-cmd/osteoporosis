"""Exercise the actual routers and production browser assets with an isolated fixture."""
from datetime import datetime, time
from pathlib import Path
import shutil
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

import clinical_visit_brief as brief
from clinical_calendar import ActualBooking, ActualSchedule
from clinical_data import utcnow
from clinical_patients_v2 import ZONE
from clinical_pending_one_tap import PendingEventBase
from clinical_staff_auth import STAFF_COOKIE
from test_cockpit_synthetic_161 import setup, login
from test_cockpit_cp1 import ctx, heidi_provider, HEIDI_TEXT, HEIDI_QUESTION

PID = "outside-synthetic-scope"
ROOT = "/clinical/patient/" + PID
WORK = ROOT + "/workspace"


@pytest.fixture
def clinical(setup, monkeypatch):
    app, engine = setup
    PendingEventBase.metadata.create_all(engine)
    c = login(app)
    c.post(ROOT + "/labs", json={"lab_date":"2025-01-02","values":{"ca":{"value":8,"unit":"mg/dL"}}}).raise_for_status()
    c.post(ROOT + "/labs", json={"lab_date":"2026-01-02","values":{"ca":{"value":9,"unit":"mg/dL"}}}).raise_for_status()

    def slot(day):
        return ActualBooking(uid="slot", start_at=datetime.combine(day,time(11),ZONE),
            end_at=datetime.combine(day,time(12),ZONE), clinic="test", patient_display_name="Synthetic",
            reason="Fixture", category="other")

    async def source(day):
        return ActualSchedule(fetched_at=datetime.now(ZONE), coverage_start=day, coverage_end=day,
                              appointments=[slot(day)])
    monkeypatch.setattr(brief, "_fresh_schedule", source)
    booking = slot(datetime.now(ZONE).date()).model_copy(update={"uid":"cal.com:slot"})
    with Session(engine) as db:
        db.add(brief.BookingPatientLinkORM(namespace=brief.NAMESPACE, booking_uid=booking.uid,
            patient_id=PID,state="chart_linked",revision=1,evidence_type=brief._chart_reference(booking),
            confirmed_at=utcnow(),updated_at=utcnow()))
        db.commit()
    return c, engine


def test_private_and_calibrated_links(clinical, monkeypatch):
    c, engine = clinical
    url = "/clinical/patients-v2/agenda"
    for p in (WORK, url, "/clinical/patients-v2"):
        assert TestClient(c.app).get(p).status_code == 401
        assert c.get(p).headers["cache-control"].endswith("no-store")
    assert c.get(url).json()["slots"][0]["patient"] == PID
    original = brief._fresh_schedule

    async def changed(day):
        result = await original(day)
        result.appointments[0].patient_display_name = "Different"
        return result

    async def ambiguous(day):
        result = await original(day)
        result.appointments *= 2
        return result

    monkeypatch.setattr(brief,"_fresh_schedule",changed)
    assert c.get(url).json()["slots"][0]["patient"] is None
    monkeypatch.setattr(brief,"_fresh_schedule",ambiguous)
    assert all(not x["patient"] for x in c.get(url).json()["slots"])
    c.cookies.set(STAFF_COOKIE,"invalid")
    assert c.get(WORK).status_code in (401,403)
    assert c.post(WORK,json={}).status_code in (401,403)


def test_versions_ownership_and_replay(clinical):
    c, engine = clinical
    before=c.get(WORK).json()
    body=dict(version=before["version"],request_id=str(uuid4()),kind="task",text="check")
    assert c.post(WORK,json={**body,"kind":"assessment","source":"foreign"}).status_code==409
    assert c.post(WORK,json={**body,"visit":"wrong"}).status_code==409
    created=c.post(WORK,json=body).json()
    assert c.post(WORK,json=body).json()==created
    assert c.post(WORK,json={**body,"text":"changed"}).status_code==409
    assert c.post(WORK,json={**body,"request_id":str(uuid4())}).status_code==409
    assert len(login(c.app).get(WORK).json()["entries"])==1
    assert c.get("/clinical/patients-v2").json()[0]["tasks"][0]["text"]=="check"
    done=dict(version=created["version"],request_id=str(uuid4()),kind="done",source=body["request_id"])
    c.post(WORK,json=done).raise_for_status()
    assert not c.get("/clinical/patients-v2").json()[0]["tasks"]
    assert c.get(WORK).json()["labs"]==before["labs"]


def test_patient_flow(clinical, heidi_provider, tmp_path):
    from playwright.sync_api import sync_playwright, expect
    c,engine=clinical
    context=ctx(c,PID)
    draft=c.post("/clinical/visit-capture/extract",json={"context_id":context,
        "encounter_date":"2026-10-18","source_kind":"heidi","text":HEIDI_TEXT}).json()["candidate"]
    draft["next_visit_focus"]=[]
    c.post("/clinical/visit-capture/save",json={"context_id":context,"candidate":draft}).raise_for_status()
    before=c.get(ROOT+"/chart").json()
    errors=[]
    def route(r):
        req=r.request
        url=urlsplit(req.url)
        assert url.netloc=="patients.test"
        path=url.path
        if path.startswith("/static/"):
            f=Path(path[1:])
            return r.fulfill(path=f/"index.html" if path.endswith("/") else f)
        if path.startswith((ROOT+"/","/clinical/patients-v2")):
            res=c.request(req.method,path+"?"+url.query,content=req.post_data_buffer,headers={"Content-Type":"application/json"})
            if res.status_code!=200:errors.append((path,res.status_code))
            return r.fulfill(status=res.status_code,json=res.json())
        return r.fulfill(json=dict(authenticated=True,staff_role="clinician",applications=[],cases=[],has_more=False,
                                   items=[],appointments=[],total=0,upcoming=[]))
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        p=browser.new_page(viewport={"width":1440,"height":960})
        p.set_default_timeout(4000)
        p.route("**/*",route)
        p.on("pageerror",lambda e:errors.append(str(e)))
        p.goto("https://patients.test/static/cockpit/?view=patients")
        def click(text):
            p.get_by_role("button",name=text,exact=True).first.click()
        def screen(name):
            assert p.evaluate("document.documentElement.scrollWidth <= innerWidth")
            p.screenshot(path=tmp_path/(name+".png"))
        expect(p.locator(".pv-name")).to_have_count(1)
        expect(p.locator(".pv-row.pv-label span")).to_have_count(4)
        screen("registry")
        click("Αύριο 1")
        p.locator(".pv-name").click()
        click("Εξετάσεις")
        expect(p.locator(".pv-scroll")).to_contain_text("9")
        screen("labs")
        click("Νέα τιμή")
        p.fill('[name="value"]','9,2')
        p.locator("dialog.pv .pv-primary").click()
        expect(p.locator(".pv-values[aria-pressed=true]")).to_contain_text("+0,2")
        click("Ιατρική εκτίμηση")
        p.fill('dialog.pv textarea','Έλεγχος σύγκρισης')
        p.locator("dialog.pv .pv-primary").click()
        expect(p.locator(".pv-pair").last).to_contain_text("Έλεγχος σύγκρισης")
        click("Κλινική πορεία")
        expect(p.locator(".pv-stop")).to_have_count(1)
        click("Επόμενη επίσκεψη")
        p.locator(".pv-new").click()
        p.locator("#doctorPopoverContent").get_by_text("Νέος ασθενής",exact=True).click()
        p.locator("dialog[open]").get_by_role("button",name="Κλείσιμο",exact=True).click()
        click("Έλεγχος επίσκεψης με AI")
        expect(p.locator(".pv-line").first).to_contain_text(HEIDI_QUESTION)
        click("Κράτησέ το")
        expect(p.locator(".pv-status")).to_contain_text("Αποθηκεύτηκε")
        screen("review")
        p.reload()
        click("Επόμενη επίσκεψη")
        expect(p.locator(".pv-line").first).to_contain_text(HEIDI_QUESTION)
        p.set_viewport_size({"width":390,"height":844})
        screen("mobile")
        p.locator("#captureOpen").click()
        expect(p.locator("#pvReminders")).to_contain_text(HEIDI_QUESTION)
        p.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
        assert HEIDI_QUESTION not in p.locator("body").text_content()
        assert c.get(ROOT+"/chart").json()==before
        assert not errors,errors
        browser.close()
