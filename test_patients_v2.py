"""Exercise the actual routers and production browser assets with an isolated fixture."""
from datetime import datetime, time
from pathlib import Path
import shutil
import json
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
    for p in (WORK, url, "/clinical/patients-v2", "/clinical/chart-assignments"):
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


def test_registry_keeps_responsibility_distinct_from_dependency(clinical):
    from clinical_data import ClinicalPendingORM
    c, engine = clinical
    now = utcnow()
    with Session(engine) as db:
        db.add(ClinicalPendingORM(id="pending-secretary", patient_id=PID, source_encounter_id="fixture-visit",
            item_type="test", description="Δοκιμή", status="open", responsible_role="secretary",
            external_dependency_json={"actor": "Κέντρο"}, provenance_json=[], created_at=now, updated_at=now))
        db.commit()
    task = next(t for t in c.get("/clinical/patients-v2").json()[0]["tasks"] if t["id"] == "pending-secretary")
    assert task["responsible_role"] == "secretary"
    assert task["owner"] == "Κέντρο"


def test_chart_assignments_preserve_identity_metadata_and_replay(clinical):
    from clinical_data import PatientORM
    c, engine = clinical
    assert TestClient(c.app).get('/clinical/chart-assignments').status_code == 401
    with Session(engine) as db:
        now = utcnow()
        db.add(PatientORM(patient_id='other-fixture', demographics_json={'full_name': 'Δείγμα'}, created_at=now, updated_at=now))
        db.commit()
    initial = c.get(WORK).json()
    legacy = dict(version=initial['version'], request_id=str(uuid4()), kind='task', text='Επικοινωνία', waiting='Γραμματεία')
    saved = c.post(WORK, json=legacy).json()
    task = saved['assignments'][0]
    assert task['id'] == legacy['request_id'] and task['task_category'] is None and task['task_priority'] is None
    assert c.post(WORK, json=legacy).status_code == 200
    first = dict(version=saved['version'], request_id=str(uuid4()), kind='task_update', source=task['id'],
                 task_category='appointment', task_priority='high', instructions='Πρωινή επικοινωνία')
    updated = c.post(WORK, json=first).json()
    second = dict(version=updated['version'], request_id=str(uuid4()), kind='task_update', source=task['id'], instructions='')
    revised = c.post(WORK, json=second).json()
    current = revised['assignments'][0]
    assert (current['task_category'], current['task_priority'], current['instructions']) == ('appointment', 'high', '')
    projection = c.get('/clinical/chart-assignments').json()
    assert projection['source'] == 'chart_assignments'
    assert [(x['patient_id'], x['id'], x['status']) for x in projection['items']] == [(PID, task['id'], 'open')]
    assert next(t for t in c.get('/clinical/patients-v2').json() if t['id'] == PID)['tasks'][0]['task_priority'] == 'high'
    foreign = c.get('/clinical/patient/other-fixture/workspace').json()
    attack = dict(second, request_id=str(uuid4()), version=foreign['version'])
    assert c.post('/clinical/patient/other-fixture/workspace', json=attack).status_code == 409
    assert c.post('/clinical/patient/other-fixture/workspace', json=first).status_code == 409
    assert c.post(WORK, json=dict(second, request_id=str(uuid4()), version=saved['version'])).status_code == 409
    done = dict(version=revised['version'], request_id=str(uuid4()), kind='done', source=task['id'])
    completed = c.post(WORK, json=done).json()
    assert completed['assignments'][0]['status'] == 'done'
    assert c.post(WORK, json=first).status_code == 200  # replay remains valid after completion
    assert c.post(WORK, json=dict(second, request_id=str(uuid4()), version=completed['version'])).status_code == 409
    assert c.post(WORK, json=dict(first, instructions='different')).status_code == 409
    assert c.get('/clinical/chart-assignments').json()['items'][0]['status'] == 'done'


SIGNED = ["Πότε εμφανίζεται δυσκολία στα σκαλιά;", "Πώς επηρεάζεται η βάδιση;"]
NEW = [HEIDI_QUESTION, "Τι άλλαξε στην ανάβαση σκάλας;", "Υπάρχει διαφορά στην κάθοδο;"]


def saved_visit(c, provider):
    hint = json.loads(provider["advisory"])["contextual_clinical_considerations"][-1]
    def supply(questions):
        provider["advisory"] = json.dumps({"contextual_clinical_considerations":
                                            [dict(hint, text=q) for q in questions]})
    supply(SIGNED)
    context = ctx(c, PID)
    draft = c.post("/clinical/visit-capture/extract", json={"context_id":context,
        "encounter_date":"2026-10-18","source_kind":"heidi","text":HEIDI_TEXT}).json()["candidate"]
    assert [x["text"] for x in draft["next_visit_focus"]] == SIGNED
    c.post("/clinical/visit-capture/save", json={"context_id":context,"candidate":draft}).raise_for_status()
    supply(NEW)


def test_chart_review(clinical, heidi_provider, monkeypatch):
    c, _ = clinical
    saved_visit(c, heidi_provider)
    base = c.get(WORK).json()
    path = ROOT + "/visit/" + base["visit"]
    token = c.get(path + "/edit").json()["expected_token"]
    intent = dict(request_id=str(uuid4()), revision=base["revision"], version=base["version"])
    url = path + "/review"
    def run(**changes):
        return c.post(url, json=dict(expected_token=token, chart={**intent, **changes}))
    assert TestClient(c.app).post(url, json=dict(expected_token=token, chart=intent)).status_code == 401
    assert run(suggestions=[]).status_code == 422
    assert run(revision=intent["revision"]+1).status_code == 409
    assert c.post(WORK, json=dict(**intent, kind="ai_review", text="fake")).status_code == 422
    assert len(c.post(url, json=dict(expected_token=token)).json()["suggestions"]) == 3
    assert c.get(WORK).json() == base
    first = run()
    assert first.status_code == 200 and first.json()["added"] == 3
    now = login(c.app).get(WORK).json()
    assert now == first.json()["workspace"]
    batch, = now["entries"]
    assert [x["text"] for x in batch["suggestions"]] == NEW
    assert all(x["source_anchors"] and x["source_excerpts"] and x["rationale"] for x in batch["suggestions"])
    count = len(heidi_provider["calls"])
    assert run().json() == first.json()
    assert run(version=now["version"]).status_code == 409
    assert run(request_id=str(uuid4())).status_code == 409
    assert len(heidi_provider["calls"]) == count
    def fresh():
        return run(request_id=str(uuid4()), version=now["version"])
    assert fresh().json()["added"] == 0
    heidi_provider["advisory"] = '{"contextual_clinical_considerations":[]}'
    assert fresh().json()["added"] == 0
    heidi_provider["advisory"] = "invalid"
    assert fresh().json()["added"] == 0
    assert c.get(WORK).json() == now

    import clinical_capture_cp1 as capture
    original = capture._visit_focus_from_facts
    async def concurrent(*args):
        c.post(WORK, json=dict(request_id=str(uuid4()), version=now["version"], visit=now["visit"],
                               revision=now["revision"], kind="review", text="test")).raise_for_status()
        return await original(*args)
    monkeypatch.setattr(capture, "_visit_focus_from_facts", concurrent)
    assert fresh().status_code == 409
    assert [e["kind"] for e in c.get(WORK).json()["entries"]] == ["ai_review", "review"]
    edit = c.get(path+"/edit").json()
    c.post(path+"/amend", json=dict(context_id=ctx(c, PID), expected_token=token, request_id=str(uuid4()),
           candidate=edit["candidate"], pending_bindings=edit["pending_bindings"])).raise_for_status()
    amended = c.get(WORK).json()
    assert amended["revision"] > now["revision"]
    assert run().status_code == 409
    assert all(e["revision"] != amended["revision"] for e in amended["entries"])


def test_chart_waits_for_deferred_workspace_module(clinical, heidi_provider):
    """An early chart response must not select the legacy UI on reload."""
    import threading
    import time
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    from playwright.sync_api import sync_playwright, expect

    c, _ = clinical
    saved_visit(c, heidi_provider)
    chart = c.get(ROOT + '/chart').json()
    workspace = c.get(ROOT + '/workspace').json()
    chart_sent, module_sent = threading.Event(), threading.Event()
    arrived_early = []

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(Path(__file__).parent), **kwargs)

        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/static/cockpit/patients-v2.js':
                # The module response is held until the chart has arrived.
                if not chart_sent.wait(5):
                    raise AssertionError('Chart request did not reach the server')
                time.sleep(0.5)
                module_sent.set()
                return super().do_GET()
            if path.startswith('/clinical/'):
                if path == ROOT + '/chart':
                    arrived_early.append(not module_sent.is_set())
                    data = chart
                elif path == ROOT + '/workspace':
                    data = workspace
                else:
                    data = dict(authenticated=True, staff_role='clinician', applications=[],
                                cases=[], items=[], appointments=[], total=0, upcoming=[])
                payload = json.dumps(data).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                if path == ROOT + '/chart':
                    chart_sent.set()
                return
            return super().do_GET()

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which('google-chrome') or shutil.which('chromium'))
            try:
                page = browser.new_page()
                page.goto(f'http://127.0.0.1:{server.server_port}/static/cockpit/?chart={PID}')
                expect(page.locator('.pv-ready')).to_have_count(1)
                expect(page.locator('.pv-stop')).to_have_count(1)
                assert arrived_early == [True]
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_patient_flow(clinical, heidi_provider, tmp_path):
    from playwright.sync_api import sync_playwright, expect
    c,engine=clinical
    saved_visit(c, heidi_provider)
    before=c.get(ROOT+"/chart").json()
    errors=[]
    lost_response=[]
    pending_completion=[]
    def route(r):
        req=r.request
        url=urlsplit(req.url)
        assert url.netloc=="patients.test"
        path=url.path
        if path.startswith("/static/"):
            f=Path(path[1:])
            return r.fulfill(path=f/"index.html" if path.endswith("/") else f)
        if path.startswith((ROOT+"/","/clinical/patients-v2","/clinical/chart-assignments")):
            res=c.request(req.method,path+"?"+url.query,content=req.post_data_buffer,headers={"Content-Type":"application/json"})
            if res.status_code!=200:errors.append((path,res.status_code))
            if path.endswith("/workspace") and req.method=="POST" and req.post_data_json["kind"]=="done":
                pending_completion.append((r,res))
                return
            if path.endswith("/review") and lost_response:
                lost_response.pop()
                return r.abort()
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
        expect(p.locator(".cx-single .pv-stop")).to_have_count(1)
        expect(p.get_by_role("button", name="Παλαιότερη επίσκεψη")).to_have_count(0)
        for width in (1440, 634):
            p.set_viewport_size({"width":width,"height":810})
            screen(f"single-{width}")
        p.set_viewport_size({"width":1440,"height":960})
        click("Εκκρεμότητες")
        click("Κλήση για ραντεβού")
        expect(p.locator('dialog.pv [name="waiting"]')).to_have_value("Γραμματεία")
        p.locator('dialog.pv textarea[name="text"]').fill("Δοκιμή επανάκλησης")
        p.locator('dialog.pv [name="task_category"]').select_option('appointment')
        p.locator('dialog.pv [name="task_priority"]').select_option('high')
        p.locator('dialog.pv [name="instructions"]').fill('Επικοινωνία το πρωί')
        p.locator("dialog.pv .pv-primary").click()
        expect(p.locator(".pv-line").filter(has_text="Δοκιμή επανάκλησης")).to_contain_text("Γραμματεία")
        p.goto("https://patients.test/static/cockpit/?view=day")
        expect(p.locator('.cd-attention')).to_contain_text('Δοκιμή επανάκλησης')
        expect(p.locator('.cd-attention')).to_contain_text('Επικοινωνία το πρωί')
        p.goto("https://patients.test/static/cockpit/?view=obligations")
        expect(p.locator('.wl-head')).to_contain_text('Δοκιμή επανάκλησης')
        p.locator('.wl-head').filter(has_text='Δοκιμή επανάκλησης').click()
        assignment_row = p.locator('.doctor-obligation-row').filter(has_text='Δοκιμή επανάκλησης')
        expect(assignment_row).to_contain_text('Προτεραιότητα · Αυξημένη')
        expect(assignment_row).to_contain_text('Επικοινωνία το πρωί')
        assignment_row.click()
        selected = p.locator('.pv-assignment-selected')
        expect(selected).to_contain_text('Δοκιμή επανάκλησης')
        selected.get_by_text('Στοιχεία ανάθεσης').click()
        p.locator('dialog.pv [name="task_priority"]').select_option('normal')
        p.locator('dialog.pv [name="instructions"]').fill('Μετά τις δέκα')
        p.locator('dialog.pv .pv-primary').click()
        expect(p.locator('.pv-assignment-selected')).to_contain_text('Μετά τις δέκα')
        p.goto("https://patients.test/static/cockpit/?view=secretary")
        p.get_by_role("button", name="Προς γραμματεία · 1").click()
        expect(p.locator(".desk-handoff")).to_contain_text("Δοκιμή επανάκλησης")
        expect(p.locator(".desk-handoff")).to_contain_text("Προτεραιότητα · Κανονική")
        expect(p.locator(".desk-handoff")).to_contain_text("Μετά τις δέκα")
        p.locator(".desk-handoff button").click()
        p.locator(".pv-line").filter(has_text="Δοκιμή επανάκλησης").get_by_text("Ολοκλήρωση").click()
        search=p.locator('#ceGlobalNav button[aria-label="Αναζήτηση"]')
        chart_url=p.url
        search.click()
        assert p.url==chart_url and pending_completion
        expect(p.locator(".pv-ready")).to_be_visible()
        held,receipt=pending_completion.pop()
        held.fulfill(status=receipt.status_code,json=receipt.json())
        expect(p.locator(".pv-line").filter(has_text="Δοκιμή επανάκλησης").get_by_text("Ολοκλήρωση")).to_have_count(0)
        expect(p.locator(".pv-status")).to_contain_text("Αποθηκεύτηκε")
        search.click()
        p.wait_for_url("https://patients.test/static/cockpit/?view=patients")
        expect(p.locator(".pv-name")).to_have_count(1)
        p.goto("https://patients.test/static/cockpit/?view=secretary")
        expect(p.locator("#doctorAttentionList")).to_contain_text("Καμία εργασία σε αυτή την επιλογή")
        p.locator('.ss-side').get_by_role('button',name='Ολοκληρωμένες φακέλου',exact=True).click()
        expect(p.locator('.desk-handoff')).to_contain_text('Δοκιμή επανάκλησης')
        expect(p.locator('.desk-handoff')).to_contain_text('Ολοκληρωμένη')
        expect(p.locator('.desk-handoff')).to_contain_text('Μετά τις δέκα')
        p.goto("https://patients.test/static/cockpit/?view=obligations")
        p.locator('[data-bucket="done"]').click()
        expect(p.locator('.wl-head')).to_contain_text('Δοκιμή επανάκλησης')
        p.goto("https://patients.test/static/cockpit/?view=patients")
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
        click("Επισκόπηση")
        expect(p.locator(".pv-stop")).to_have_count(1)
        click("Επόμενη επίσκεψη")
        p.locator(".pv-new").click()
        p.locator("#doctorPopoverContent").get_by_text("Νέος ασθενής",exact=True).click()
        p.locator("dialog[open]").get_by_role("button",name="Κλείσιμο",exact=True).click()
        items=p.locator(".pv-question")
        counts=p.locator(".pv-counts")
        expect(items).to_have_count(2)
        click("Έλεγχος επίσκεψης με AI")
        expect(counts).to_contain_text("Προς κρίση 5")
        expect(items).to_have_count(5)
        screen("review")
        lost_response.append(True)
        click("Έλεγχος επίσκεψης με AI")
        expect(p.locator(".pv-status")).to_contain_text("δεν επιβεβαιώθηκε")
        expect(items).to_have_count(0)
        click("Ανανέωση φακέλου")
        expect(items).to_have_count(5)
        p.reload()
        expect(p.locator(".pv-planning .pv-question")).to_have_count(5)
        for q in SIGNED+NEW:
            expect(items.filter(has_text=q)).to_have_count(1)
        screen("overview")
        click("Έλεγχος επίσκεψης με AI")
        expect(p.locator(".pv-status")).to_contain_text("Δεν προέκυψαν")
        expect(items).to_have_count(5)
        question=items.filter(has_text=HEIDI_QUESTION)
        question.get_by_text("Επεξεργασία και επιλογή").click()
        p.fill("dialog.pv textarea", SIGNED[1])
        p.locator("dialog.pv .pv-primary").click()
        expect(counts).to_contain_text("Προς κρίση 3 · Επιλεγμένα 1")
        question.get_by_text("Επεξεργασία", exact=True).click()
        edited="Νέα διατύπωση για έλεγχο;"
        p.fill("dialog.pv textarea", edited)
        p.locator("dialog.pv .pv-primary").click()
        expect(counts).to_contain_text("Προς κρίση 4 · Επιλεγμένα 1")
        click("Επόμενη επίσκεψη")
        expect(question).to_contain_text(edited)
        expect(items.filter(has_text=SIGNED[1])).to_be_visible()
        click("＋ Δικό μου σημείο")
        p.fill("dialog.pv textarea", edited.upper().replace(";", "?"))
        p.locator("dialog.pv .pv-primary").click()
        expect(p.locator(".pv-status")).to_contain_text("ήδη επιλεγμένο")
        question.get_by_text("Αφαίρεση").click()
        expect(counts).to_contain_text("Προς κρίση 4 · Επιλεγμένα 0 · Αφαιρεμένα 1")
        p.reload()
        expect(p.locator(".pv-question:visible")).to_have_count(4, timeout=10000)
        click("Έλεγχος επίσκεψης με AI")
        expect(p.locator(".pv-status")).to_contain_text("Δεν προέκυψαν")
        p.locator(".pv-removed>summary").click()
        click("Επαναφορά")
        expect(counts).to_contain_text("Προς κρίση 5")
        question.locator("summary").click()
        expect(question.locator("blockquote")).to_be_visible()
        expect(question).to_contain_text(HEIDI_QUESTION)
        question.get_by_text("Κράτησέ το").click()
        expect(counts).to_contain_text("Προς κρίση 4 · Επιλεγμένα 1")
        p.reload()
        focus = p.locator(".pv-card").filter(has=p.get_by_role("heading", name="Να προσέξω στην επόμενη επίσκεψη"))
        expect(focus).to_contain_text(edited)
        click("Επόμενη επίσκεψη")
        expect(question).to_contain_text(edited)
        expect(question.locator("blockquote")).to_have_count(1)
        p.set_viewport_size({"width":390,"height":844})
        screen("mobile")
        p.locator("#captureOpen").click()
        expect(p.locator("#pvReminders")).to_contain_text(edited)
        expect(p.locator("#pvReminders>div")).to_have_count(1)
        for q in SIGNED+NEW:
            expect(p.locator("#pvReminders")).not_to_contain_text(q)
        p.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
        assert HEIDI_QUESTION not in p.locator("body").text_content()
        assert c.get(ROOT+"/chart").json()==before
        assert not errors,errors
        browser.close()


@pytest.mark.parametrize("visit_count", [4, 1])
def test_linear_chart(clinical, tmp_path, visit_count):
    """Use saved visits through the ordinary non-demo chart and workspace."""
    from playwright.sync_api import sync_playwright, expect
    from test_cockpit_cp1 import draft
    c, _ = clinical
    for i in range(1, visit_count + 1):
        row = draft().model_dump(mode="json")
        row["encounter_date"] = f"2026-10-0{i}"
        row["reason_for_visit"]["text"] = f"Επανέλεγχος {i}" + (" · Δεξί γόνατο" if i%2==0 else " · Ώμος")
        row["findings"][0]["text"] = f"Εύρημα {i}" + (" Δοκιμή εκτενούς καταγραφής."*10 if i==4 else "")
        row["pending"] = row["pending"][:1]
        if visit_count == 1:
            row["reason_for_visit"]["text"] = "Επανέλεγχος μετά από θεραπεία · Δεξί γόνατο"
            row["pending"] = [dict(row["pending"][0], description=task, source_excerpt=task)
                              for task in ["Προσκόμιση απεικονιστικού ελέγχου", "Αποτελέσματα εξετάσεων",
                                           "Επανεκτίμηση", "Ημερολόγιο ασκήσεων", "Ενημέρωση για την πορεία"]]
        item = row["pending"][0]
        if visit_count > 1:
            item["description"] = item["source_excerpt"] = f"Απεικόνιση {i}"
        c.post("/clinical/visit-capture/save", json={"context_id":ctx(c, PID), "candidate":row}).raise_for_status()
    before = c.get(ROOT+"/chart").json()
    errors = []

    def serve(r):
        req = r.request
        url = urlsplit(req.url)
        path = url.path
        if url.netloc != "patients.test":
            return r.abort()
        if path.startswith("/static/"):
            f = Path(path[1:])
            return r.fulfill(path=f/"index.html" if path.endswith("/") else f)
        if path.endswith(("/daily-chart","/daily-read")):
            post=req.post_data_json
            day=post["target_date"]
            row=dict(context=day.replace("-","").ljust(64,"b"), booking=dict(booking_uid="cal.com:test", start_at=day+"T10:00:00+02:00", reason="Επανέλεγχος"), state="ready")
            if path.endswith("/daily-chart"):
                assert post["patient_id"] == PID
                return r.fulfill(json=dict(day=day, rows=[row]))
            assert post["context"] == row["context"]
            return r.fulfill(json=dict(**row,patient_id=PID,review=dict(focus="Βάδιση",material="Ημερολόγιο",ask="Πώς πηγαίνουν οι ασκήσεις;",plan="Επανεκτίμηση")))
        if path==WORK and req.method=="POST":
            result=c.post(path,json=req.post_data_json)
            return r.fulfill(json=result.json(),status=result.status_code)
        if path.startswith(ROOT+"/"):
            assert req.method == "GET"
            return r.fulfill(json=c.get(path).json())
        return r.fulfill(json=dict(authenticated=True, staff_role="clinician", applications=[],
                                   cases=[], has_more=False, items=[], appointments=[], total=0, upcoming=[]))

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        for width in [1586,1268,634,390]:
            page = browser.new_page(viewport={"width":width,"height":800})
            page.set_default_timeout(3700)
            page.route("**/*", serve)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto("https://patients.test/static/cockpit/?chart="+PID)
            rail = page.locator(".pv-rail")
            expect(rail.locator(".pv-stop")).to_have_count(visit_count, timeout=10000)
            expect(page.locator(".pv-tabs")).not_to_contain_text("Κλινική πορεία")
            if visit_count==1:
                expect(page.locator(".cx-single .pv-route")).to_have_text("5 εκκρεμότητες")
                expect(page.locator(".pv-step:visible")).to_have_count(2)
                expect(page.locator(".cx-brief").first).to_contain_text("Βάδιση")
                expect(page.locator(".cx-brief").first).not_to_contain_text("null")
                page.screenshot(path=tmp_path/f"single-{width}.png",full_page=True)
                page.locator(".cx-more-steps summary").click()
                expect(page.locator(".pv-step:visible")).to_have_count(5)
                page.locator(".pv-step button").last.click()
                expect(page.locator(".patient-pending-dialog")).to_contain_text("Ενημέρωση για την πορεία")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
                page.close()
                continue
            expect(page.locator(".patient-timeline")).to_have_count(0)
            expect(rail.locator(".pv-route").first).to_have_text("Από ασθενή")
            page.locator(".cx-obligations > summary").click()
            other = page.locator(".patient-chart-obligations > .patient-obligation-link:visible")
            expect(other).to_have_count(3)
            expect(other.filter(has_text="Απεικόνιση 4")).to_have_count(0)
            more = page.locator(".cx-summary").get_by_role("button", name="Περισσότερα").first
            more.click()
            page.locator(".cx-summary").get_by_role("button", name="Λιγότερα").first.click()
            expect(rail.locator('[aria-pressed=true]')).to_contain_text("Επανέλεγχος 4")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if width >= 634:
                assert rail.evaluate("n=>n.scrollWidth<=n.clientWidth")
            expect(page.locator(".cx-brief").first).to_contain_text("Βάδιση")
            expect(page.locator(".cx-brief").first).not_to_contain_text("null")
            page.locator(".cx-prep-shortcut").first.click()
            expect(page.locator(".cx-brief .pv-link").first).to_be_focused()
            page.locator(".pv-course").scroll_into_view_if_needed()
            page.locator(".cx-filters").get_by_text("Δεξί γόνατο 2").click()
            expect(rail.locator(".pv-stop")).to_have_count(2)
            page.get_by_role("button", name="Παλαιότερη επίσκεψη").click()
            expect(page.locator(".pv-step")).to_contain_text("Απεικόνιση 2")
            expect(other.filter(has_text="Απεικόνιση 2")).to_have_count(0)
            expect(other.filter(has_text="Απεικόνιση 4")).to_have_count(1)
            page.locator(".cx-filters").get_by_text("Όλα 4").click()
            rail.locator(".pv-stop").last.click()
            page.screenshot(path=tmp_path/f"journey-{width}.png")
            page.locator(".cx-brief").first.scroll_into_view_if_needed()
            page.screenshot(path=tmp_path/f"prep-{width}.png")
            page.locator(".pv-course").scroll_into_view_if_needed()
            page.get_by_role("button", name="Παλαιότερη επίσκεψη").click()
            expect(page.locator(".pv-step")).to_contain_text("Απεικόνιση 3")
            rail.locator(".pv-stop").first.click()
            detail = page.locator(".pv-detail")
            expect(detail).to_contain_text("Εύρημα 1")
            expect(detail).to_contain_text("Απεικόνιση 1")
            expect(detail).not_to_contain_text("Απεικόνιση 4")
            expect(page.locator(".pv-note").first).to_contain_text("4 Οκτ")
            detail.get_by_text("Πλήρης καταγραφή →").click()
            expect(page.locator(".patient-visit:visible")).to_contain_text("Εύρημα 1")
            page.locator("#patientVisitBack").click()
            expect(rail.locator('[aria-pressed=true]')).to_contain_text("Επανέλεγχος 1")
            if width==390:
                for stop in (rail.locator(".pv-stop").last,rail.locator(".pv-stop").first):
                    stop.click()
                    page.get_by_role("button",name="Σύνδεση με πρόβλημα").click()
                    page.get_by_label("Πρόβλημα",exact=True).fill("Καταγεγραμμένο θέμα")
                    page.get_by_role("button",name="Αποθήκευση",exact=True).click()
                    expect(page.get_by_text("Αποσύνδεση · Καταγεγραμμένο θέμα")).to_be_visible()
                page.reload()
                page.get_by_role("button",name="Καταγεγραμμένο θέμα 2",exact=True).click()
                expect(rail.locator(".pv-stop")).to_have_count(2)
                section=page.locator(".cx-brief").first
                selector=section.get_by_label("Πρόβλημα ραντεβού")
                selector.select_option(label="Καταγεγραμμένο θέμα")
                section.get_by_role("button",name="Σύνδεση με ραντεβού").click()
                expect(section).to_contain_text("Τελευταία σχετική επίσκεψη · 4 Οκτ")
                rail.locator(".pv-stop").first.click()
                expect(section).to_contain_text("Τελευταία σχετική επίσκεψη · 4 Οκτ")
            page.locator(".pv-step button").click()
            expect(page.locator(".patient-pending-dialog")).to_contain_text("Απεικόνιση 1")
            page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
            expect(rail).to_have_count(0)
            assert "Απεικόνιση 1" not in page.locator("body").text_content()
            page.close()
        browser.close()
    assert not errors, errors
    assert c.get(ROOT+"/chart").json() == before


def test_confirmed_problem_links(clinical, heidi_provider):
    c, _ = clinical
    saved_visit(c, heidi_provider)
    original=c.get(ROOT+"/chart").json()
    def change(kind, text, source):
        now=c.get(WORK).json()
        return dict(version=now["version"], visit=now["visit"], revision=now["revision"],
                    request_id=str(uuid4()), kind=kind, source=source, text=text)
    encounter=original["visits"][0]["encounter_id"]
    assert c.post(WORK,json=change("problem_link","Ώμος","foreign")).status_code==409
    create=change("problem_link","Δεξιός ώμος",encounter)
    first=c.post(WORK,json=create)
    first.raise_for_status()
    assert c.post(WORK,json=create).json()==first.json()
    assert c.post(WORK,json=change("problem_link","ΔΕΞΙΌΣ   ΏΜΟΣ",encounter)).status_code==409
    problem_id=first.json()["problems"][0]["id"]
    other=change("problem_link","Οστεοπόρωση",encounter)
    c.post(WORK,json={**other,"module_id":"osteoporosis"}).raise_for_status()
    rename=change("problem_rename","Δεξιός ώμος · πορεία","")
    response=c.post(WORK,json={**rename,"problem_id":problem_id})
    response.raise_for_status()
    assert response.json()["problems"][0]["visits"]==[encounter]
    assert response.json()["problems"][1]["module_id"]=="osteoporosis"
    assert c.post(WORK,json=create).status_code==200
    clear=change("problem_unlink","Δεξιός ώμος · πορεία",encounter)
    clear["problem_id"]=problem_id
    c.post(WORK,json=clear).raise_for_status()
    assert c.post(WORK,json=change("problem_unlink","Δεξιός ώμος",encounter)).status_code==409
    assert c.get(WORK).json()["problems"][1]["visits"]==[encounter]
    assert c.get(ROOT+"/chart").json()==original


def test_examination_stages(clinical):
    from playwright.sync_api import sync_playwright, expect
    from urllib.parse import urlsplit
    from pathlib import Path
    from test_cockpit_cp1 import draft
    client, _ = clinical
    candidate = draft().model_dump(mode="json")
    candidate["pending"] = candidate["pending"][:1]
    client.post("/clinical/visit-capture/save", json={"context_id":ctx(client, PID), "candidate":candidate}).raise_for_status()
    chart = client.get(ROOT+"/chart").json()
    task = chart["pending"][0]
    path = ROOT+"/pending/"+task["pending_id"]
    plan = client.post(path+"/checkpoint-plan", json={"template":"examination", "idempotency_key":uuid4().hex})
    plan.raise_for_status()
    current = plan.json()["current"]
    assert [s["key"] for s in current["steps"]] == ["ordered", "performed", "received", "reviewed"]
    later = draft().model_dump(mode="json")
    later["encounter_date"] = "2026-10-19"
    later["pending"] = []
    client.post("/clinical/visit-capture/save", json={"context_id":ctx(client, PID), "candidate":later}).raise_for_status()
    chart = client.get(ROOT+"/chart").json()
    visit_id = chart["visits"][0]["encounter_id"]
    def check_preparation(status):
        def serve(route):
            req = route.request
            url = urlsplit(req.url)
            if url.netloc != "patients.test":
                return route.abort()
            if url.path.startswith("/static/"):
                file = Path(url.path[1:])
                return route.fulfill(path=file/"index.html" if file.is_dir() else file)
            if url.path.endswith(("/daily-chart","/daily-read")):
                day=req.post_data_json["target_date"]
                booking=dict(booking_uid="cal.com:test", start_at=day+"T10:00:00+02:00", reason="Κλινική επίσκεψη")
                row=dict(context="b"*64, booking=booking, state="ready")
                if url.path.endswith("/daily-chart"):
                    return route.fulfill(json=dict(day=day, rows=[row]))
                return route.fulfill(json=dict(**row,patient_id=PID,previous=dict(source_encounter_id=visit_id)))
            if url.path.startswith(ROOT+"/"):
                return route.fulfill(json=client.get(url.path).json())
            return route.fulfill(json=dict(authenticated=True,staff_role="clinician",applications=[],
                                       cases=[],has_more=False,items=[],appointments=[],total=0,upcoming=[]))
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
            page=browser.new_page(viewport={"width":1268,"height":920})
            page.route("**/*",serve)
            page.goto("https://patients.test/static/cockpit/?chart="+PID)
            section=page.locator(".cx-brief").first
            expect(section.locator(".cx-arrival")).to_contain_text(status)
            expect(section.get_by_role("button",name=task["description"],exact=True)).to_have_count(1)
            browser.close()
    for key in ("ordered","received","performed","reviewed"):
        payload = {"checkpoint_key":key,"expected_revision":current["revision"],
                   "observation":"yes_confirmed","idempotency_key":uuid4().hex}
        if key=="reviewed":
            assert client.post(path+"/checkpoint",json={**payload,"encounter_id":"foreign"}).status_code==409
            payload["encounter_id"]=visit_id
        result = client.post(path+"/checkpoint", json=payload)
        result.raise_for_status()
        current = result.json()["current"]
        assert current["completed"] == (key=="reviewed")
        if key=="received":
            assert current["confirmed_keys"] == ["ordered","received"]
            check_preparation("Προς αξιολόγηση")
    check_preparation("Αξιολογήθηκε")
    after = client.get(ROOT+"/chart").json()
    assert after["visits"] == chart["visits"]
    assert after["pending"][0]["checkpoints"] == current
    assert current["steps"][-1]["encounter_id"]==visit_id
    assert client.post(path+"/checkpoint",json=payload).json()["replayed"]
    assert client.post(path+"/checkpoint",json={**payload,"encounter_id":None}).status_code==409
    undo = client.post(path+"/checkpoint",json={"checkpoint_key":"reviewed","observation":"retracted",
                       "expected_revision":current["revision"],"idempotency_key":uuid4().hex,
                       "retracts_event_id":current["steps"][-1]["event_id"]})
    undo.raise_for_status()
    assert undo.json()["current"]["steps"][-1]["encounter_id"] is None
