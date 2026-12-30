"""Production entry, synthetic API boundaries, no patient or telephony traffic."""
from datetime import datetime, timezone
from pathlib import Path
import shutil
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

BASE = "https://desk.test"
DAY = "2026-12-11"


def test_clinic_desk(tmp_path):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            for width in (1440, 634, 390):
                exercise(browser, width, tmp_path)
        finally:
            browser.close()


def exercise(browser, width, tmp_path):
    page = browser.new_page(viewport={"width": width, "height": 960}, timezone_id="Asia/Nicosia")
    page.set_default_timeout(3700)
    page.clock.install(time=datetime(2026, 12, 11, 8, 15, tzinfo=timezone.utc))
    errors, writes, reads = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    triage = dict(available=True, mailbox_key="a"*64, revision=1, uidvalidity="42")
    emails = [{"id": f"42-{i}", "subject": subject, "category": "clinical",
               "from": "Δείγμα", "date": DAY, "category_origin": "suggestion"}
              for i, subject in enumerate(["ΓεΣΥ · Ανάρτηση αποτελέσματος", "Πόρισμα MRI", "Τιμολόγιο"], 1)]
    pending = [dict(pending_id=str(i), patient_name="Συνθετικό δείγμα", patient_id="sample",
                    item_type="test", status="awaiting_result", source_date=DAY, description=s,
                    review_date="2026-12-12", checkpoints={"next_checkpoint": {"question": "Παραλήφθηκε το έγγραφο;"}})
               for i, s in enumerate(["Μαγνητική γόνατος", "Μέτρηση DXA", "Αναλύσεις αίματος"])]
    pending[0].update(lifecycle={"revision":0},checkpoint_write_allowed=True,source_encounter_id="visit",responsible_role="secretary")
    appointments_available = False
    decisions=[]
    more=[dict(pending[1], patient_id=f"example{i}",patient_name=f"Δείγμα {i}",
               source_date=f"2026-10-{i+1:02d}", pending_id=f"other{i}", status="open",
               description="Αξιολόγηση μέτρησης", review_date="2026-11-20" if not i else None)
          for i in range(6)]
    request = dict(todo_id="req-1", name="Δείγμα κλήσης", summary="Νέο ραντεβού", types=["appointment", "results"],
                   logged_at=DAY+"T08:00:00Z", phone="+357 00 000000", handled=False, urgent=False, repeat=0)
    extra_requests = []
    assigned = [dict(personal=True, owner="Γραμματεία", text="Ζητήθηκε επανεξέταση"),
                dict(personal=False, id="0", responsible_role="secretary", owner="Κέντρο", text="Εργασία γραμματείας"),
                dict(personal=False, owner="Γραμματεία", responsible_role="clinician", text="Άλλη υποχρέωση")]
    chart_task = dict(id="task-a",patient_id="sample",patient_name="Συνθετικό",source="chart",status="open",
        text="Ζητήθηκε επανεξέταση",day=None,task_category="appointment",task_priority="high",instructions="Πρωί",
        created_at=DAY+"T08:00:00Z",completed_at=None)
    chart_assignments = []
    assignment_source = {"available": True}
    review_source = {"source":"call_summary_review","coverage":"available","items":[]}
    review_hold = {"enabled":False,"routes":[]}
    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(BASE+"/"):
            errors.append("unexpected external traffic")
            return route.abort()
        if path.startswith("/static/"):
            file = Path(path[1:])
            return route.fulfill(path=file/"index.html" if path.endswith("/") else file)
        if path.endswith("/calendar/visit-brief/daily"):
            return route.fulfill(json=dict(day=req.post_data_json["target_date"],rows=[]))
        if req.method=="POST" and path=="/clinical/patient/sample/pending/0/worklist":
            data=req.post_data_json
            assert data["expected_revision"]==len(decisions)
            assert set(data)<={"mode","expected_revision","reminder","idempotency_key"}
            decisions.append(data["mode"])
            life={"revision":len(decisions)}
            if data["mode"]=="undo":
                life["worklist"]={"mode":decisions[-3],"reminder":None}
            elif data["mode"]!="default":
                life["worklist"]={"mode":data["mode"],"reminder":data.get("reminder")}
            pending[0]["lifecycle"]=life
            return route.fulfill(json={"lifecycle":life})
        if req.method=="POST" and path=="/clinical/patient/sample/pending/0/assignment-metadata":
            data=req.post_data_json
            assert data["expected_revision"]==pending[0]["lifecycle"]["revision"]
            assignment={k:data[k] for k in ("task_category","task_priority","instructions")}
            pending[0]["lifecycle"]={**pending[0]["lifecycle"],"revision":data["expected_revision"]+1,"assignment":assignment}
            assigned[1]["assignment"]=assignment
            writes.append("assignment-metadata")
            return route.fulfill(json={"lifecycle":pending[0]["lifecycle"]})
        if req.method == "POST" and path == "/clinical/reception-calls/requests/handled":
            data = req.post_data_json
            assert data["todo_id"] == request["todo_id"] and isinstance(data["handled"], bool)
            writes.append(data["handled"])
            request["handled"] = data["handled"]
            return route.fulfill(json=data)
        if req.method != "GET" and not path.endswith("/outcomes/search"):
            writes.append(path)
            return route.abort()
        reads.append(req.url)
        def reply(data):
            return route.fulfill(json=data)
        if path.endswith("/icloud-mail/preferences"):
            return reply(dict(triage=triage, rules=[]))
        if path.endswith(("/icloud-mail", "/icloud-mail/peek")):
            peek = path.endswith("/peek")
            return reply(dict(source="icloud_mail", scope="recipient_alias_inbox_only", filter="unseen" if peek else "all",
                              items=emails[:1] if peek else emails, coverage_complete=True, skipped_count=0,
                              next_cursor=None, triage=triage))
        if path.endswith("/items/42-1"):
            return reply(dict(source="icloud_mail", triage=triage, item=dict(emails[0], body="ΓεΣΥ", attachments=[], attachments_unavailable=0)))
        if path.endswith("/surgeries"):
            return reply([dict(surgery_id=f"case-{i}", full_name=f"Δείγμα {i}",
                procedure_type="Συνθετική επέμβαση", queue_position=i+1,
                surgery_date=None if i<3 else "2026-12-15") for i in range(4)])
        if path.endswith("/patients"):
            return reply([dict(patient_id="sample", demographics=dict(full_name="Συνθετικό δείγμα"))])
        if path.endswith("/sample/chart"):
            return reply(dict(patient_id="sample",pending=pending))
        if path.endswith("/sample/pending"):
            return reply(pending)
        if path.endswith("/patients-v2"):
            return reply([dict(id="sample", name="Συνθετικό", tasks=assigned)])
        if path.endswith("/reception-calls/summary-review"):
            if review_hold["enabled"]:
                review_hold["routes"].append(route)
                return
            return reply(review_source)
        if path.endswith("/chart-assignments"):
            if not assignment_source["available"]:
                return route.fulfill(status=503)
            return reply(dict(source="chart_assignments",items=chart_assignments))
        if path.endswith("/clinical-updates"):
            return reply(dict(items=pending+(more if decisions else []),next_after=None))
        if path.endswith("/reception-calls/requests"):
            return reply(dict(source="reception_requests", requests=[request, *extra_requests, dict(request, name="Ασαφής", handled=None, todo_id=None, types=["callback"])]))
        if path.endswith("/requests/context"):
            return reply(dict(coverage_start=DAY, coverage_end="2027-01-01", fetched_at=DAY+"T08:15:00Z",
                              checks=[], matches={}, possible_groups=[]))
        if path.endswith("/agenda"):
            day="2026-12-12" if "tomorrow" in req.url else DAY
            return reply(dict(day=day,slots=[dict(patient="sample",date=day,time="11:00",ambiguous=False),
                  dict(patient=None,name="Δείγμα 0",date=day,time="13:00",ambiguous=True)] if appointments_available and day!=DAY else []))
        return reply(dict(authenticated=True, staff_role="clinician", applications=[], cases=[], counts={},
                          has_more=False, items=[], appointments=[], total=0, upcoming=[]))

    page.route("**/*", handle)
    def goto(suffix):
        page.goto(BASE+"/static/cockpit/"+suffix)
    def capture(k):
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (k, width)
        page.screenshot(path=tmp_path/f"{k}-{width}.png")
    goto("?view=day")
    expect(page.locator(".cd-attention")).to_contain_text("ΓεΣΥ")
    expect(page.locator("#cd-jobs")).not_to_contain_text("Μαγνητική")
    expect(page.locator('.cd-follow [data-filter="wait"]')).to_contain_text("3")
    ratio = page.locator("#cd-jobs").bounding_box()["width"] / page.locator(".clinical-two-panels").bounding_box()["width"]
    assert abs(ratio - (0.6 if width > 1100 else 1)) < .03
    capture("day")
    page.locator(".cd-attention").get_by_text("Άνοιγμα email").click()
    expect(page.locator(".desk-notice")).to_contain_text("δεν επιβεβαιώνει")
    page.locator(".doctor-icloud-linking input").fill("Συνθετικό")
    page.get_by_text("Βρες υπάρχουσα εκκρεμότητα").click()
    page.get_by_text("Δες εκκρεμότητες").click()
    expect(page.locator(".doctor-icloud-candidates")).to_contain_text("Μαγνητική")
    assert any("/sample/pending?signed_only=true" in url for url in reads)
    assert not decisions
    page.once("dialog",lambda dialog:dialog.accept())
    page.get_by_text("Νέο στοιχείο → Προσοχή").first.click()
    expect(page.locator(".doctor-icloud-workflow")).to_contain_text("παραμένει ανοικτή")
    assert decisions==["information"]
    page.locator("#doctorIcloudInboxReload").click()
    page.locator("#deskMailTypes").get_by_text("ΓεΣΥ").click()
    expect(page.locator("#doctorIcloudInboxRows .clinical-inbox-row")).to_have_count(1)
    page.locator("#doctorIcloudInboxRows .clinical-inbox-row").click()
    expect(page.locator(".desk-notice")).to_be_visible()
    capture("mail")
    goto("?view=obligations")
    expect(page.locator(".wl-head")).to_have_count(5)
    assignment_source["available"] = False
    page.locator("#doctorObligationsReload").click()
    expect(page.locator("#doctorObligationsState")).to_contain_text("αναθέσεις φακέλου")
    expect(page.locator(".wl-head")).to_have_count(5)
    expect(page.locator("#doctorObligationsTotal")).to_have_text("—")
    assignment_source["available"] = True
    page.locator("#doctorObligationsReload").click()
    expect(page.locator("#doctorObligationsState")).not_to_contain_text("Μερική εικόνα")
    expect(page.locator("#wlRail")).to_be_hidden()
    assert page.locator(".wl-list").bounding_box()["width"] >= page.locator(".wl-layout").bounding_box()["width"]-2
    capture("obligations-wide")
    appointments_available = True
    page.locator("#doctorObligationsReload").click()
    expect(page.locator(".wl-head")).to_have_count(5)
    expect(page.locator(".wl-head").first).to_contain_text("Εκπρόθεσμη")
    expect(page.locator("#wlRail")).to_contain_text("Αύριο")
    expect(page.locator("#wlRail")).not_to_contain_text("Δείγμα 0")
    capture("obligations")
    page.locator("#wlPages").get_by_text("Επόμενοι").click()
    expect(page.locator(".wl-head")).to_have_count(2)
    page.locator("#wlPages").get_by_text("Παλαιότερες").click()
    expect(page.locator(".wl-head").first).to_contain_text("Δείγμα 0")
    page.locator("#deskTaskTypes").select_option("MRI")
    expect(page.locator(".wl-head")).to_contain_text("Νέο στοιχείο")
    page.locator(".wl-head").click()
    expect(page.locator(".doctor-obligation-row")).to_have_count(1)
    expect(page.locator(".doctor-obligation-row")).to_contain_text("Παραλήφθηκε")
    capture("tasks")
    page.locator(".wl-actions").get_by_text("Στην επίσκεψη",exact=True).click()
    page.locator(".wl-actions select").select_option("review")
    expect(page.locator(".wl-actions input")).to_have_value("2026-12-12")
    page.locator(".wl-actions select").select_option("next_visit")
    page.locator(".wl-actions").get_by_text("Αποθήκευση").click()
    expect(page.locator('[data-bucket="visit"] strong')).to_have_text("1")
    page.locator('[data-bucket="visit"]').click()
    expect(page.locator(".wl-head")).to_contain_text("Μαγνητική")
    page.locator("#wlRail").get_by_text("Προετοιμασία").click()
    expect(page.locator(".doctor-obligation-row")).to_have_count(3)
    expect(page.locator(".wl-actions").first).to_contain_text("Στην επόμενη επίσκεψη")
    page.locator("#doctorObligationsFeedback").get_by_text("Αναίρεση").click()
    expect(page.locator('[data-bucket="visit"] strong')).to_have_text("0")
    assert decisions==["information","next_visit","undo"]
    goto("?view=day")
    expect(page.locator(".cd-attention")).to_contain_text("Νέο στοιχείο")
    expect(page.locator(".cd-attention")).not_to_contain_text("Αξιολόγηση μέτρησης")
    expect(page.locator(".cd-work")).not_to_have_count(0)
    expect(page.locator(".cd-quick #captureTestPatient")).to_have_count(0)
    expect(page.locator(".cd-overdue")).to_contain_text("1")
    expect(page.locator(".cd-unscheduled")).to_contain_text("3")
    expect(page.locator(".cd-tab").first).to_have_text("Σήμερα 2")
    if width >= 1000:
        page.locator('.cx-rail a[href$="#closing"]').click()
    else:
        if not page.locator("#ceGlobalShortcuts").is_visible():
            page.locator(".cx-rail .ce-fold").click()
        page.locator("#ceGlobalShortcuts").click()
        page.locator('#ceGlobalShortcutsPanel a[href$="#closing"]').click()
    closing = page.locator(".db-sheet")
    expect(closing.locator(".db-dusk")).to_be_visible()
    expect(closing).to_contain_text("Σήμερα · 2")
    expect(closing.locator(".db-row")).to_have_count(0)
    expect(closing.get_by_text("Πλήρες ημερολόγιο →")).to_be_visible()
    expect(closing.locator(".db-finished details[open]")).to_have_count(0)
    closing.get_by_text("Σήμερα",exact=True).click()
    expect(closing.locator(".db-intro")).to_be_visible()
    expect(closing.locator(".db-hello")).to_have_text("Καλημέρα.")
    page.clock.set_fixed_time(datetime(2026,12,11,20,27,tzinfo=timezone.utc))
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(closing.locator(".db-hello")).to_have_text("Καλησπέρα.")
    page.clock.set_fixed_time(datetime(2026,12,11,8,15,tzinfo=timezone.utc))
    expect(closing.locator(".db-sage")).to_contain_text("Σήμερα · 2")
    closing.get_by_text("Αύριο",exact=True).click()
    expect(closing.locator(".db-intro")).to_contain_text("Για αύριο")
    expect(closing.locator(".db-sage")).to_contain_text("Σήμερα · 2")
    closing.get_by_text("Κλείσιμο ημέρας",exact=True).click()
    expect(closing.locator(".db-dusk")).to_be_visible()
    capture("closing")
    assert closing.evaluate("e=>e.scrollWidth<=e.clientWidth+1")
    expect(closing).to_contain_text("Χειρουργεία προς προγραμματισμό · 3")
    closing.get_by_role("button",name="Εμφάνιση εργασιών · Εκπρόθεσμες προς έλεγχο · 1").click()
    expect(closing).to_be_hidden()
    expect(page.locator("#cd-jobs")).to_be_visible()
    expect(page.locator(".cd-work")).to_have_count(1)
    expect(page.locator(".cd-work")).to_contain_text("Εκπρόθεσμη")
    page.locator(".cd-unscheduled").click()
    expect(page.locator("#surgeryTableBody tr:visible")).to_have_count(3)
    expect(page.locator("#surgeryTableBody")).not_to_contain_text("Δείγμα 3")
    page.locator("#surgeryShowAll").click()
    expect(page.locator("#surgeryTableBody tr:visible")).to_have_count(4)
    goto("?view=day")
    expect(page.locator(".cd-work")).to_have_count(2)
    expect(page.locator(".cd-work .cd-tag").get_by_text("Χωρίς προθεσμία")).to_have_count(0)
    page.locator(".day-more summary").click()
    page.locator('.cd-follow [data-filter="none"]').click()
    expect(page.locator('[data-bucket="none"]')).to_have_attribute("aria-pressed","true")
    expect(page.locator(".wl-head")).to_have_count(5)
    page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
    expect(page.locator("#wlRail")).to_be_empty()
    expect(page.locator("#doctorObligationsRows")).to_be_empty()
    chart_assignments.append(chart_task)
    goto("?view=secretary")
    expect(page.locator(".ss-side")).to_have_count(0)
    capture("secretary-closed")
    page.get_by_role("button", name="Προς γραμματεία · 2").click()
    expect(page.locator(".desk-handoff")).to_have_count(2)
    expect(page.locator(".ss-side")).to_contain_text("Ζητήθηκε επανεξέταση")
    expect(page.locator(".ss-side")).to_contain_text("Προτεραιότητα · Αυξημένη")
    expect(page.locator(".ss-side")).to_contain_text("Οδηγίες · Πρωί")
    expect(page.locator(".ss-side")).to_contain_text("Εργασία γραμματείας")
    expect(page.locator(".ss-side")).not_to_contain_text("Άλλη υποχρέωση")
    expect(page.locator(".desk-request button.cd-main")).to_be_enabled()
    capture("secretary")
    expect(page.locator(".ss-queue").get_by_role("button", name="Ανοιχτά · —")).to_be_visible()
    expect(page.locator(".ss-chips").get_by_role("button", name="Αποτελέσματα 1")).to_be_visible()
    page.locator(".ss-queue").get_by_role("button", name="Όλα · 2").click()
    page.locator(".ss-chips").get_by_role("button", name="Αποτελέσματα 1").click()
    expect(page.locator(".desk-request")).to_have_count(1)
    page.locator(".ss-chips").get_by_role("button", name="Όλα 2").click()
    if width == 1440:
        for w in (1024, 1252, 1440):
            page.set_viewport_size({"width":w, "height":960})
            assert page.evaluate("""() => [...document.querySelectorAll('.ce-global-actions > :not([hidden])')]
                .filter(x=>x.offsetWidth && getComputedStyle(x).position!=='absolute')
                .every(x=>x.scrollWidth<=x.clientWidth+1)"""), w
    page.locator(".desk-request").filter(has_text="Δείγμα κλήσης").get_by_text("Διαχείριση").click()
    panel=page.locator("dialog[open] .desk-lookup")
    panel.locator("summary").click()
    panel.locator("input").fill("Συνθετικό")
    panel.get_by_text("Βρες υπάρχουσα εκκρεμότητα").click()
    panel.get_by_text("Δες εκκρεμότητες").click()
    expect(panel).to_contain_text("Μαγνητική")
    expect(panel).to_contain_text("Αναμονή αποτελέσματος")
    page.locator("dialog[open]").get_by_role("button",name="Κλείσιμο",exact=True).click()
    expect(page.locator(".desk-queue")).to_contain_text("Ασαφής")
    uncertain = page.locator(".desk-request").filter(has_text="Ασαφής")
    expect(uncertain.locator("input[type=checkbox]")).to_be_disabled()
    expect(uncertain.locator("button.cd-main")).to_have_count(0)
    page.locator(".desk-request").filter(has_text="Δείγμα κλήσης").locator("input[type=checkbox]").check()
    expect(page.locator(".cd-feedback").first).to_contain_text("Καταχωρίστηκε η διεκπεραίωση")
    page.locator(".cd-feedback").first.get_by_text("Αναίρεση").click()
    expect(page.locator(".cd-feedback").first).to_contain_text("Η εκκρεμότητα επανήλθε")
    chart_assignments.clear()
    page.evaluate("""() => {const h=document.getElementById('visitWorkspaceHome');
      h.hidden=true; h.hidden=false;}""")
    expect(page.locator(".ss-side")).not_to_contain_text("Ζητήθηκε επανεξέταση")
    expect(page.locator(".desk-handoff")).to_have_count(1)
    page.locator(".desk-handoff").filter(has_text="Εργασία γραμματείας").get_by_role("button",name="Φάκελος και ενέργειες").click()
    dialog=page.locator("#doctorObligationDialog")
    expect(dialog).to_be_visible()
    dialog.get_by_text("Στοιχεία ανάθεσης στη γραμματεία").click()
    dialog.get_by_label("Κατηγορία ανάθεσης").select_option("results")
    dialog.get_by_label("Προτεραιότητα ανάθεσης").select_option("high")
    dialog.get_by_label("Οδηγίες ανάθεσης").fill("Ενημέρωση μετά την παραλαβή")
    dialog.get_by_role("button",name="Αποθήκευση ανάθεσης").click()
    expect(page.locator("#doctorObligationsFeedback")).to_contain_text("στοιχεία ανάθεσης αποθηκεύτηκαν")
    goto("?view=day")
    expect(page.locator(".cd-attention")).to_contain_text("Ενημέρωση μετά την παραλαβή")
    goto("?view=secretary")
    if page.locator(".ss-side").count() == 0:
        page.get_by_role("button",name="Προς γραμματεία",exact=False).click()
    expect(page.locator(".ss-side")).to_contain_text("Ενημέρωση μετά την παραλαβή")
    expect(page.locator(".ss-side")).to_contain_text("Προτεραιότητα · Αυξημένη")
    # A removed request must not pass keyboard focus to a different request
    # with the same displayed name and therefore the same checkbox label.
    extra_requests.append(dict(request,todo_id='req-2'))
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    same_name=page.locator('.desk-request').filter(has_text='Δείγμα κλήσης')
    expect(same_name).to_have_count(2)
    page.wait_for_timeout(350)
    same_name.nth(1).locator('input[type=checkbox]').focus()
    extra_requests.clear()
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(same_name).to_have_count(1)
    remaining=same_name.locator('input[type=checkbox]')
    assert not remaining.evaluate('(n) => document.activeElement === n')
    page.keyboard.press('Space')
    assert request['handled'] is False
    review_source["items"]=[dict(name="Συνθετική ένδειξη",logged_at=DAY+"T09:00:00Z",
        excerpt="Η υπόθεση παραμένει εκκρεμής.",call_handled=False),
        dict(name="Συνθετική σημειωμένη",logged_at=DAY+"T08:30:00Z",
        excerpt="Η απάντηση παραμένει εκκρεμής.",call_handled=True)]
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    indication=page.locator(".ss-alert").filter(has_text="Συνθετική ένδειξη")
    expect(indication).to_contain_text("Πιθανή εκκρεμότητα · σύνοψη")
    expect(indication).to_contain_text("Η υπόθεση παραμένει εκκρεμής")
    expect(indication).to_contain_text("Χρειάζεται έλεγχος")
    expect(indication.locator("input[type=checkbox]")).to_have_count(0)
    expect(indication.get_by_role("button",name="Ιστορικό κλήσεων")).to_be_visible()
    checked=page.locator(".ss-alert").filter(has_text="Συνθετική σημειωμένη")
    expect(checked).to_have_count(0)
    expect(page.locator(".ss-queue")).to_contain_text("Ανοιχτά · —")
    search=page.locator('.ss-search')
    search.fill('Δείγμα')
    search.evaluate('(n) => n.setSelectionRange(2, 2)')
    page.evaluate("""() => {
      window.__reviewTrace=[];
      window.__reviewObserver=new MutationObserver(() => window.__reviewTrace.push(
        [...document.querySelectorAll('.ss-alert')].some(n => n.textContent.includes('Συνθετική ένδειξη'))));
      window.__reviewObserver.observe(document.querySelector('#doctorAttentionList'),{childList:true});
    }""")
    review_hold['enabled']=True
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator('.summary-review-refresh')).to_be_visible()
    expect(indication).to_be_visible()
    expect(search).to_be_focused()
    expect(search).to_have_value('Δείγμα')
    assert search.evaluate('(n) => n.selectionStart')==2
    assert review_hold['routes']
    review_hold['enabled']=False
    review_hold['routes'].pop(0).fulfill(json=review_source)
    expect(page.locator('.summary-review-refresh')).to_be_hidden()
    expect(indication).to_be_visible()
    expect(search).to_be_focused()
    assert all(page.evaluate('window.__reviewTrace'))
    page.evaluate('window.__reviewObserver.disconnect()')
    search.fill('')
    # If the source fails, last confirmed indications are cleared and coverage is partial.
    review_hold['enabled']=True
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator('.summary-review-refresh')).to_be_visible()
    assert review_hold['routes']
    review_hold['enabled']=False
    review_hold['routes'].pop(0).fulfill(status=503)
    expect(indication).to_have_count(0)
    expect(page.locator('.day-source-note')).to_contain_text('Έλεγχος συνοψών')
    review_source["items"]=[dict(name=f"Συνθετική δοκιμή {i}",logged_at=DAY+"T09:00:00Z",
        excerpt="Η υπόθεση παραμένει εκκρεμής.",call_handled=False) for i in range(10)]
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator(".ss-alert").filter(has_text="Συνθετική δοκιμή").first).to_be_visible()
    page.get_by_role("button",name="Περισσότερα",exact=True).click()
    expect(page.locator(".ss-alert").filter(has_text="Συνθετική δοκιμή")).to_have_count(10)
    goto("?view=day")
    expect(page.locator(".cd-attention")).to_contain_text("Η υπόθεση παραμένει εκκρεμής")
    review_source["coverage"]="partial"
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator(".day-source-note")).to_contain_text("Έλεγχος συνοψών")
    expect(page.locator(".cd-attention")).to_contain_text("Η υπόθεση παραμένει εκκρεμής")
    page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
    expect(page.locator("#doctorAttentionList")).not_to_contain_text("Δείγμα κλήσης")
    expect(page.locator("#doctorAttentionList")).not_to_contain_text("Ζητήθηκε επανεξέταση")
    assert not errors and writes == [True, False, "assignment-metadata"], (errors, writes)
    page.close()
