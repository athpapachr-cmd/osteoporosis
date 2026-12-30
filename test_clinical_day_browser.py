"""Production entry and assets. Intercept every request with synthetic records."""
import shutil
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlsplit
from playwright.sync_api import expect, sync_playwright

BASE = "https://day.test"
API = "/clinical/reception-calls/requests"
DAY = "2026-12-11"
OTHER = "2026-12-22"
CHECK = "schedule_check_" + "b" * 64


def slot(uid, hour, day=OTHER):
    return dict(uid=uid, start=f"{day}T{hour}:00:00+02:00", end=f"{day}T{hour}:20:00+02:00",
                day=day, clinic="limassol", reason="Συνθετικό ραντεβού", future=True)


def test_day():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            for width in (1440, 1268, 634, 390, 320):
                exercise(browser, width)
        finally:
            browser.close()


def exercise(browser, width):
    context = browser.new_context(viewport={"width": width, "height": 1024}, timezone_id="Asia/Nicosia")
    page = context.new_page()
    page.set_default_timeout(4500)
    page.clock.install(time=datetime(2026, 12, 11, 8, 15, tzinfo=timezone.utc))
    errors, writes = [], []
    held,recents=[],[]
    page.on("pageerror", lambda e: errors.append(str(e)))
    state = dict(slots=2, online=True, agenda=True, handled=False, fail=True, authorized=True)
    pair = [slot("first", "09"), slot("second", "11")]
    calls = [dict(todo_id="req-"+str(i), name="Δοκιμή Σύνοψης", summary="Αίτημα ενημέρωσης για MRI",
                  types=["results"], logged_at=DAY+f"T0{i}:15:00Z", phone="+357 00 000000",
                  handled=False, urgent=False, repeat=2) for i in [6, 7]]
    calls.append({**calls[0], "todo_id": "req-b", "name": "Δείγμα Επικοινωνίας", "types": ["documents"],
                  "repeat": 0, "summary": "Έκδοση αναρρωτικής άδειας"})

    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(BASE):
            return route.abort()
        if path.endswith("/recent-encounters"):
            recents.append(path)
        if path.endswith("/clinical-day.js") and width==1440 and not held:
            held.append(route)
            return
        if path.startswith("/static/"):
            file = Path(path[1:])
            return route.fulfill(path=file / "index.html" if path.endswith("/") else file)
        if not state["authorized"]:
            return route.fulfill(status=401)
        if path=="/clinical/reception-calls/summary-review":
            return route.fulfill(json=dict(source="call_summary_review",coverage="available",items=state.get("reviews", [])))
        if path=="/clinical/chart-assignments":
            return route.fulfill(json=dict(source="chart_assignments",items=[]))
        if path.endswith("/calendar/visit-brief/daily"):
            return route.fulfill(json=dict(day=req.post_data_json["target_date"],rows=[
                dict(state=status, context="a"*64, booking=dict(booking_uid="cal.com:"+str(hour),start_at=slot(str(hour),hour,DAY)["start"]))
                for hour,status in enumerate(["changed","ready","todo","todo","ready"],11)]))
        if req.method != "GET":
            if path == "/clinical/clinic-utilities/rf/api/outcomes/search":
                return route.fulfill(json=dict(applications=[], counts={}))
            body = req.post_data_json
            writes.append((path, body))
            if path == API+"/context/handled":
                assert body["todo_id"] == CHECK
                state["handled"] = body["handled"]
            elif path == API+"/handled":
                if state["fail"] and body["todo_id"] == "req-7":
                    return route.fulfill(status=503)
                next(x for x in calls if x["todo_id"] == body["todo_id"])["handled"] = body["handled"]
            else:
                errors.append(path)
                return route.abort()
            return route.fulfill(json=body)
        if path == "/clinical/reception-calls/peek":
            return route.fulfill(json=dict(source="reception_dashboard",coverage="available_call_log_max_200",
                is_unread_count=False,unhandled_count=1,missing_summary_count=1,
                calls=[dict(call_id="call-missing",todo_id="todo-missing",logged_at=DAY+"T07:37:00+02:00",
                            name="Συνθετικός καλών",phone="",summary="Δεν υπάρχει ακόμη διαθέσιμη σύνοψη.",
                            summary_missing=True,summary_pending=False,kind="",handled=False)]))
        if path == API:
            count = sum(not x["handled"] for x in calls[:2])
            for row in calls[:2]:
                row["repeat"] = count if not row["handled"] else 0
            return route.fulfill(json=dict(source="reception_requests", requests=calls, coverage="known_reception_requests"))
        if path == API+"/context":
            if not state["online"]:
                return route.fulfill(status=503)
            schedule = dict(name="Συνθετική Κράτηση", day=OTHER, todo_id=CHECK, bookings=pair, handled=state["handled"])
            return route.fulfill(json=dict(coverage_start=DAY, coverage_end="2027-01-10", fetched_at=DAY+"T08:15:00Z",
                                           checks=[schedule] if state["slots"] == 2 else [], matches={}, possible_groups=[]))
        if path == "/clinical/calendar/agenda":
            other = "2026-12-21" in req.url
            if other and not state["agenda"]:
                return route.fulfill(status=503)
            items = pair[:state["slots"]] if other else [slot(str(n), n, DAY) for n in range(11, 16)]
            return route.fulfill(json=[dict(appointment_id="cal.com:"+s["uid"], start_at=s["start"], end_at=s["end"],
                                            patient_display_name="Συνθετικός Ασθενής", reason=["Επανεξέταση","Πρώτη επίσκεψη","Αλλαγή τραύματος","Επανέλεγχος","Εξέταση"][i], clinic="limassol")
                                       for i,s in enumerate(items)])
        return route.fulfill(json=dict(authenticated=True, staff_role="clinician", applications=[], cases=[],
                                       has_more=False, items=[], appointments=[], total=0, upcoming=[]))

    page.route("**/*", handle)
    page.goto(BASE+"/static/cockpit/?view=day",wait_until="commit")
    if width==1440:
        expect(page.locator(".desk-start")).to_be_visible()
        page.wait_for_timeout(4200)  # Previous CSS revealed the legacy layout at 4s.
        for selector in (".doctor-brand",".doctor-command-bar","#visitSidebar","#visitWorkspaceHome",".shell .footer"):
            expect(page.locator(selector)).to_be_hidden()
        held[0].fulfill(path=Path("static/cockpit/clinical-day.js"))
    page.wait_for_load_state("domcontentloaded")
    expect(page.locator(".desk-start")).to_be_hidden()
    assert not recents
    root = page.locator("#doctorAttentionList")
    dialog = page.locator(".cd-dialog")
    expect(root).to_contain_text("Δύο κρατήσεις")
    expect(root.get_by_role("heading",name="Αιτήματα και υποχρεώσεις")).to_be_visible()
    missing=root.get_by_role("link",name="Κλήσεις χωρίς σύνοψη · 1")
    expect(missing).to_have_attribute("href","?view=calls&missing=1")
    expect(root.locator(".cd-flag").filter(has_text="Δοκιμή Σύνοψης")).to_have_count(0)
    expect(root.locator(".cd-work").filter(has_text="Επαναλαμβανόμενο")).to_have_count(1)
    expect(root.locator('a[href$="/sick-leave"]')).to_have_count(1)
    expect(page.locator(".hg-row").filter(has_text="Αλλαγή τραύματος")).to_have_count(1)
    expect(page.locator(".hg-row.next")).to_contain_text("Προετοιμασία")
    expect(page.locator(".hg-row.next .cx-state")).to_have_text("Νέα στοιχεία")
    expect(page.locator(".db-ribbon")).to_contain_text("2 από 5 έτοιμα")
    assert not errors and not writes
    if width == 1268:
        detail = context.new_page()
        detail.route("**/*", handle)
        detail.goto(BASE+"/static/cockpit/?view=calls&missing=1")
        expect(detail.locator("#doctorPopoverContent")).to_contain_text("Κλήσεις χωρίς διαθέσιμη σύνοψη · 1")
        expect(detail.locator("#doctorPopoverContent")).to_contain_text("Συνθετικός καλών")
        detail.close()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    out = Path("cockpit-v4-browser-evidence")
    out.mkdir(exist_ok=True)
    page.screenshot(path=out / f"day-{width}.png", full_page=True)
    page.get_by_title("Απόκρυψη οθόνης").click()
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator(".ce-shield")).to_be_visible()
    page.get_by_text("Εμφάνιση οθόνης", exact=True).click()
    if width in (1268, 634, 390):
        caller = "Άγνωστος καλών · +357 00 000000"
        state["reviews"] = [dict(name=caller, logged_at=DAY+"T08:30:00Z",
            excerpt="Εκκρεμεί η επικοινωνία για το αίτημα.", call_handled=False)]
        calls.extend([
            dict(calls[0], todo_id="pain", repeat=0, urgent=True, name="Δείγμα Α",
                 summary="Έντονος πόνος μετά από ένεση · ζητά άμεση επικοινωνία"),
            dict(calls[0], todo_id="referral", repeat=0, urgent=True, name="Δείγμα Β",
                 summary="Ζητά επίσπευση για παραπεμπτικό τριών φυσιοθεραπειών · ο γιατρός λείπει στο εξωτερικό. Έχει ήδη κάνει θεραπείες και ζητά επικοινωνία για τη συνέχεια.",
                 logged_at="2026-12-05T08:15:00Z"),
        ])
        page.reload()
        review = root.locator(".cd-flag").filter(has_text=caller)
        expect(review).to_be_visible()
        review.locator(".cd-summary").click()
        expect(dialog).to_contain_text(caller)
        page.keyboard.press("Escape")
        state["reviews"] = []
        pain = root.locator(".cd-flag").filter(has_text="Δείγμα Α")
        referral = root.locator(".cd-flag").filter(has_text="Δείγμα Β")
        expect(referral.locator(".cd-urgent")).to_have_count(1)
        expect(referral.locator(".day-time strong")).to_have_text("πριν 6 ημέρες")
        expect(referral.locator(".cd-card-details")).to_have_text("Λεπτομέρειες ›")
        referral.locator(".cd-summary").click()
        expect(dialog).to_contain_text("Έχει ήδη κάνει θεραπείες")
        close=dialog.get_by_role("button",name="Κλείσιμο",exact=True)
        expect(close).to_be_visible()
        box, close_box = dialog.bounding_box(), close.bounding_box()
        assert close_box['x'] + close_box['width'] > box['x'] + box['width'] * .8
        assert close_box['y'] - box['y'] < 40
        close.click()
        expect(dialog).not_to_be_visible()
        referral.locator(".cd-summary").click()
        page.keyboard.press("Escape")
        referral.locator(".day-options").click()
        choice = dialog.get_by_label("Χρώμα καρτέλας")
        choice.select_option("blue")
        expect(referral).to_have_class("cd-flag desk-calm")
        choice.select_option("amber")
        expect(referral).to_contain_text("δική σου επιλογή")
        expect(referral).to_contain_text("Ένδειξη γραμματείας")
        expect(dialog.get_by_role("link", name="Φυσιοθεραπεία ↗")).to_have_attribute(
            "href", "/clinical/clinic-utilities/physio-referral")
        expect(referral.locator(".cd-urgent")).to_have_count(0)
        expect(pain.locator(".cd-urgent")).to_have_count(1)
        page.screenshot(path=out / f"choice-{width}.png")
        page.reload()
        referral = root.locator(".cd-flag").filter(has_text="Δείγμα Β")
        expect(referral).to_contain_text("δική σου επιλογή")
        other=page.context.new_page()
        other.route("**/*",handle)
        other.goto(BASE+"/static/cockpit/patient-requests/")
        coloured=other.locator("article[data-call-colour=amber]").filter(has_text="Δείγμα Β")
        expect(coloured).to_be_visible()
        expect(coloured.locator(".cx-request-head")).to_contain_text("Ενέργεια · δική σου επιλογή")
        expect(coloured.locator(".cx-request-head")).to_contain_text("Γραμματεία: ένδειξη προτεραιότητας")
        if width == 1268:
            coloured.locator(".cx-request-head").click()
            coloured.locator("input[type=checkbox]").click()
            expect(other.get_by_text("Το αίτημα διεκπεραιώθηκε.")).to_be_visible()
            assert other.evaluate("Object.keys(localStorage).filter(k=>k.startsWith('cockpit.call-colour.v1.')).length") == 0
            other.get_by_role("button",name="Αναίρεση",exact=True).click()
            expect(other.locator("article[data-call-colour=amber]")).to_have_count(0)
            writes.clear()
            other.close()
            page.reload()
            referral = root.locator(".cd-flag").filter(has_text="Δείγμα Β")
            expect(referral.locator(".cd-urgent")).to_have_count(1)
            referral.locator(".day-options").click()
            choice=dialog.get_by_label("Χρώμα καρτέλας")
            choice.select_option("amber")
            page.keyboard.press("Escape")
        else:
            other.close()
        referral.locator(".day-options").click()
        choice=dialog.get_by_label("Χρώμα καρτέλας")
        expect(choice).to_have_value("amber")
        page.keyboard.press("Escape")
        expect(dialog).not_to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=out / f"review-{width}.png", full_page=True)
        referral.locator(".day-options").click()
        expect(choice).to_have_value("amber")
        choice.select_option("")
        expect(referral.locator(".cd-urgent")).to_have_count(1)
        assert not errors and not writes
        page.keyboard.press("Escape")
        del calls[-2:]
        page.reload()
        expect(root).to_contain_text("Δύο κρατήσεις")
    if width==1268:
        # A stale name must never open the following appointment between clock ticks.
        next_link = page.locator(".day-next")
        expect(next_link).to_contain_text("11:00")
        page.clock.set_system_time(datetime(2026,12,11,9,1,tzinfo=timezone.utc))
        next_link.click()
        expect(next_link).to_contain_text("12:00")
        assert not errors and not writes
        page.close()
        return
    if width != 1440:
        if not page.locator("#ceGlobalShortcuts").is_visible():
            page.locator(".cx-rail .ce-fold").click()
        page.locator("#ceGlobalShortcuts").click()
        expect(page.get_by_text("Ασθενείς", exact=True).filter(visible=True).first).to_be_visible()
        page.close()
        return
    page.locator(".day-filters summary").click()
    root.locator("select").select_option(label="Έγγραφα")
    expect(root).to_contain_text("Έκδοση αναρρωτικής")
    root.get_by_text("Έλεγχος ωρών").click()
    dialog.get_by_text("Ισχύουν όλες οι κρατήσεις").click()
    expect(root).not_to_contain_text("Δύο κρατήσεις")
    assert writes == [(API+"/context/handled", {"todo_id": CHECK, "handled": True})]
    assert not any(c["handled"] for c in calls)
    page.locator(".day-filters summary").click()
    root.locator("select").select_option("")
    page.locator('.cx-rail a[href$="#closing"]').click()
    expect(page.locator(".db-finished")).to_contain_text("Επιβεβαιώθηκαν σήμερα σε αυτή τη σελίδα · 1")
    page.locator(".db-finished").get_by_text("Όλα τα ολοκληρωμένα →").click()
    expect(page.locator(".db-sheet")).to_be_hidden()
    root.get_by_text("Ολοκληρωμένες", exact=False).first.click()
    root.get_by_text("Επιβεβαιωμένες κρατήσεις").click()
    dialog.get_by_text("Επαναφορά ελέγχου").click()
    expect(root).to_contain_text("Δύο κρατήσεις")
    state.update(online=False, slots=1)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(page.locator(".day-source-note")).to_contain_text("Δεν επιβεβαιώθηκαν")
    expect(root).to_contain_text("Δύο κρατήσεις")
    state.update(online=True, agenda=False)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Αλλαγή κρατήσεων")
    state.update(agenda=True, slots=0)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Δεν βρέθηκε καμία")
    state.update(slots=1)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Απομένει μία")
    expect(page.locator(".cd-feedback").last).to_contain_text("Απομένει μία")
    state.update(slots=0)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Δεν βρέθηκε καμία")
    expect(page.locator("#visitWorkspaceHome")).not_to_contain_text("Απομένει μία")
    state.update(slots=1)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Απομένει μία")
    state.update(online=False)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Χρειάζεται επανέλεγχος")
    expect(page.locator("#visitWorkspaceHome")).not_to_contain_text("Απομένει μία")
    state.update(online=True)
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(root).to_contain_text("Απομένει μία")
    assert len(writes) == 2
    root.locator(".cd-tab").filter(has_text="Σήμερα").first.click()
    root.locator(".cd-workopen").filter(has_text="Δοκιμή Σύνοψης").click()
    for box in dialog.get_by_role("checkbox").all():
        box.check()
    dialog.get_by_text("Καταχώριση απάντησης").click()
    expect(page.locator(".cd-feedback").first).to_contain_text("1 από 2")
    expect(root).to_contain_text("Αναμένεται ακόμη απάντηση")
    assert calls[0]["handled"] and not calls[1]["handled"]
    root.locator(".cd-flag").filter(has_text="Δοκιμή Σύνοψης").locator(".day-options").click()
    dialog.get_by_text("Δεν απάντησε", exact=False).click()
    dialog.locator("input").fill("10:16")
    dialog.get_by_text("Ορισμός επανάκλησης").click()
    expect(root).to_contain_text("10:16")
    assert page.evaluate("Object.keys(localStorage).some(k=>/^ce\\.retry\\.v1\\.[a-f0-9]{64}$/.test(k))")
    page.clock.fast_forward(65000)
    expect(root).to_contain_text("Ώρα επανάκλησης")
    assert len(writes) == 4
    root.locator(".cd-flag").filter(has_text="Δοκιμή Σύνοψης").locator(".day-options").click()
    state["authorized"] = False
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    expect(dialog).not_to_be_visible()
    expect(root).not_to_contain_text("Σύνοψης")
    assert not errors, errors
    page.close()


def test_step_a_open_tasks_and_tools(tmp_path):
    """Urgent overflow, upcoming and undated records survive a failed schedule read."""
    rows = [dict(todo_id=f"req-{i}", name=f"Δείγμα {i}", summary="Επικοινωνία", types=["callback"],
                 logged_at=DAY+"T08:00:00Z", phone="+357 00 000000", handled=i==6,
                 urgent=i<5, repeat=0) for i in range(7)]
    for label, logged in (("Παλιά κλήση", "2026-12-09T08:00:00Z"),
                          ("Χθεσινή κλήση", "2026-12-10T21:59:00Z"),
                          ("Σημερινή επανάκληση", "2026-12-08T08:00:00Z")):
        rows.append(dict(rows[5], todo_id="call-"+label, name=label, logged_at=logged))
    rows[5]["logged_at"] = "2026-12-10T22:01:00Z"  # 00:01 in Cyprus
    pending = [dict(patient_id="sample", patient_name="Συνθετικό", pending_id=f"test{i}",
                    description=f"Έλεγχος {i}", status="open", review_date=d, item_type="test",
                    source_date=DAY) for i,d in enumerate(["2026-12-12","2026-12-19",None])]
    errors, unexpected = [], []

    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(BASE+"/"):
            unexpected.append(path)
            return route.abort()
        if path.startswith("/static/"):
            f = Path(path[1:])
            return route.fulfill(path=f/"index.html" if path.endswith("/") else f)
        if path=="/clinical/chart-assignments":
            return route.fulfill(json=dict(source="chart_assignments",items=[]))
        if path.endswith("/calendar/visit-brief/daily"):
            return route.fulfill(status=503)
        if path==API:
            return route.fulfill(json=dict(source="reception_requests", requests=rows))
        if path.endswith("/clinical-updates"):
            return route.fulfill(json=dict(items=pending,next_after=None))
        if path.endswith("/agenda"):
            return route.fulfill(json=[])
        if req.method!="GET" and not path.endswith("/outcomes/search"):
            unexpected.append(path)
            return route.abort()
        return route.fulfill(json=dict(authenticated=True,staff_role=None,applications=[],cases=[],
                                       has_more=False,items=[],appointments=[],total=0,upcoming=[]))

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            page=browser.new_page(viewport={"width":1268,"height":820},timezone_id="Asia/Nicosia")
            page.set_default_timeout(5000)
            page.clock.install(time=datetime(2026,12,11,8,15,tzinfo=timezone.utc))
            page.on("pageerror",lambda e: errors.append(str(e)))
            page.route("**/*",handle)
            import hashlib
            retry_key = "ce.retry.v1."+hashlib.sha256("call-Σημερινή επανάκληση".encode()).hexdigest()
            retry_time = int(datetime(2026,12,11,10,tzinfo=timezone.utc).timestamp()*1000)
            page.add_init_script(f"localStorage.setItem('{retry_key}', '{retry_time}')")
            page.goto(BASE+"/static/cockpit/?view=day")
            expect(page.locator(".cd-urgent")).to_have_count(5)
            jobs = page.locator("#cd-jobs")
            expect(jobs).to_contain_text("Δείγμα 5")
            expect(jobs).to_contain_text("Σημερινή επανάκληση")
            expect(jobs).not_to_contain_text("Παλιά κλήση")
            expect(jobs).not_to_contain_text("Χθεσινή κλήση")
            page.locator(".day-filters summary").click()
            jobs.get_by_role("button",name="Παλαιότερες κλήσεις 2").click()
            expect(jobs).to_contain_text("Παλιά κλήση")
            expect(jobs).to_contain_text("Χθεσινή κλήση")
            expect(jobs).not_to_contain_text("Σημερινή επανάκληση")
            jobs.get_by_role("button",name="Σήμερα 2").click()
            page.locator(".day-filters summary").click()
            page.locator("#cd-jobs select").select_option(label="Υποχρεώσεις")
            for selector in (".cd-attention","#cd-jobs"):
                page.locator(selector+" .ce-fold").click()
                expect(page.locator(selector+" .ce-fold-note")).to_be_visible()
            expect(page.locator(".cd-attention .ce-fold-note")).to_have_text("Ένδειξη επείγοντος")
            expect(page.locator(".day-source-note")).to_be_visible()
            for selector in (".cd-attention","#cd-jobs"):
                page.locator(selector+" .ce-fold").click()
            expect(page.locator("#cd-jobs select option:checked")).to_have_text("Υποχρεώσεις")
            page.locator(".cd-ribbon, .db-ribbon").first.click()
            brief=page.locator(".db-sheet")
            expect(brief.locator(".db-urgent:visible")).to_have_count(5)
            expect(brief).to_contain_text("Η ανάγνωση ή η αποθήκευση δεν επιβεβαιώθηκε")
            expect(brief).not_to_contain_text("Δεν βρέθηκαν ραντεβού")
            expect(brief.locator(".db-sage")).to_contain_text("Εκκρεμότητες προς έλεγχο 2")
            expect(brief.locator('[data-group="previous"] summary')).to_contain_text("Παλαιότερες κλήσεις · 2")
            expect(brief.locator('[data-group="today"] summary')).to_contain_text("· 2")
            for key in ["tomorrow","later","none"]:
                expect(brief.locator(f'[data-group="{key}"] summary')).to_contain_text("· 1")
            brief.get_by_text("Κλείσιμο ημέρας",exact=True).click()
            expect(brief.locator(".db-finished")).to_contain_text("σε αυτή τη σελίδα · 0")
            expect(brief.locator(".db-finished")).to_contain_text("χωρίς ώρα ολοκλήρωσης · 1")
            expect(brief.locator('[data-group="rest"] > summary')).to_contain_text("· 5")
            expect(brief.get_by_text("Εργαλεία",exact=True)).to_have_count(0)
            page.locator(".pv-new").click()
            expect(page.locator("#doctorPopoverContent")).to_contain_text("Νέος ασθενής")
            expect(page.locator("#doctorPopoverContent a")).to_have_count(0)
            page.keyboard.press("Escape")
            page.locator("#cxTools").click()
            menu=page.locator("#doctorPopover")
            expect(menu).to_be_visible()
            expect(menu.locator("a")).to_have_count(6)
            for path in ["physio-referral","medical-report","sick-leave","rf","baseline-audit/","clinical-learning/"]:
                expect(menu.locator(f'a[href$="/{path}"]')).to_be_visible()
            # A second staff principal on the same origin must see independent choices.
            layout_items = """Object.entries(localStorage).filter(([k])=>k.startsWith('clinical-excellence.layout.')).sort()"""
            browser_choices = page.evaluate(layout_items)
            actor = {"staff_role":"clinician","principal_id":"clinic-clinician"}
            page.route("**/clinical/staff-session",lambda route:route.fulfill(json=actor))
            page.set_viewport_size({"width":1268,"height":820})
            url = BASE+"/static/cockpit/?view=day"
            def load_actor():
                with page.expect_response("**/clinical/staff-session"):
                    page.goto(url)
                expect(page.locator("#ceGlobalNav .ce-fold")).to_be_visible()
            load_actor()
            nav = page.locator("#ceGlobalNav .ce-fold")
            expect(nav).to_have_attribute("aria-expanded","true")
            nav.click()
            page.locator(".cd-attention .ce-fold").click()
            expect(page.locator(".cd-attention .ce-fold-note")).to_be_visible()
            assert page.evaluate(layout_items) == browser_choices + [
                ["clinical-excellence.layout.v1.clinic-clinician.dayDecisions","1"],
                ["clinical-excellence.layout.v1.clinic-clinician.nav","1"]]
            actor.update(staff_role="secretary",principal_id="clinic-secretary")
            load_actor()
            expect(nav).to_have_attribute("aria-expanded","true")
            actor.update(staff_role="clinician",principal_id="clinic-clinician")
            load_actor()
            expect(nav).to_have_attribute("aria-expanded","false")
            expect(page.locator(".cd-attention .ce-fold-note")).to_be_visible()
            page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
            expect(nav).to_have_attribute("aria-expanded","true")
            assert not errors and not unexpected
        finally:
            browser.close()

        # Close the entire browser, keeping only the synthetic profile on disk.
        def open_profile():
            context = pw.chromium.launch_persistent_context(
                str(tmp_path / "profile"), executable_path=shutil.which("google-chrome") or shutil.which("chromium"),
                viewport={"width":1268,"height":820}, timezone_id="Asia/Nicosia")
            page = context.pages[0]
            page.clock.set_fixed_time(datetime(2026,12,11,8,15,tzinfo=timezone.utc))
            page.route("**/*",handle)
            page.route("**/clinical/staff-session",lambda route:route.fulfill(
                status=503,json={"detail":"Staff access is not enabled"}))
            page.goto(url)
            expect(page.locator(".cd-urgent")).to_have_count(5)
            return context, page

        context, page = open_profile()
        try:
            for selector in ("#ceGlobalNav",".cd-attention","#cd-jobs"):
                page.locator(selector+" .ce-fold").click()
            page.locator(".db-ribbon").click()
            for selector in (".db-peach",".db-sage"):
                page.locator(selector+" .ce-fold").click()
            assert page.evaluate(layout_items) == [
                ["clinical-excellence.layout.v1.browser."+key,"1"]
                for key in ("briefDecisions","briefWork","dayDecisions","dayWork","nav")]
        finally:
            context.close()
        context, page = open_profile()
        try:
            for selector in ("#ceGlobalNav",".cd-attention","#cd-jobs"):
                expect(page.locator(selector+" .ce-fold")).to_have_attribute("aria-expanded","false")
            page.locator(".db-ribbon").click()
            for selector in (".db-peach",".db-sage"):
                expect(page.locator(selector+" .ce-fold")).to_have_attribute("aria-expanded","false")
        finally:
            context.close()
