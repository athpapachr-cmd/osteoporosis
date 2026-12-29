"""Standalone worklist smoke using real page assets and invented API records."""
from pathlib import Path
import shutil
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).parent
ORIGIN = "http://cockpit.test"
PAGE = "/static/cockpit/patient-requests/"
SOURCE = "/clinical/reception-calls/requests"


def slot(key, time):
    return {"uid": key, "start": f"2026-12-22T{time}:00+02:00", "end": f"2026-12-22T{time}:00+02:00",
            "day": "2026-12-22", "clinic": "limassol", "reason": "Συνθετικό ραντεβού", "future": True}


def test_standalone_patient_requests(tmp_path):
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            for width in (1440, 634, 390, 320):
                exercise(browser, width, tmp_path)
        finally:
            browser.close()


def exercise(browser, width, tmp_path):
    page = browser.new_page(viewport={"width": width, "height": 900}, timezone_id="Asia/Nicosia")
    page.set_default_timeout(6000)
    errors, unexpected, mutations, chart_reads = [], [], [], []
    page.on("pageerror", lambda error: errors.append(str(error)))
    state = {"calendar_online": True, "authorized": True, "different_chart": False, "fail_save": False}
    common = {"phone": "+357 00 210 902", "logged_at": "2026-12-11T12:15:00+02:00",
              "urgent": False, "booking_confirmed": False, "repeat": 0}
    visit = {**common, "todo_id": "request-a-test-id", "name": "Συνθετική Παππά", "types": ["results", "callback"],
             "summary": "Αίτημα τηλεφωνικής επικοινωνίας", "handled": False,
             "narrative": "Έλεγχος πορίσματος <img src=x onerror=alert(1)>. Πλήρες κείμενο επικοινωνίας.",
             "original": "Αρχικό μήνυμα."}
    unknown = {**common, "todo_id": None, "name": "Άγνωστος καλών", "types": ["callback"], "urgent": True,
               "summary": "Αίτημα τηλεφωνικής επικοινωνίας", "handled": None}
    first, second = slot("slot-a", "09:40"), slot("slot-b", "11:20")
    second["end"] = "2026-12-22T11:30:00+02:00"
    first["end"] = "2026-12-22T10:00:00+02:00"
    check = {"todo_id": "schedule-check-test-id", "name": visit["name"], "day": first["day"],
             "bookings": [first, second], "handled": False}

    def handle(route):
        path = urlsplit(route.request.url).path
        if route.request.url.startswith(ORIGIN) and path.startswith("/static/"):
            file = ROOT / path.lstrip("/")
            return route.fulfill(path=file / "index.html" if path.endswith("/") else file)
        if path == "/clinical/staff-session":
            return route.fulfill(json={"staff_role": "clinician"})
        if path == SOURCE:
            return route.fulfill(status=401) if not state["authorized"] else route.fulfill(json={
                "source": "reception_requests", "coverage": "ambiguous_identity", "requests": [visit, unknown]})
        if path == SOURCE + "/context":
            return route.fulfill(status=503) if not state["calendar_online"] else route.fulfill(json={
                "checks": [check], "possible_groups": [{"name": visit["name"], "day": first["day"], "count": 2}], "fetched_at": "2026-12-11T09:00:00Z",
                "matches": {visit["todo_id"]: {"bookings": [first, second], "possible": False}}})
        if path == "/clinical/calendar/visit-brief/chart-read":
            body = route.request.post_data_json
            chart_reads.append(body)
            booking = {f"cal.com:{item['uid']}": item for item in (first, second)}[body["booking_uid"]]
            patient_id = "other-test" if booking == second and state["different_chart"] else "patient-test-id"
            return route.fulfill(json={"mode": "chart_linked", "patient_id": patient_id,
                "booking": {"booking_uid": body["booking_uid"], "start_at": booking["start"]},
                "latest_visit": {"date": "2026-12-01", "decisions": [{"text": "Καταγεγραμμένο πλάνο δοκιμής",
                    "certainty": "uncertain", "verification": "source_stated", "source_roles": ["heidi_today"]}]}})
        if path in [SOURCE + "/handled", SOURCE + "/context/handled"]:
            body = route.request.post_data_json
            mutations.append((path, body))
            row = check if path.endswith("/context/handled") else visit
            assert row["todo_id"] == body["todo_id"]
            if state["fail_save"]:
                return route.fulfill(status=503)
            row["handled"] = body["handled"]
            return route.fulfill(json=body)
        unexpected.append(route.request.url)
        return route.abort()

    page.route("**/*", handle)
    page.goto(ORIGIN + PAGE)
    expect(page.locator("main h1")).to_have_text("Αιτήματα ασθενών")
    expect(page.locator(".section-head h2").first).to_contain_text("Χρειάζεται προσοχή")
    def count(key, value):
        expect(page.locator(f'#categories [data-category="{key}"] .category-count')).to_have_text(value)
        expect(page.locator(f'#mobileCategory option[value="{key}"]')).to_contain_text("· " + value)
    count("all", "–")
    count("results", "1")
    count("callback", "–")
    count("appointment", "1")
    count("referral", "0")
    expect(page.locator("dialog:not(.cx-picker)")).to_have_count(0)
    expect(page.locator("dialog[open]")).to_have_count(0)
    if width <= 570:
        page.locator("#ceGlobalShortcuts").click()
    page.locator("#cxTools").click()
    expect(page.locator("dialog.cx-picker a")).to_have_count(6)
    page.keyboard.press("Escape")
    if page.locator("#ceGlobalShortcutsPanel").is_visible():
        page.keyboard.press("Escape")
    if width >= 1000:
        expect(page.locator(".cx-rail a[href='/static/cockpit/?view=day']").first).to_be_visible()
        expect(page.locator(".cx-rail [aria-current=page]")).to_contain_text("Αιτήματα")
    else:
        expect(page.locator("#ceGlobalShortcuts")).to_be_visible()
    page.screenshot(path=tmp_path/f"requests-{width}.png")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    expect(page.locator("#list img")).to_have_count(0)
    expect(page.locator("#list")).not_to_contain_text("request-a-test-id")

    schedule = page.locator("article").filter(has_text="Πολλαπλές κρατήσεις την ίδια ημέρα")
    expect(schedule.locator(".grid-row")).to_be_hidden()
    schedule.locator(".cx-request-head").click()
    schedule.get_by_role("button", name="Σύγκριση ωρών").click()
    expect(schedule.locator(".pane")).to_contain_text("11:20")
    expect(schedule.locator(".pane a").first).to_have_attribute("target", "_blank")
    message = page.locator("article").filter(has_text="Έλεγχος πορίσματος")
    expect(message.locator(".request > .topic")).to_have_text("Έλεγχος πορίσματος <img src=x onerror=alert(1)>.")
    message.locator(".cx-request-head").click()
    message.get_by_role("button", name="Σύνοψη κλήσης").click()
    expect(message.locator(".pane")).to_contain_text("Αρχικό μήνυμα.")
    assert chart_reads == []

    message.get_by_role("button", name="Πλάνο").click()
    expect(message.locator(".pane")).to_contain_text("Καταγεγραμμένο πλάνο δοκιμής")
    expect(message.locator(".pane li small")).to_have_text("Αβέβαιο · Καταγραφή από πηγή · Πηγή · Heidi")
    chart = message.locator(".pane").get_by_role("link", name="Φάκελος", exact=False)
    expect(chart).to_have_attribute("href", "/static/cockpit/?booking=cal.com%3Aslot-a&booking_date=2026-12-22")
    assert len(chart_reads) == 2 and all(r["target_date"] == first["day"] for r in chart_reads)
    state["different_chart"] = True
    message.get_by_role("button", name="Πλάνο").click()
    message.get_by_role("button", name="Πλάνο").click()
    expect(message.locator(".pane")).to_contain_text("Δεν επιβεβαιώθηκε ενιαία σύνδεση")
    expect(chart).to_have_count(0)

    page.get_by_role("searchbox").fill("ΠΑΠΠΑ")
    expect(page.locator("article")).to_have_count(2)
    count("all", "2")
    count("results", "1")
    count("callback", "1")
    count("appointment", "1")
    if width <= 620:
        page.locator("#mobileCategory").select_option("results")
    else:
        page.locator("#categories").get_by_role("button", name="Αποτελέσματα").click()
    expect(page.locator("article")).to_have_count(1)
    count("all", "2")
    count("appointment", "1")
    state["fail_save"] = True
    message.get_by_role("checkbox").click()
    expect(page.locator("#notice")).to_contain_text("Η αλλαγή δεν επιβεβαιώθηκε")
    expect(message.get_by_role("checkbox")).not_to_be_checked()
    state["fail_save"] = False
    message.get_by_role("checkbox").click()
    expect(message).to_have_count(0)
    count("all", "1")
    count("results", "0")
    count("callback", "0")
    assert mutations[-1] == (SOURCE + "/handled", {"todo_id": visit["todo_id"], "handled": True})
    page.get_by_role("button", name="Αναίρεση", exact=True).click()
    expect(message).to_have_count(1)
    count("all", "2")
    count("results", "1")
    count("callback", "1")
    assert mutations[-1][1]["handled"] is False
    page.get_by_role("searchbox").clear()
    if width <= 620:
        page.locator("#mobileCategory").select_option("all")
    else:
        page.locator("#categories").get_by_role("button", name="Όλα").click()
    schedule.get_by_role("checkbox").click()
    expect(schedule).to_have_count(0)
    assert mutations[-1] == (SOURCE + "/context/handled", {"todo_id": check["todo_id"], "handled": True})
    page.locator("#views").get_by_role("button", name="Διεκπεραιωμένα").click()
    expect(schedule).to_have_count(1)
    count("all", "–")
    count("callback", "–")
    count("appointment", "1")
    count("results", "0")
    page.locator("#views").get_by_role("button", name="Για ταυτοποίηση").click()
    expect(page.locator("article")).to_have_count(1)
    expect(page.locator("article")).to_contain_text("Άγνωστος καλών")
    count("all", "–")
    count("callback", "–")
    count("appointment", "1")
    expect(page.locator("article").get_by_role("button", name="Πλάνο")).to_have_count(0)
    page.locator("#views").get_by_role("button", name="Χρειάζεται προσοχή").click()
    count("all", "–")
    count("callback", "–")
    expect(page.locator("article")).to_contain_text("Άγνωστος καλών")
    unknown["urgent"] = False
    visit["delivery_issue"] = True
    page.locator("#refresh").click()
    count("all", "1")
    count("callback", "1")
    count("results", "1")
    expect(page.locator("article")).to_contain_text("Συνθετική Παππά")
    page.locator("#views").get_by_role("button", name="Για ταυτοποίηση").click()

    state["calendar_online"] = False
    page.locator("#refresh").click()
    expect(page.locator("#calendar-status")).to_have_text("Το ημερολόγιο δεν απάντησε")
    count("all", "–")
    count("callback", "–")
    expect(page.locator("article")).to_have_count(1)
    state["authorized"] = False
    page.locator("#refresh").click()
    expect(page.locator("#source-status")).to_contain_text("Απαιτείται σύνδεση")
    count("all", "–")
    expect(page.locator("article")).to_have_count(0)
    assert not errors and not unexpected, (errors, unexpected)
    page.close()
