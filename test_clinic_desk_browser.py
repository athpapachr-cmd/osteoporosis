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
            for width in (1440, 390):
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
    request = dict(todo_id="req-1", name="Δείγμα κλήσης", summary="Νέο ραντεβού", types=["appointment"],
                   logged_at=DAY+"T08:00:00Z", phone="+357 00 000000", handled=False, urgent=False, repeat=0)
    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(BASE+"/"):
            errors.append("unexpected external traffic")
            return route.abort()
        if path.startswith("/static/"):
            file = Path(path[1:])
            return route.fulfill(path=file/"index.html" if path.endswith("/") else file)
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
        if path.endswith("/patients"):
            return reply([dict(patient_id="sample", demographics=dict(full_name="Συνθετικό δείγμα"))])
        if path.endswith("/sample/pending"):
            return reply(pending)
        if path.endswith("/patients-v2"):
            return reply([dict(id="sample", name="Συνθετικό", tasks=[
                dict(personal=True, owner="Γραμματεία", text="Ζητήθηκε επανεξέταση"),
                dict(personal=False, owner="Γραμματεία", text="Άλλη υποχρέωση"),
                dict(personal=True, owner="Κέντρο", text="Άλλος παραλήπτης")])])
        if path.endswith("/clinical-updates"):
            return reply(dict(items=pending))
        if path.endswith("/reception-calls/requests"):
            return reply(dict(source="reception_requests", requests=[request, dict(request, name="Ασαφής", handled=None, todo_id=None)]))
        if path.endswith("/requests/context"):
            return reply(dict(coverage_start=DAY, coverage_end="2027-01-01", fetched_at=DAY+"T08:15:00Z",
                              checks=[], matches={}, possible_groups=[]))
        if path.endswith("/agenda"):
            return reply([])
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
    page.locator("#cd-jobs").get_by_text("Αύριο 3").click()
    expect(page.locator("#cd-jobs")).to_contain_text("Μαγνητική")
    capture("day")
    page.locator(".cd-attention").get_by_text("Άνοιγμα email").click()
    expect(page.locator(".desk-notice")).to_contain_text("δεν επιβεβαιώνει")
    page.locator(".doctor-icloud-linking input").fill("Συνθετικό")
    page.get_by_text("Βρες υπάρχουσα εκκρεμότητα").click()
    page.get_by_text("Δες εκκρεμότητες").click()
    expect(page.locator(".doctor-icloud-candidates")).to_contain_text("Μαγνητική")
    assert any("/sample/pending?signed_only=true" in url for url in reads)
    page.locator("#doctorIcloudInboxReload").click()
    page.locator("#deskMailTypes").get_by_text("ΓεΣΥ").click()
    expect(page.locator("#doctorIcloudInboxRows .clinical-inbox-row")).to_have_count(1)
    page.locator("#doctorIcloudInboxRows .clinical-inbox-row").click()
    expect(page.locator(".desk-notice")).to_be_visible()
    capture("mail")
    goto("?view=obligations")
    page.locator("#deskTaskTypes").get_by_text("MRI").click()
    expect(page.locator(".doctor-obligation-row")).to_have_count(1)
    expect(page.locator(".doctor-obligation-row")).to_contain_text("Παραλήφθηκε")
    capture("tasks")
    goto("?view=secretary")
    expect(page.locator(".desk-handoff")).to_have_count(1)
    expect(page.locator(".desk-handoff")).to_contain_text("Ζητήθηκε επανεξέταση")
    expect(page.locator(".desk-request button.cd-main")).to_be_enabled()
    capture("secretary")
    if width == 1440:
        for w in (1024, 1252, 1440):
            page.set_viewport_size({"width":w, "height":960})
            assert page.evaluate("""() => [...document.querySelectorAll('.ce-global-actions > :not([hidden])')]
                .filter(x=>x.offsetWidth && getComputedStyle(x).position!=='absolute')
                .every(x=>x.scrollWidth<=x.clientWidth+1)"""), w
    page.locator(".desk-request").get_by_text("Διαχείριση").click()
    panel=page.locator("dialog[open] .desk-lookup")
    panel.locator("summary").click()
    panel.locator("input").fill("Συνθετικό")
    panel.get_by_text("Βρες υπάρχουσα εκκρεμότητα").click()
    panel.get_by_text("Δες εκκρεμότητες").click()
    expect(panel).to_contain_text("Μαγνητική")
    expect(panel).to_contain_text("Αναμονή αποτελέσματος")
    page.locator("dialog[open]").get_by_text("Κλείσιμο", exact=True).click()
    page.locator(".desk-queue").get_by_text("Εισερχόμενα αιτήματα", exact=False).click()
    expect(page.locator(".desk-queue")).to_contain_text("Ασαφής")
    expect(page.locator(".desk-request button.cd-main")).to_have_count(0)
    page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
    expect(page.locator("#doctorAttentionList")).not_to_contain_text("Δείγμα κλήσης")
    expect(page.locator("#doctorAttentionList")).not_to_contain_text("Ζητήθηκε επανεξέταση")
    assert not errors and not writes, (errors, writes)
    page.close()
