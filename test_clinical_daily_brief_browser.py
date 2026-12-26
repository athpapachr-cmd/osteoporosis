"""Production assets, real preparation endpoints, isolated synthetic data only."""
import shutil
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from test_clinical_daily_brief import daily, fixture, setup, prep_storage, link, brief, vault, PATH

BASE = "https://day.test"


def test_evening_to_morning(daily, monkeypatch):
    call, c, engine, patient, state = daily
    from test_cockpit_synthetic_161 import KEY
    monkeypatch.delenv("COCKPIT_STAFF_AUTH_ENABLED")
    assert c.post("/clinical/login", json={"key":KEY}).status_code == 200
    link(c, state)
    errors, writes = [], []

    def handle(route):
        req = route.request
        path = urlsplit(req.url).path
        if not req.url.startswith(BASE + "/"):
            return route.abort()
        if path.startswith("/static/"):
            file = Path(path[1:])
            return route.fulfill(path=file / "index.html" if path.endswith("/") else file)
        if path.startswith(PATH+"daily"):
            response = c.post(path, json=req.post_data_json)
            if path.endswith("save"):
                writes.append(response.status_code)
            return route.fulfill(status=response.status_code, json=response.json())
        if path == "/clinical/calendar/agenda":
            return route.fulfill(json=[])
        return route.fulfill(json=dict(authenticated=True, staff_role=None, applications=[], cases=[],
                                       has_more=False, items=[], appointments=[], total=0, upcoming=[], requests=[]))

    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            page = browser.new_page(viewport={"width":1268,"height":810}, timezone_id="Asia/Nicosia")
            page.set_default_timeout(6000)
            page.route("**/*", handle)
            page.on("pageerror", lambda e: errors.append(str(e)))
            loc = page.locator
            page.goto(BASE+"/static/cockpit/?view=day")
            expect(loc(".cd-attention")).to_be_hidden()
            expect(loc("#cd-jobs")).to_be_visible()
            loc(".db-ribbon").click()
            loc(".db-sheet").get_by_text("Αύριο", exact=True).click()
            loc(".db-row").click()
            expect(loc(".db-detail")).to_contain_text("Τι συμφωνήθηκε")
            loc(".db-form textarea").first.fill("Δοκιμή ελέγχου")
            draft = loc(".db-form textarea").first
            editor = draft.element_handle()
            nav = loc("#ceGlobalNav")
            for width in (1268, 634, 390):
                page.set_viewport_size({"width":width,"height":810})
                toggle = nav.locator(".ce-fold")
                initial = toggle.get_attribute("aria-expanded")
                for state_value in ("false" if initial == "true" else "true", initial):
                    toggle.click()
                    expect(toggle).to_have_attribute("aria-expanded",state_value)
                    expect(nav.locator(".ce-links [aria-current]")).to_have_text("Daily Briefing")
                    assert nav.evaluate("el=>el.getBoundingClientRect().bottom<=document.querySelector('main').getBoundingClientRect().top")
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth+1")
                    assert editor.evaluate("el=>el.isConnected")
                    expect(draft).to_have_value("Δοκιμή ελέγχου")
                    assert not writes
                for panel in (".db-peach",".db-sage"):
                    button = loc(panel+" .ce-fold")
                    button.click()
                    expect(button).to_have_attribute("aria-expanded","false")
                    expect(draft).to_have_value("Δοκιμή ελέγχου")
                    button.click()
                    assert editor.evaluate("el=>el.isConnected")
                assert not writes
            page.once("dialog",lambda dialog:dialog.dismiss())
            loc(".db-sheet").get_by_role("button",name="Κλείσιμο ημέρας").click()
            expect(loc(".db-form textarea").first).to_have_value("Δοκιμή ελέγχου")
            expect(loc(".db-primary")).to_be_disabled()
            for item in loc(".db-form input").all():
                item.check()
            loc(".db-primary").click()
            expect(loc(".db-ready")).to_be_visible()
            assert writes == [200]
            future = brief._utcnow() + timedelta(days=1)
            monkeypatch.setattr(brief, "_utcnow", lambda: future)
            monkeypatch.setattr(vault, "_now", lambda db: future.replace(tzinfo=None))
            state["source"] = state["source"].model_copy(update={"reason":"Αλλαγή σκοπού"})
            page.clock.set_fixed_time(future)
            page.reload()
            expect(loc(".cd-attention")).to_be_hidden()
            expect(loc("#cd-jobs")).to_be_visible()
            loc(".db-ribbon").click()
            loc(".db-changed").click()
            expect(loc(".db-form textarea").first).to_have_value("Δοκιμή ελέγχου")
            expect(loc(".db-primary")).to_be_disabled()
            for width in (1268, 634, 390):
                page.set_viewport_size({"width":width,"height":810})
                assert loc(".db-sheet").evaluate("(e)=>e.scrollWidth<=e.clientWidth+1")
                assert loc(".db-grid").evaluate("(e)=>getComputedStyle(e).gridTemplateColumns.split(' ').length") == (2 if width>940 else 1)
            loc(".db-form input").last.check()
            loc(".db-primary").click()
            expect(loc(".db-ready")).to_be_visible()
            page.evaluate("window.dispatchEvent(new Event('clinical:unauthenticated'))")
            expect(loc(".db-sheet")).to_be_empty()
            assert writes == [200, 200] and not errors
        finally:
            browser.close()
