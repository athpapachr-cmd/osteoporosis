"""B2. Production routes, synthetic Cal/Google provider facts. No clinical writes."""
import json
from datetime import datetime, date, timezone
from pathlib import Path
from urllib.parse import urlsplit
import shutil
import pytest
import clinical_hours as hours
from test_clinical_daily_brief import daily, fixture, setup, prep_storage, link, brief, vault

URL = "/clinical/calendar/clinic-hours?anchor=2026-12-28"


def example():
    return json.loads(Path("cockpit/B2_EXAMPLE.json").read_text())


def test_cal_only():
    data = example()
    def read():
        return hours.project(data, date(2026,12,28), datetime(2026,12,28,7,tzinfo=timezone.utc))
    first = read()
    assert len(first["absences"]) == 1
    assert first["clinics"]["limassol"]["returns"] == ["2027-01-08T09:00:00+02:00"]
    assert first["clinics"]["evrychou"]["returns"] == ["2027-01-07T10:00:00+02:00"]
    data["google_info"] = None
    assert read()["clinics"] == first["clinics"]
    data["cal_absences"]["intervals"][0][1] = "2027-01-07T11:00:00+02:00"
    assert read()["clinics"]["evrychou"]["returns"] == ["2027-01-07T11:00:00+02:00"]
    data["clinics"]["evrychou"]["ordinary"]["coverage"] = "unknown"
    assert read()["clinics"]["evrychou"]["returns"] is None
    data["cal_absences"]["coverage"] = "unknown"
    assert read()["clinics"]["limassol"]["returns"] is None
    data["zone"] = "UTC"
    with pytest.raises(ValueError):
        read()


def test_hours_access(daily,monkeypatch):
    _, c, *_ = daily
    body=example()
    calls=[]
    async def read(day):
        calls.append(day)
        return body
    monkeypatch.setattr(hours,"fetch_hours",read)
    assert c.get(URL).status_code==503
    body["observed_at"]=datetime.now(timezone.utc).isoformat()
    body["notes"]="omit"
    r=c.get(URL)
    assert r.status_code==200 and "no-store" in r.headers["cache-control"]
    assert "omit" not in r.text
    assert c.get(URL+"&anchor=2026-12-28").status_code==422
    c.post("/clinical/login",json={"key":"SECRETARY_KEY"*5})
    assert c.get(URL).status_code in (401,403)
    assert len(calls)==2


def test_browser(daily,monkeypatch,tmp_path):
    from playwright.sync_api import sync_playwright,expect
    _,c,*_ = daily
    origin="https://hours.test"
    async def read(day):
        result=example()
        result["observed_at"]=datetime.now(timezone.utc).isoformat()
        return result
    monkeypatch.setattr(hours,"fetch_hours",read)
    def handle(route):
        req=route.request
        url=urlsplit(req.url)
        path=url.path
        if not req.url.startswith(origin+"/"):
            return route.abort()
        if path.startswith("/static/"):
            file=Path(path[1:])
            return route.fulfill(path=file/"index.html" if path.endswith("/") else file)
        if path=="/clinical/calendar/clinic-hours":
            reply=c.get(path+"?"+url.query)
            return route.fulfill(status=reply.status_code,json=reply.json())
        if path=="/clinical/calendar/agenda":
            return route.fulfill(json=[dict(start_at="2026-12-29T08:00:00Z",end_at="2026-12-29T08:20:00Z",
                    patient_display_name="Δοκιμή",reason="Επανέλεγχος",clinic="limassol",category="other",id=3)])
        if path.endswith("/visit-brief/daily"):
            return route.fulfill(json=dict(rows=[],day="2026-12-28"))
        return route.fulfill(json=dict(authenticated=True,staff_role=None,applications=[],cases=[],
                    has_more=False,items=[],appointments=[],total=0,upcoming=[],requests=[]))

    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path=shutil.which("google-chrome") or shutil.which("chromium"))
        try:
            for width in (1268,634):
                page=browser.new_page(viewport={"width":width,"height":745},timezone_id="Asia/Nicosia")
                page.clock.set_fixed_time(datetime(2026,12,28,7,tzinfo=timezone.utc))
                page.set_default_timeout(3500)
                page.route("**/*",handle)
                errors=[]
                page.on("pageerror",lambda e: errors.append(str(e)))
                page.goto(origin+"/static/cockpit/?view=day")
                for name in ("day","brief","calendar"):
                    if name=="brief":
                        page.locator(".db-ribbon").click()
                    if name=="calendar":
                        page.goto(origin+"/static/clinical-calendar/")
                    page.locator(".ch-toggle:visible").click()
                    expect(page.locator(".ch-content:visible")).to_contain_text("09:00")
                    expect(page.locator(".ch-content:visible a").last).to_have_attribute("href","/static/clinical-calendar/?hours=2027-01-07")
                    if name=="calendar":
                        expect(page.locator(".ch-issue")).to_be_visible()
                    assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
                    page.screenshot(path=tmp_path/f"{name}-{width}.png")
                page.locator(".ch-content summary").first.click()
                expect(page.locator(".ch-content details").first).to_contain_text("10:00–14:00")
                page.locator(".ch-content summary").first.click()
                page.locator("#nextWeek").click()
                expect(page.locator(".ch-content")).to_be_hidden()
                assert page.locator(".ch-issue").count()==0
                page.evaluate('window.dispatchEvent(new Event("clinical:unauthenticated"))')
                assert page.locator(".ch-card").count()==0
                assert not errors,errors
                page.close()
        finally:
            browser.close()
