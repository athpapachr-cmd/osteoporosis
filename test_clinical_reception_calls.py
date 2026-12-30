"""Offline tests of the scoped Reception call projection and explicit handling."""
from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest

import clinical_reception_calls as calls


def test_requests_use_same_scoped_key_and_verify_id_and_desired_state(client, monkeypatch):
    actual_client = httpx.AsyncClient
    endpoint = "/clinical/reception-calls/requests"
    receipt = {"todo_id": "td_synthetic", "handled": False}

    def upstream(request):
        assert request.headers["X-Cockpit-Calls-Key"] == "local-test-reception-key"
        assert request.url.host == "ortho-reception-backend-v2.onrender.com"
        assert request.url.path == "/private/cockpit/reception-requests/handled"
        return httpx.Response(200, json=receipt)

    monkeypatch.setattr(calls.httpx, "AsyncClient", lambda **kwargs:
                        actual_client(transport=httpx.MockTransport(upstream), **kwargs))
    action = {"todo_id": "td_synthetic", "handled": False}
    assert client.post(endpoint + "/handled", json=action).status_code == 401
    key = {"X-Clinical-Key": "local-test-clinical-key"}
    assert client.post(endpoint + "/handled", headers=key, json=action).json() == action
    receipt["todo_id"] = "td_different"
    assert client.post(endpoint + "/handled", headers=key, json=action).status_code == 503


def source_snapshot(rows, *, count=None, coverage="available_call_log_max_200"):
    source_rows = [{**row, "handled": row.get("handled", False),
                    "todo_id": row.get("todo_id", "td_" + row["call_id"] if row.get("call_id") else None)}
                   for row in rows]
    return {"calls": source_rows, "total": len(source_rows),
            "unhandled_count": len(source_rows) if count is None and coverage != "ambiguous_call_identity" else count,
            "coverage": coverage}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("CLINICAL_DATA_KEY", "local-test-clinical-key")
    monkeypatch.setenv("RECEPTION_CALLS_READ_ENABLED", "1")
    monkeypatch.setenv("RECEPTION_CALLS_SOURCE_KEY", "local-test-reception-key")
    app = FastAPI()
    app.include_router(calls.build_reception_calls_router())
    return TestClient(app)


def test_requires_existing_clinical_key(client):
    assert client.get("/clinical/reception-calls/peek").status_code == 401
    assert client.get("/clinical/reception-calls/peek", headers={"X-Clinical-Key": "wrong"}).status_code == 401


def test_default_off_and_missing_source_503(client, monkeypatch):
    monkeypatch.delenv("RECEPTION_CALLS_READ_ENABLED")
    response = client.get("/clinical/reception-calls/peek", headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 503
    monkeypatch.setenv("RECEPTION_CALLS_READ_ENABLED", "1")
    monkeypatch.delenv("RECEPTION_CALLS_SOURCE_KEY")
    assert client.get("/clinical/reception-calls/peek",
                      headers={"X-Clinical-Key": "local-test-clinical-key"}).status_code == 503


def test_source_mapping_minimizes_response_and_uses_real_coverage(client, monkeypatch):
    async def fake_source(key):
        assert key == "local-test-reception-key"
        return source_snapshot([
            {"call_id": "RM-old", "logged_at": "2026-10-24T09:00:00+03:00",
             "first_name": "Δοκιμαστικός", "last_name": "Καλών",
             "call_narrative_status": "complete", "call_narrative": "Παλαιότερη δοκιμαστική κλήση",
             "transcript": "MUST-NOT-LEAK"},
            {"call_id": "RM-new", "logged_at": "2026-10-25T07:00:00+02:00",
             "first_name": "Δοκιμή", "last_name": "Ασθενής",
             "phone": "0000000000", "type": "message", "caller_wants_callback": True,
             "call_narrative_status": "complete", "call_narrative": "Ζήτησε τηλεφώνημα",
             "runtime_observability": {"secret": "MUST-NOT-LEAK"}},
        ])
    monkeypatch.setattr(calls, "_fetch_calls", fake_source)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "private, no-store"
    assert response.json()["is_unread_count"] is False
    assert response.json()["unhandled_count"] == 2
    assert response.json()["coverage"] == "available_call_log_max_200"
    rows = response.json()["calls"]
    assert [row["call_id"] for row in rows] == ["RM-new", "RM-old"]
    assert rows[0]["summary"] == "Ζήτησε τηλεφώνημα"
    assert "requires_action" not in rows[0]
    assert rows[0]["kind"] == "message"
    assert "MUST-NOT-LEAK" not in response.text
    assert "transcript" not in response.text


def test_invalid_source_does_not_silently_become_empty(client, monkeypatch):
    async def invalid(_): return {"not_calls": []}
    monkeypatch.setattr(calls, "_fetch_calls", invalid)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 503


def test_pending_narrative_is_not_reported_as_finished(client, monkeypatch):
    async def source(_):
        return source_snapshot([{
            "call_id": "RM-123", "logged_at": "2026-10-25T07:00:00+02:00",
            "call_narrative_status": "pending", "call_narrative": "NOT-YET-VALID",
            "display_message": "Έγινε κλήση", "type": "information",
        }])
    monkeypatch.setattr(calls, "_fetch_calls", source)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 200
    row = response.json()["calls"][0]
    assert row["summary_pending"] is True
    assert row["summary"] == "Έγινε κλήση"
    assert "NOT-YET-VALID" not in response.text


def test_real_call_without_call_id_stays_visible_with_null_identity(client, monkeypatch):
    """Reception records can lack a usable call ID; do not omit actual calls."""
    async def source(_):
        return source_snapshot([
            {"call_id": "", "logged_at": "2026-10-25T08:00:00+02:00",
             "caller_name": "Χωρίς αναγνωριστικό", "phone": "0000000001",
             "display_message": "Πραγματική συνθετική κλήση"},
            {"logged_at": "2026-10-25T09:00:00+02:00",
             "first_name": "Δεύτερη", "last_name": "Κλήση",
             "type": "message", "message_clean": "Απλό μήνυμα"},
            {"call_id": "RM-older", "logged_at": "2026-10-25T07:00:00+02:00",
             "display_message": "Παλαιότερη κλήση"},
        ])
    monkeypatch.setattr(calls, "_fetch_calls", source)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 200
    rows = response.json()["calls"]
    assert len(rows) == 3
    assert [r["call_id"] for r in rows] == [None, None, "RM-older"]
    assert rows[0]["name"] == "Δεύτερη Κλήση"
    assert rows[1]["summary"] == "Πραγματική συνθετική κλήση"
    assert all("requires_action" not in r for r in rows)
    assert "0000000001" in response.text


def test_message_or_callback_uses_only_real_handled_state(client, monkeypatch):
    """The call type never overrides the Reception ledger."""
    async def source(_):
        return source_snapshot([{
            "call_id": "RM-already-handled",
            "logged_at": "2026-10-25T09:00:00+02:00",
            "type": "message", "is_urgent": True,
            "caller_wants_callback": True,
            "native_message_operation_id": "synthetic-operation",
            "handled": True,
            "display_message": "Η κατάσταση διεκπεραίωσης δεν είναι γνωστή.",
        }], count=0)
    monkeypatch.setattr(calls, "_fetch_calls", source)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 200
    row = response.json()["calls"][0]
    assert row["kind"] == "message"
    assert row["handled"] is True
    assert response.json()["unhandled_count"] == 0
    assert "requires_action" not in row
    assert "is_urgent" not in row
    assert "native_message_operation_id" not in row


def test_anonymous_rows_still_obey_four_call_cap(client, monkeypatch):
    async def source(_):
        return source_snapshot([{
            "logged_at": f"2026-10-25T{hour:02d}:00:00+02:00",
            "display_message": f"Κλήση {hour}",
        } for hour in range(5, 11)])
    monkeypatch.setattr(calls, "_fetch_calls", source)
    response = client.get("/clinical/reception-calls/peek",
                          headers={"X-Clinical-Key": "local-test-clinical-key"})
    assert response.status_code == 200
    rows = response.json()["calls"]
    assert len(rows) == 4
    assert response.json()["unhandled_count"] == 6
    assert [r["summary"] for r in rows] == ["Κλήση 10", "Κλήση 9", "Κλήση 8", "Κλήση 7"]
    assert all(r["call_id"] is None for r in rows)


def test_ambiguous_source_hides_count_and_completion_identity(client, monkeypatch):
    async def source(_):
        return source_snapshot([{
            "logged_at": "2026-10-25T09:00:00+02:00", "phone": "0000000001",
            "display_message": "Συνθετική ασαφής κλήση", "handled": None,
            "todo_id": None,
        }], coverage="ambiguous_call_identity")
    monkeypatch.setattr(calls, "_fetch_calls", source)
    body = client.get("/clinical/reception-calls/peek",
                      headers={"X-Clinical-Key": "local-test-clinical-key"}).json()
    assert body["unhandled_count"] is None
    assert body["calls"][0]["handled"] is None
    assert body["calls"][0]["todo_id"] is None


def test_handled_write_requires_explicit_action_and_source_confirmation(client, monkeypatch):
    sent = []
    async def set_handled(key, todo_id):
        sent.append((key, todo_id))
    monkeypatch.setattr(calls, "_set_handled", set_handled)
    assert client.post("/clinical/reception-calls/handled",
                       json={"todo_id": "td_RM-test", "handled": True}).status_code == 401
    assert client.post("/clinical/reception-calls/handled",
                       headers={"X-Clinical-Key": "local-test-clinical-key"},
                       json={"todo_id": "td_RM-test", "handled": False}).status_code == 422
    assert sent == []
    response = client.post("/clinical/reception-calls/handled",
                           headers={"X-Clinical-Key": "local-test-clinical-key"},
                           json={"todo_id": "td_RM-test", "handled": True})
    assert response.status_code == 200
    assert response.json() == {"handled": True}
    assert sent == [("local-test-reception-key", "td_RM-test")]


def test_calendar_context_is_optional_scoped_and_excludes_private_booking_fields(client, monkeypatch):
    actual_client = httpx.AsyncClient
    key = {"X-Clinical-Key": "local-test-clinical-key"}
    path = "/clinical/reception-calls/requests/context"
    slot = {"uid": "synthetic", "start": "2026-12-22T09:00:00Z", "end": "2026-12-22T09:20:00Z",
            "day": "2026-12-22", "clinic": "limassol", "reason": "Synthetic", "future": True,
            "phone": "MUST-NOT-LEAK"}
    data = {"matches": {}, "checks": [{"todo_id": "schedule_check_" + "b" * 64, "name": "Synthetic Person",
            "day": "2026-12-22", "bookings": [slot, {**slot, "uid":"second"}], "handled": False}],
            "possible_groups": [], "coverage_start": "2026-12-10", "coverage_end": "2027-01-11",
            "fetched_at": "2026-12-11T09:00:00Z"}
    def upstream(request):
        assert request.headers["X-Cockpit-Calls-Key"] == "local-test-reception-key"
        assert request.url.path.startswith("/private/cockpit/reception-requests/context")
        if request.method == "POST":
            return httpx.Response(200, json={"todo_id": data["checks"][0]["todo_id"], "handled": True})
        return httpx.Response(200, json=data)
    monkeypatch.setattr(calls.httpx, "AsyncClient", lambda **kwargs:
                        actual_client(transport=httpx.MockTransport(upstream), **kwargs))
    assert client.get(path).status_code == 401
    response = client.get(path, headers=key)
    assert response.status_code == 200 and "MUST-NOT-LEAK" not in response.text
    assert response.headers["Cache-Control"] == "private, no-store"
    action = {"todo_id": data["checks"][0]["todo_id"], "handled": True}
    assert client.post(path + "/handled", headers=key, json=action).json() == action


def test_missing_summary_counts_entire_log_and_keeps_uncertain_visible(client, monkeypatch):
    async def source(_):
        rows = [dict(call_id=f"RM-{i}", logged_at=f"2026-10-25T{10+i:02d}:00:00+02:00",
                     display_message="Υπάρχει σύνοψη", handled=False, todo_id=f"todo-{i}") for i in range(5)]
        rows += [dict(call_id="RM-missing", logged_at="2026-10-25T09:00:00+02:00",
                      handled=False, todo_id="todo-missing", call_narrative_status="no_content",
                      call_narrative="Δεν καταγράφηκε περιεχόμενο από τον καλούντα ή ουσιαστικό αίτημα στη συνομιλία."),
                 dict(call_id="RM-handled", logged_at="2026-10-25T08:00:00+02:00",
                      handled=True, todo_id="todo-handled")]
        return dict(calls=rows,total=len(rows),unhandled_count=6,coverage="available_call_log_max_200")
    monkeypatch.setattr(calls, "_fetch_calls", source)
    headers={"X-Clinical-Key":"local-test-clinical-key"}
    normal=client.get("/clinical/reception-calls/peek",headers=headers)
    assert normal.status_code==200
    assert normal.json()["missing_summary_count"]==1
    assert len(normal.json()["calls"])==4
    filtered=client.get("/clinical/reception-calls/peek?missing_only=true",headers=headers)
    assert [row["call_id"] for row in filtered.json()["calls"]]==["RM-missing"]
    assert filtered.json()["calls"][0]["summary_missing"] is True
    assert filtered.json()["calls"][0]["summary_no_content"] is True
    assert "Δεν καταγράφηκε περιεχόμενο" in filtered.json()["calls"][0]["summary"]


def test_missing_summary_ambiguous_identity_keeps_record_without_exact_count(client, monkeypatch):
    async def source(_):
        return dict(calls=[dict(call_id="", logged_at="2026-10-25T09:00:00+02:00", handled=None,
                                todo_id=None)], total=1, unhandled_count=None,
                    coverage="ambiguous_call_identity")
    monkeypatch.setattr(calls, "_fetch_calls", source)
    response = client.get("/clinical/reception-calls/peek?missing_only=true",
                          headers={"X-Clinical-Key":"local-test-clinical-key"})
    assert response.status_code == 200
    assert response.json()["missing_summary_count"] is None
    assert response.json()["calls"][0]["handled"] is None


def test_summary_review_uses_exact_existing_sources_without_creating_requests(client, monkeypatch):
    actual_client=httpx.AsyncClient
    def row(call_id, text, **extra):
        return dict(call_id=call_id,logged_at="2026-12-29T10:00:00+02:00",
            first_name="Συνθετικό",call_narrative_status="complete",call_narrative=text,
            handled=False,todo_id="td_"+call_id,**extra)
    long_id="RM-"+"a"*130
    rows=[dict(row("missing-1","Η κράτηση δεν ολοκληρώθηκε και εκκρεμεί."),
               first_name="", phone="+357 00 000000"),
          row(long_id,"Συνθετικό ιστορικό. "+"α"*800+" Η υπόθεση παραμένει εκκρεμής."),
          row("known-open","Παραμένει εκκρεμής η επιβεβαίωση."),
          row("known-done","Η υπόθεση παραμένει εκκρεμής."),
          dict(row("handled","Η υπόθεση παραμένει εκκρεμής."),handled=True),
          row("negative","Δεν υπάρχουν περαιτέρω εκκρεμότητες."),
          row("negative-list","Δεν υπάρχουν αιτήματα και εκκρεμότητες."),
          row("no-action","Η επίσκεψη ολοκληρώθηκε χωρίς εκκρεμότητες."),
          dict(row("not-ready","Η υπόθεση παραμένει εκκρεμής."),call_narrative_status="pending"),
          row("normal","Ο ασθενής ενημερώθηκε.")]
    seen=[]
    def request(todo,handled):
        return dict(todo_id=todo,name="Συνθετικό",phone="",logged_at="2026-12-29T10:00:00+02:00",
                    summary="Συνθετικό",types=["message"],urgent=False,booking_confirmed=False,handled=handled)
    requests=[request("td_known-open",False),request("td_known-done",True),request("td_handled",False)]
    def upstream(req):
        seen.append((req.method,req.url.path))
        assert req.headers["X-Cockpit-Calls-Key"]=="local-test-reception-key"
        if req.url.path.endswith("/reception-calls"):
            return httpx.Response(200,json=source_snapshot(rows,count=sum(not row['handled'] for row in rows)))
        if req.url.path.endswith("/reception-requests"):
            return httpx.Response(200,json=dict(source="reception_requests",coverage="known_reception_requests",
                unhandled_count=sum(not row['handled'] for row in requests),
                actionable_count=sum(not row['handled'] for row in requests),uncertain_count=0,requests=requests))
        raise AssertionError("Unexpected source call")
    monkeypatch.setattr(calls.httpx,"AsyncClient",lambda **kwargs:actual_client(transport=httpx.MockTransport(upstream),**kwargs))
    path="/clinical/reception-calls/summary-review"
    assert client.get(path).status_code==401
    result=client.get(path,headers={"X-Clinical-Key":"local-test-clinical-key"})
    assert result.status_code==200
    assert result.headers["cache-control"]=="private, no-store"
    body=result.json()
    assert body["coverage"]=="available" and len(body["items"])==2
    assert [x["name"] for x in body["items"]] == ["Άγνωστος καλών · +357 00 000000", "Συνθετικό"]
    assert all("εκκρεμ" in x["excerpt"] for x in body["items"])
    assert all(set(x)=={"name","logged_at","excerpt","call_handled"} for x in body["items"])
    assert not any(x["call_handled"] for x in body["items"])
    assert "missing-1" not in result.text and long_id not in result.text
    assert [v[0] for v in seen]==["GET","GET","GET"]
    assert [v[1].rsplit('/',1)[-1] for v in seen]==["reception-requests","reception-calls","reception-requests"]
    # Handling the call does not hide an independently open Reception request.
    queue=client.get('/clinical/reception-calls/requests',headers={"X-Clinical-Key":"local-test-clinical-key"})
    assert any(r['todo_id']=='td_handled' and r['handled'] is False for r in queue.json()['requests'])
    # Reopening the same call makes its provisional indication eligible again.
    requests.pop()
    rows[4]["handled"]=False
    reopened=client.get(path,headers={"X-Clinical-Key":"local-test-clinical-key"})
    assert reopened.status_code==200 and len(reopened.json()["items"])==3
    assert all(v[0]=="GET" for v in seen)


def test_summary_review_fails_closed_for_ambiguous_or_changing_sources(client,monkeypatch):
    rows=source_snapshot([dict(call_id="x",logged_at="2026-12-29T10:00:00+02:00",
        call_narrative_status="complete",call_narrative="Παραμένει εκκρεμής η απάντηση.")])
    async def source(_):return rows
    monkeypatch.setattr(calls,"_fetch_calls",source)
    empty=dict(source="reception_requests",coverage="known_reception_requests",requests=[])
    state=[empty,dict(empty,requests=[dict(todo_id="td_x",handled=False)])]
    async def requests(_,**kwargs):return state.pop(0)
    monkeypatch.setattr(calls,"_requests_source",requests)
    path="/clinical/reception-calls/summary-review";key={"X-Clinical-Key":"local-test-clinical-key"}
    body=client.get(path,headers=key).json()
    assert body==dict(source="call_summary_review",coverage="partial",items=[])
    state[:]=[dict(empty,coverage="ambiguous_identity"),empty]
    assert client.get(path,headers=key).json()==body
    state[:]=[empty,empty]
    rows["calls"][0]["call_id"]=""
    assert client.get(path,headers=key).json()==body
    rows["calls"][0]["call_narrative_status"]="pending"
    state[:]=[empty,empty]
    assert client.get(path,headers=key).json()==body
    rows["unhandled_count"]=0
    state[:]=[empty,empty]
    assert client.get(path,headers=key).status_code==503
    state[:]=[empty,empty]
    async def unavailable(_):raise calls.HTTPException(503,"unavailable")
    monkeypatch.setattr(calls,"_fetch_calls",unavailable)
    assert client.get(path,headers=key).status_code==503
