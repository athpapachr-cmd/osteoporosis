"""Synthetic header-only sorting; NEVER used to infer a patient identity."""
from email.message import EmailMessage
from clinical_icloud_triage_rules import suggest_category


def message(subject="", sender="patient@example.invalid", *, bulk=False):
    m = EmailMessage()
    m["From"] = sender
    m["To"] = "practice.alias@icloud.com"
    m["Subject"] = subject
    if bulk:
        m["Auto-Submitted"] = "auto-generated"
    return m


def test_radiology_sender_without_subject_is_a_clinical_hint():
    assert suggest_category(message(sender="Radiology Department <radiology@example.invalid>")) == "clinical"
    assert suggest_category(message(sender="Ακτινολογικό κέντρο <mail@example.invalid>", bulk=True)) == "clinical"


def test_generated_mri_transfer_never_becomes_generic_review():
    assert suggest_category(message(
        "Imaging MRI files delivered by WeTransfer",
        "noreply@wetransfer.com", bulk=True,
    )) == "clinical"


def test_calendar_payout_invoice_and_rent_are_administrative():
    for subj, sender in (
        ("Limassol between doctor and patient", "hello@cal.com"),
        ("Appointment scheduled", "events@example.invalid"),
        ("Payout payment received", "finance@example.invalid"),
        ("Your invoice receipt", "billing@example.invalid"),
        ("Ενοίκιο Οκτωβρίου", "sender@example.invalid"),
    ):
        assert suggest_category(message(subj, sender)) == "administrative"


def test_practice_only_sender_rules_are_private_and_reversible(monkeypatch):
    fake_person = "synthetic-private-person"
    candidate = message("Καλησπέρα", fake_person + "@example.invalid")
    assert suggest_category(candidate) == "review"
    monkeypatch.setenv("ICLOUD_TRIAGE_ADMIN_HINTS", fake_person)
    assert suggest_category(candidate) == "administrative"
    monkeypatch.delenv("ICLOUD_TRIAGE_ADMIN_HINTS")
    assert suggest_category(candidate) == "review"


def test_ambiguous_patient_mail_visible_and_bulletin_recoverable():
    assert suggest_category(message("Hello from a patient")) == "clinical"
    assert suggest_category(message("Καλημέρα")) == "review"
    assert suggest_category(message("Weekly digest", "news@example.invalid", bulk=True)) == "other"


def test_sender_and_category_do_not_overwrite_visitor_message():
    candidate = message("MRI results", "Fake Radiology <anything@example.invalid>")
    before = list(candidate.items())
    assert suggest_category(candidate) == "clinical"
    assert list(candidate.items()) == before


def test_medical_domain_cannot_accidentally_match_cal_dot_com():
    # "medical.com" ends with "cal.com" text, but is NOT a calendar
    # provider; the earlier substring classifier wrongly hid medical mail.
    assert suggest_category(message(
        "MRI radiology results", "radiology@medical.com",
    )) == "clinical"
    assert suggest_category(message(
        "Hello", "office@medical.com",
    )) == "review"
    assert suggest_category(message(
        "Booking confirmation", "hello@sub.cal.com",
    )) == "administrative"


def test_generic_receipt_stays_recoverable_but_not_clinical():
    assert suggest_category(message(
        "Your payout receipt", "payroll@example.invalid",
    )) == "administrative"
    assert suggest_category(message(
        "MRI imaging results", "clinic@example.invalid",
    )) == "clinical"


def test_worklist_exceptions_and_routine_mail():
    assert suggest_category(message("Double booking", "hello@cal.com", bulk=True)) == "review"
    assert suggest_category(message("Blood tests - telephone reminder", "hello@cal.com")) == "administrative"
    assert suggest_category(message("Warmest wishes", "company@example.invalid")) == "other"
    assert suggest_category(message("ΓεΣΥ - Ανάρτηση", bulk=True)) == "review"
    assert suggest_category(message("Νέο μήνυμα ασθενούς", bulk=True)) == "review"
    assert suggest_category(message("Files sent you via WeTransfer.zip", "noreply@wetransfer.com", bulk=True)) == "review"
    assert suggest_category(message("XRAYS", "radiology@example.invalid", bulk=True)) == "clinical"
