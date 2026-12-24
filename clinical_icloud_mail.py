"""Read-only, alias-scoped iCloud clinical mail intake.

A short-lived, per-router RAM buffer holds validated first-page header facts only. The Apple app-specific password stays server-side.
The existing Cockpit clinician cookie authorizes reads; no clinical chart,
pending task, mailbox flag, or provider write is performed.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import imaplib
import json
import logging
import os
import re
import ssl
import time
import threading
import unicodedata
from contextlib import ExitStack, contextmanager
from datetime import timezone
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from html.parser import HTMLParser

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from clinical_reception_calls import _require_clinical_key
from clinical_icloud_triage_rules import suggest_category

_HOST = "imap.mail.me.com"
_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9._+-]{0,80}@icloud\.com$", re.I)
_ITEM_RE = re.compile(r"^([1-9][0-9]{0,18})-([1-9][0-9]{0,18})$")
_MAX_CANDIDATES = 80  # Header fetches per request, not a permanent mailbox cut-off
_UID_WINDOW = 256  # IMAP server limits each SEARCH to this bounded UID interval
_MAX_WINDOWS = 8
_MAX_SEARCH_REPLY_BYTES = _UID_WINDOW * 21
_MAX_MESSAGE_BYTES = 12 * 1024 * 1024
_MAX_HEADER_BYTES = 64 * 1024
_MAX_FETCH_METADATA_BYTES = 4096  # Bounded IMAP FETCH response atoms, not header literals
_HEADER_FETCH = "(BODY.PEEK[HEADER.FIELDS (FROM TO CC SUBJECT DATE LIST-UNSUBSCRIBE PRECEDENCE AUTO-SUBMITTED)]<0.65537> RFC822.SIZE)"
_MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
_CLINICAL_TERMS = (
    "ασθεν", "ιατρ", "ορθοπ", "ακτινογραφ", "μαγνητικ", "εξετασ",
    "αποτελεσμα", "εργαστηρι", "αιματολογ", "παραπεμπτικ", "συνταγ",
    "φυσιοθεραπ", "γνωματευ", "χειρουργ", "οστεοπορωσ", "θεραπει",
    "patient", "medical", "mri", "x-ray", "xray", "scan", "ultrasound",
    "radiolog", "laborator", "blood", "referral", "results", "report",
)
_ALLOWED_ATTACHMENTS = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}


class _SourceUnavailable(Exception):
    pass


# Only fixed stage names may appear in protected HTTP responses or server logs.
_DIAGNOSTIC_CODES = frozenset({
    "CONFIG_DISABLED", "CONFIG_MISSING", "TLS_CONNECTION_FAILED",
    "IMAP_AUTH_FAILED", "INBOX_SELECT_FAILED",
    "UIDVALIDITY_OR_UIDNEXT_FAILED", "IMAP_SEARCH_FAILED",
    "IMAP_HEADER_FETCH_FAILED", "IMAP_MESSAGE_FETCH_FAILED",
    "IMAP_FLAGS_FETCH_FAILED",
    "IMAP_UNEXPECTED_FAILURE",
})
_LOG = logging.getLogger(__name__)


class _StageFailure(Exception):
    def __init__(self, code: str):
        if code not in _DIAGNOSTIC_CODES:
            raise ValueError("Unknown diagnostic stage")
        super().__init__(code)
        self.code = code


class _BadMessage(Exception):
    """A single malformed/unreadable header; preserve the remaining mailbox."""


def _settings() -> tuple[str, str, str]:
    if os.getenv("ICLOUD_CLINICAL_READ_ENABLED") != "1":
        raise _StageFailure("CONFIG_DISABLED")
    username = os.getenv("ICLOUD_CLINICAL_IMAP_USERNAME", "").strip()
    password = os.getenv("ICLOUD_CLINICAL_APP_PASSWORD", "")
    alias = os.getenv("ICLOUD_CLINICAL_ALIAS", "").strip().lower()
    if not username or not password or not _ALIAS_RE.fullmatch(alias):
        raise _StageFailure("CONFIG_MISSING")
    return username, password, alias


@contextmanager
def _session(username: str, password: str):
    """Fixed TLS IMAP and read-only EXAMINE. Never expose provider exception text."""
    try:
        mail = imaplib.IMAP4_SSL(
            _HOST, 993, ssl_context=ssl.create_default_context(), timeout=8
        )
    except Exception:
        raise _StageFailure("TLS_CONNECTION_FAILED") from None
    try:
        try:
            status, _ = mail.login(username, password)
        except Exception:
            raise _StageFailure("IMAP_AUTH_FAILED") from None
        if status != "OK":
            raise _StageFailure("IMAP_AUTH_FAILED")
        yield mail, _select_inbox(mail)
    finally:
        try:
            mail.logout()
        except Exception:
            pass


def _select_inbox(mail):
    try:
        status, _ = mail.select("INBOX", readonly=True)
    except Exception:
        raise _StageFailure("INBOX_SELECT_FAILED") from None
    if status != "OK":
        raise _StageFailure("INBOX_SELECT_FAILED")
    try:
        _, values = mail.response("UIDVALIDITY")
        raw = next((v for v in (values or []) if isinstance(v, bytes)), b"")
    except Exception:
        raise _StageFailure("UIDVALIDITY_OR_UIDNEXT_FAILED") from None
    if not raw.isdigit() or not (0 < int(raw) < 10**19):
        raise _StageFailure("UIDVALIDITY_OR_UIDNEXT_FAILED")
    return str(int(raw))


def _clean(value: str, limit: int) -> str:
    return "".join(c for c in str(value) if c.isprintable() or c in "\n\t").strip()[:limit]


def _normalized(value: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", value.casefold())
        if unicodedata.category(c) != "Mn"
    )


def _classification(message) -> str:
    # Header hints only: NOT a patient match or clinical attestation.
    return suggest_category(message)


def _to_alias(message, alias: str) -> bool:
    recipients = getaddresses(
        [str(message.get("To", "")), str(message.get("Cc", ""))]
    )
    return any(address.casefold() == alias for _, address in recipients)


# IMAP4.uid("FETCH") may return unsolicited FETCH rows for other UIDs.
# Match a literal and its own adjacent trailer before using either metadata
# or message bytes; never combine metadata from different FETCH responses.
_FETCH_START = re.compile(rb"^[1-9][0-9]{0,18}[ \t]+\(")
_FETCH_UID_NAME = re.compile(rb"(?:^|[\s(])UID(?=[\s)]|$)", re.I)
_FETCH_UID_VALUE = re.compile(rb"(?:^|[\s(])UID[ \t]+([1-9][0-9]{0,18})(?=[\s)]|$)", re.I)
_FETCH_SIZE_NAME = re.compile(rb"(?:^|[\s(])RFC822\.SIZE(?=[\s)]|$)", re.I)
_FETCH_SIZE_VALUE = re.compile(rb"(?:^|[\s(])RFC822\.SIZE[ \t]+([0-9]{1,20})(?=[\s)]|$)", re.I)


def _fetch_literal_for_uid(items, uid: str, *, require_size: bool, batch_size: int = 1) -> tuple[bytes, int | None]:
    """Select one UID-matched FETCH literal, never another message's metadata."""
    if not isinstance(uid, str) or not re.fullmatch(r"[1-9][0-9]{0,18}", uid):
        raise _BadMessage()
    if not isinstance(items, (list, tuple)):
        raise _BadMessage()
    metadata_limit = _MAX_FETCH_METADATA_BYTES * batch_size
    requested = uid.encode("ascii")
    selected = None
    metadata_bytes = 0
    index = 0
    while index < len(items):
        row = items[index]
        index += 1
        if not isinstance(row, tuple):
            if isinstance(row, bytes):
                metadata_bytes += len(row)
            elif row is not None:
                raise _BadMessage()
            if metadata_bytes > metadata_limit:
                raise _BadMessage()
            continue
        if len(row) != 2 or not isinstance(row[0], bytes) or not isinstance(row[1], bytes):
            raise _BadMessage()
        prefix, literal = row
        if not _FETCH_START.match(prefix):
            raise _BadMessage()
        trailer = b""
        # imaplib always emits a standalone trailer after a literal. A
        # standalone FETCH line ("123 (...)") is another response, not trailer.
        if index < len(items) and isinstance(items[index], bytes):
            following = items[index]
            if not _FETCH_START.match(following):
                trailer = following
                index += 1
        metadata_bytes += len(prefix) + len(trailer)
        if metadata_bytes > metadata_limit or len(prefix) + len(trailer) > _MAX_FETCH_METADATA_BYTES:
            raise _BadMessage()
        metadata = prefix + b" " + trailer
        uids = _FETCH_UID_VALUE.findall(metadata)
        if requested not in uids:
            continue
        # One exact UID attribute per selected FETCH response; reject multiple
        # literals for that UID rather than silently choosing the first.
        if selected is not None or len(_FETCH_UID_NAME.findall(metadata)) != 1 or len(uids) != 1:
            raise _BadMessage()
        size = None
        if require_size:
            sizes = _FETCH_SIZE_VALUE.findall(metadata)
            if len(_FETCH_SIZE_NAME.findall(metadata)) != 1 or len(sizes) != 1:
                raise _BadMessage()
            size = int(sizes[0])
        selected = (literal, size)
    if selected is None:
        raise _BadMessage()
    return selected


def _fetch_headers(mail, uid: str):
    try:
        status, items = mail.uid("FETCH", uid, _HEADER_FETCH)
    except Exception:
        raise _StageFailure("IMAP_HEADER_FETCH_FAILED") from None
    if status != "OK":
        raise _StageFailure("IMAP_HEADER_FETCH_FAILED")
    return _parse_header(items, uid)


def _parse_header(items, uid, batch_size=1):
    header, size = _fetch_literal_for_uid(items, uid, require_size=True, batch_size=batch_size)
    if len(header) > _MAX_HEADER_BYTES:
        raise _BadMessage()
    try:
        message = BytesParser(policy=policy.default).parsebytes(
            header, headersonly=True
        )
    except (TypeError, ValueError, UnicodeError):
        raise _BadMessage() from None
    return message, size


def _summary(uid: str, validity: str, message, alias: str, *, include_nonclinical: bool = False):
    if not _to_alias(message, alias):
        return None
    classification = _classification(message)
    if not include_nonclinical and classification not in ("clinical", "review"):
        return None
    name, sender = (getaddresses([str(message.get("From", ""))]) or [("", "")])[0]
    try:
        dt = parsedate_to_datetime(str(message.get("Date", "")))
        date = dt.astimezone(timezone.utc).isoformat() if dt.tzinfo else ""
    except (TypeError, ValueError, IndexError):
        date = ""
    return {
        "id": validity + "-" + uid,
        "from": _clean((name + " <" + sender + ">") if name else sender, 180),
        "subject": _clean(str(message.get("Subject", "")), 220) or "(Χωρίς θέμα)",
        "date": date,
        "category": classification,
    }


def _uid_next(mail) -> int:
    try:
        kind, values = mail.response("UIDNEXT")
        raw = next((v for v in (values or []) if isinstance(v, bytes)), b"")
    except Exception:
        raise _StageFailure("UIDVALIDITY_OR_UIDNEXT_FAILED") from None
    if kind != "UIDNEXT" or not raw.isdigit() or not (0 < int(raw) < 10**19):
        raise _StageFailure("UIDVALIDITY_OR_UIDNEXT_FAILED")
    return int(raw)


def _search_window(mail, alias: str, low: int, high: int) -> list[int]:
    """Bound the IMAP server's response before it returns any UIDs."""
    quoted = '"' + alias + '"'
    try:
        # Use the provider-proven bounded UID + recipient search for both paths.
        # A combined UNSEEN/UID/OR expression may fail on this provider; the
        # peek checks exact UID-bound FLAGS separately without changing Seen.
        status, data = mail.uid(
            "SEARCH", None, "UID", f"{low}:{high}",
            "OR", "TO", quoted, "CC", quoted
        )
    except Exception:
        raise _StageFailure("IMAP_SEARCH_FAILED") from None
    if status != "OK" or not data or not isinstance(data[0], bytes):
        raise _StageFailure("IMAP_SEARCH_FAILED")
    if len(data[0]) > _MAX_SEARCH_REPLY_BYTES:
        raise _StageFailure("IMAP_SEARCH_FAILED")
    tokens = data[0].split()
    if len(tokens) > _UID_WINDOW:
        raise _StageFailure("IMAP_SEARCH_FAILED")
    result = []
    for raw in tokens:
        if not raw.isdigit():
            raise _StageFailure("IMAP_SEARCH_FAILED")
        uid = int(raw)
        if not (low <= uid <= high):
            raise _StageFailure("IMAP_SEARCH_FAILED")
        result.append(uid)
    return sorted(set(result), reverse=True)


_FETCH_FLAGS_NAME = re.compile(rb"(?:^|[\s(])FLAGS(?=[\s)]|$)", re.I)
_FETCH_FLAGS_VALUE = re.compile(rb"(?:^|[\s(])FLAGS[ \t]+\(([^()]{0,512})\)", re.I)


def _uid_is_unseen(mail, uid: str) -> bool:
    """Read exact UID-bound flags; ambiguity never becomes an unread claim."""
    try:
        status, rows = mail.uid("FETCH", uid, "(UID FLAGS)")
    except Exception:
        raise _StageFailure("IMAP_FLAGS_FETCH_FAILED") from None
    if status != "OK":
        raise _StageFailure("IMAP_FLAGS_FETCH_FAILED")
    if not isinstance(rows, (list, tuple)):
        raise _BadMessage()
    wanted = uid.encode("ascii")
    verified = None
    metadata_size = 0
    for row in rows:
        if row is None:
            continue
        if not isinstance(row, bytes):
            raise _BadMessage()
        metadata_size += len(row)
        if metadata_size > _MAX_FETCH_METADATA_BYTES:
            raise _BadMessage()
        if not _FETCH_START.match(row):
            continue  # A bounded trailer, never evidence for the requested UID.
        uids = _FETCH_UID_VALUE.findall(row)
        if wanted not in uids:
            continue
        if verified is not None or len(uids) != 1 or len(_FETCH_UID_NAME.findall(row)) != 1:
            raise _BadMessage()
        flags = _FETCH_FLAGS_VALUE.findall(row)
        if len(flags) != 1 or len(_FETCH_FLAGS_NAME.findall(row)) != 1:
            raise _BadMessage()
        verified = b"\\seen" not in (flag.lower() for flag in flags[0].split())
    if verified is None:
        raise _BadMessage()
    return verified


def _prepare_headers(mail, validity, alias, candidates, cache):
    """Buffer only immutable, alias-qualified facts. The fresh SEARCH owns membership."""
    missing = [str(n) for n in candidates if n not in cache]
    for start in range(0, len(missing), 16):
        batch = missing[start:start + 16]
        try:
            status, parts = mail.uid("FETCH", ",".join(batch), _HEADER_FETCH)
        except imaplib.IMAP4.abort:
            raise _StageFailure("IMAP_HEADER_FETCH_FAILED") from None
        except imaplib.IMAP4.error:
            status = "BAD"
        except Exception:
            raise _StageFailure("IMAP_HEADER_FETCH_FAILED") from None
        # A provider rejecting sequence sets can use the existing bounded
        # single-header path. Never use a partial or misbound literal as proof.
        if status != "OK" and len(batch) == 1:
            raise _StageFailure("IMAP_HEADER_FETCH_FAILED")
        for uid in batch:
            try:
                header, _ = (_parse_header(parts, uid, len(batch)) if status == "OK"
                             else _fetch_headers(mail, uid))
                item = _summary(uid, validity, header, alias, include_nonclinical=True)
                if item is not None:
                    facts = {k: str(header.get(k, "")) for k in ("From", "Subject")}
                    cache[int(uid)] = (item, facts)
                else:
                    cache[int(uid)] = None  # Search false positive, no foreign metadata.
            except (_BadMessage, ValueError, TypeError, UnicodeError):
                continue


def _list_items(mail, validity: str, alias: str, limit: int, cursor: str | None = None, *, unseen_only: bool = False, view: str = "clinical", override_lookup=None, project_header=None, header_cache=None, recent=False):
    last_uid = header_cache.last_uid if recent else _uid_next(mail) - 1
    if isinstance(header_cache, _HeaderBuffer) and not recent:
        header_cache.last_uid = last_uid
    if cursor is not None:
        match = _ITEM_RE.fullmatch(cursor)
        if not match:
            raise HTTPException(422, "Invalid mail continuation")
        if match.group(1) != validity:
            raise HTTPException(409, "Mailbox changed; restart from newest")
        high = int(match.group(2))
        if high > last_uid:
            raise HTTPException(422, "Invalid mail continuation")
    else:
        high = last_uid

    result = []
    skipped = 0
    headers_checked = 0
    scanned = set()
    windows = 0
    while high > 0 and windows < _MAX_WINDOWS and headers_checked < _MAX_CANDIDATES:
        low = max(1, high - _UID_WINDOW + 1)
        if recent:
            found = header_cache.windows.get((low, high))
            if found is None:
                return None  # The requested filter needs more source coverage.
        else:
            found = _search_window(mail, alias, low, high)
        if header_cache is not None and not recent:
            candidates = found[:_MAX_CANDIDATES - headers_checked]
            if isinstance(header_cache, _HeaderBuffer):
                header_cache.windows[low, high] = tuple(candidates)
            scanned.update(candidates)
            for old in sorted(header_cache.keys() - scanned):
                if len(scanned) + len(header_cache.keys() - scanned) <= _MAX_CANDIDATES:
                    break
                del header_cache[old]
            _prepare_headers(mail, validity, alias, candidates, header_cache)
        overrides = override_lookup(validity, found) if override_lookup else {}
        windows += 1
        exhausted_early = False
        for uid in found:
            high = uid - 1
            headers_checked += 1
            try:
                # At most 80 candidate flag reads per peek, never an unbounded
                # mailbox-wide UNSEEN query. Each FLAGS response is tied to UID.
                if unseen_only and not _uid_is_unseen(mail, str(uid)):
                    item = None
                else:
                    if header_cache is None:
                        header, _ = _fetch_headers(mail, str(uid))
                        item = _summary(str(uid), validity, header, alias, include_nonclinical=True)
                    else:
                        if uid not in header_cache:
                            raise _BadMessage()
                        entry = header_cache[uid]
                        item, header = (entry[0].copy(), entry[1]) if entry else (None, None)
                    if item is not None:
                        item["category"] = overrides.get(item["id"], item["category"])
                        if project_header:
                            project_header(item, header)
                        if (view == "clinical" and (item.get("checked") or item["category"] not in ("clinical", "review"))
                                or view == "checked" and not item.get("checked")
                                or view == "administrative" and item["category"] not in ("administrative", "other")):
                            item = None
            except (_BadMessage, ValueError, TypeError, UnicodeError):
                skipped += 1
                item = None
            if item is not None:
                result.append(item)
            if len(result) >= limit or headers_checked >= _MAX_CANDIDATES:
                exhausted_early = True
                break
        # A page is capped at exactly its requested limit. Previously the inner
        # loop broke but the outer window scan continued, causing >4 peek items
        # (PEEK_ITEMS) or >25 full-view items, then false client failure.
        if len(result) >= limit or headers_checked >= _MAX_CANDIDATES:
            break
        if not exhausted_early:
            high = low - 1

    # Partial coverage is explicit. A page with no matches is NOT necessarily
    # an empty mailbox, and one damaged message does not hide healthy ones.
    return {
        "items": result,
        "next_cursor": f"{validity}-{high}" if high > 0 else None,
        "skipped_count": skipped,
        "coverage_complete": high == 0 and skipped == 0,
    }


def _message(mail, validity: str, alias: str, item_id: str):
    match = _ITEM_RE.fullmatch(item_id)
    if not match or match.group(1) != validity:
        raise HTTPException(404, "Mail item not found")
    uid = match.group(2)
    try:
        header, size = _fetch_headers(mail, uid)
        if not _summary(uid, validity, header, alias, include_nonclinical=True):
            raise HTTPException(404, "Mail item not found")
    except _BadMessage:
        raise HTTPException(422, "Mail item cannot be safely read") from None
    if size > _MAX_MESSAGE_BYTES:
        raise HTTPException(413, "Mail item exceeds safe size limit")
    try:
        status, data = mail.uid("FETCH", uid, "(BODY.PEEK[])")
        if status != "OK":
            raise _StageFailure("IMAP_MESSAGE_FETCH_FAILED")
        raw, _unused_size = _fetch_literal_for_uid(data, uid, require_size=False)
    except _StageFailure:
        raise
    except Exception:
        raise _StageFailure("IMAP_MESSAGE_FETCH_FAILED") from None
    if len(raw) > _MAX_MESSAGE_BYTES:
        raise HTTPException(413, "Mail item exceeds safe size limit")
    message = BytesParser(policy=policy.default).parsebytes(raw)
    if not _summary(uid, validity, message, alias, include_nonclinical=True):
        raise HTTPException(404, "Mail item not found")
    return message


class _PlainHTML(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.suppressed = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self.suppressed += 1
        elif not self.suppressed and tag in ("br", "div", "p", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head") and self.suppressed:
            self.suppressed -= 1
        elif not self.suppressed and tag in ("div", "p", "li"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.suppressed:
            self.parts.append(data)


def _body(message) -> str:
    plain = None
    html = None
    for part in message.walk():
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        if part.get_filename():
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
        except (LookupError, UnicodeError, ValueError):
            continue
        if ctype == "text/plain" and plain is None:
            plain = content
        elif ctype == "text/html" and html is None:
            html = content
    if plain is not None:
        return _clean(plain, 14000)
    if html is not None:
        parser = _PlainHTML()
        parser.feed(html[:80000])
        return _clean(" ".join(parser.parts), 14000)
    return ""


def _looks_like_declared_file(content_type: str, data: bytes) -> bool:
    """Reject obvious MIME spoofing; this is not a malware/antivirus scan."""
    if content_type == "application/pdf":
        return b"%PDF-" in data[:32]
    if content_type == "image/jpeg":
        return data.startswith(bytes.fromhex("ffd8ff"))
    if content_type == "image/png":
        return data.startswith(bytes.fromhex("89504e470d0a1a0a"))
    if content_type == "image/webp":
        return data.startswith(b"RIFF") and data[8:12] == b"WEBP"
    return False


def _image_candidate(part):
    return part.get_content_type() in ("image/jpeg", "image/png", "image/webp")


def _attachments(message):
    items = []
    for index, part in enumerate(message.walk()):
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        if ctype not in _ALLOWED_ATTACHMENTS:
            continue
        if (part.get_content_disposition() != "attachment" and not part.get_filename()
                and not _image_candidate(part)):
            continue
        data = part.get_payload(decode=True)
        if not isinstance(data, bytes) or len(data) > _MAX_ATTACHMENT_BYTES:
            continue
        if not _looks_like_declared_file(ctype, data):
            continue
        filename = part.get_filename() or ("Συνημμένο" + _ALLOWED_ATTACHMENTS[ctype])
        name = _clean(filename.replace("\\", "/").split("/")[-1], 90)
        items.append((index, name or "Συνημμένο", ctype, data))
    return items


def _attachment_count(message) -> int:
    return sum(
        1 for part in message.walk()
        if not part.is_multipart() and (
            part.get_content_disposition() == "attachment"
            or part.get_filename() or _image_candidate(part)
        )
    )


def _detail_attachments(message, available):
    # The detail read already has these bytes. Never fetch HTML resources,
    # send preview data in list rows, or open a nested attached message.
    direct = set()
    def visit(part):
        if part.get_content_maintype() == "multipart":
            if part.get_content_disposition() != "attachment":
                for child in part.iter_parts():
                    visit(child)
        elif _image_candidate(part):
            direct.add(id(part))
    visit(message)
    parts = list(message.walk())
    # Match the viewer and download bounds. Unnamed inline images must
    # never displace a previously downloadable document or named attachment.
    available = [entry for entry in available if entry[0] <= 100]
    if len(available) > 60:
        def inline_only(entry):
            part = parts[entry[0]]
            return part.get_content_disposition() != "attachment" and not part.get_filename()

        available = sorted(available, key=inline_only)[:60]
        available.sort(key=lambda entry: entry[0])
    remaining = _MAX_ATTACHMENT_BYTES
    count = 0
    result = []
    for index, name, content_type, data in available:
        entry = {"index": index, "name": name, "content_type": content_type, "size": len(data)}
        if id(parts[index]) in direct and count < 12 and len(data) <= remaining:
            entry["preview_base64"] = base64.b64encode(data).decode("ascii")
            remaining -= len(data)
            count += 1
        result.append(entry)
    return result


def _no_store(response: Response):
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"


class _HeaderBuffer(dict):
    """Build privately, then publish by one reference swap for concurrent readers."""
    def __init__(self, previous, identity, validity):
        super().__init__(previous)
        self.identity = identity
        self.validity = validity
        self.windows = {}
        self.last_uid = 0
        self.started = time.monotonic()
        self.captured_at = int(time.time())


def _source_identity(settings):
    return hashlib.sha256(json.dumps(settings).encode()).digest()


class _InboxSync:
    """One read-only IMAP connection per router. No user response or body cache."""
    IDLE = 180
    LIFETIME = 600

    def __init__(self):
        self.lock = threading.Lock()
        self.session = ExitStack()
        self.mail = self.timer = self.identity = None
        self.expires = self.deadline = self.last_sync = 0
        self.headers = {}

    def _drop(self):
        if self.timer:
            self.timer.cancel()
        self.mail = self.timer = self.identity = None
        self.headers = {}
        self.last_sync = 0
        self.session.close()

    def _expire(self):
        with self.lock:
            if self.mail is not None and time.monotonic() >= self.deadline:
                self._drop()

    def _connect(self, settings, identity):
        if self.mail is not None:
            try:
                validity = _select_inbox(self.mail)
            except _StageFailure:
                self._drop()  # Provider idle disconnect: reconnect once.
            else:
                if validity != self.validity:
                    self.headers = {}
                self.validity = validity
                return
        self.mail, self.validity = self.session.enter_context(_session(*settings[:2]))
        self.identity = identity
        self.expires = time.monotonic() + self.LIFETIME

    def recent(self):
        # Never queue the first paint behind the in-flight provider read.
        snapshot = self.headers
        if not isinstance(snapshot, _HeaderBuffer):
            return None
        now = time.monotonic()
        if now >= min(snapshot.started + 120, self.deadline) or snapshot.validity != self.validity:
            return None
        try:
            settings = _settings()
        except _StageFailure:
            return None
        return snapshot if snapshot.identity == _source_identity(settings) else None

    def run(self, operation, *, warm=False, refresh=False):
        if not self.lock.acquire(blocking=not warm):
            return {"prepared": False}
        try:
            settings = _settings()
            identity = _source_identity(settings)
            now = time.monotonic()
            if self.identity != identity or now >= self.deadline:
                self._drop()
            if warm and self.mail is not None and now - self.last_sync < 30:
                return {"prepared": True}
            self._connect(settings, identity)
            pending = _HeaderBuffer({} if refresh else self.headers, identity, self.validity)
            result = operation(self.mail, self.validity, settings[2], pending)
            self.headers = pending
            self.last_sync = time.monotonic()
            self.deadline = min(self.last_sync + self.IDLE, self.expires)
            if self.timer:
                self.timer.cancel()
            self.timer = threading.Timer(max(0, self.deadline - self.last_sync), self._expire)
            self.timer.daemon = True
            self.timer.start()
            return result
        except Exception:
            self._drop()
            raise
        finally:
            self.lock.release()


def _read(operation, *, sync=None, warm=False, refresh=False):
    try:
        if sync is not None:
            return sync.run(operation, warm=warm, refresh=refresh)
        username, password, alias = _settings()
        with _session(username, password) as (mail, validity):
            return operation(mail, validity, alias)
    except HTTPException:
        raise
    except _StageFailure as error:
        # One allowlisted stage code only; no exception, credentials or PHI.
        _LOG.warning("icloud_mail_diagnostic code=%s", error.code)
        raise HTTPException(503, {"code": error.code}) from None
    except Exception:
        _LOG.warning("icloud_mail_diagnostic code=IMAP_UNEXPECTED_FAILURE")
        raise HTTPException(503, {"code": "IMAP_UNEXPECTED_FAILURE"}) from None


# Captured, visible source facts only. These refs NEVER authorize reads/writes or
# assert current source membership, unread status, clinical identity or freshness.
_PROJECTION_NAMESPACE = b"icloud-category-projection-v1\0"
_PROJECTION_BODY_LIMIT = 256 * 1024
_PROJECTION_REF_LIMIT = 8192


class _ProjectionEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=_ITEM_RE.pattern, max_length=39)
    projection_ref: str | None = Field(default=None, max_length=_PROJECTION_REF_LIMIT,
                                       pattern=r"^[A-Za-z0-9_-]+\.[a-f0-9]{64}$")


class _ProjectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    items: list[_ProjectionEntry] = Field(min_length=1, max_length=25)


class _ProjectionFacts(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    v: int = Field(ge=1, le=1)
    scope: str = Field(pattern=r"^[a-f0-9]{64}$", max_length=64)
    id: str = Field(pattern=_ITEM_RE.pattern, max_length=39)
    captured_at: int = Field(ge=1, le=2**53 - 1)
    display_from: str = Field(max_length=180)
    display_subject: str = Field(max_length=220)
    date: str = Field(max_length=64)
    sender: str = Field(max_length=254)
    subject: str = Field(max_length=2048)
    suggested: str = Field(pattern=r"^(clinical|administrative|other|review)$", max_length=14)


def _unique_json(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError()
        result[key] = value
    return result


def _projection_reference(scope, item, message):
    from clinical_icloud_triage_rules import fold
    sender = (getaddresses([str(message.get("From", ""))]) or [("", "")])[0][1].casefold()
    visible_sender = (getaddresses([item["from"]]) or [("", "")])[0][1].casefold()
    subject = fold(message.get("Subject", ""))
    # Omit, never truncate or disclose facts omitted from the bounded display.
    if sender != visible_sender or subject != fold(
            item["subject"] if str(message.get("Subject", "")).strip() else ""):
        return None
    secret = os.getenv("CLINICAL_DATA_KEY", "")
    if not secret:
        return None
    try:
        facts = _ProjectionFacts(v=1, scope=scope, id=item["id"], captured_at=int(time.time()),
            display_from=item["from"], display_subject=item["subject"], date=item["date"],
            sender=sender, subject=subject, suggested=item["category"])
    except ValidationError:
        return None
    raw = json.dumps(facts.model_dump(), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    encoded = base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")
    signature = hmac.new(secret.encode(), _PROJECTION_NAMESPACE + encoded.encode(), hashlib.sha256).hexdigest()
    ref = encoded + "." + signature
    if len(ref) > _PROJECTION_REF_LIMIT:
        return None
    item["source_captured_at"] = facts.captured_at
    return ref


def _projection_facts(ref, scope, validity, item_id):
    try:
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.[a-f0-9]{64}", ref) or len(ref) > _PROJECTION_REF_LIMIT:
            raise ValueError()
        encoded, signature = ref.split(".")
        secret = os.getenv("CLINICAL_DATA_KEY", "")
        expected = hmac.new(secret.encode(), _PROJECTION_NAMESPACE + encoded.encode(), hashlib.sha256).hexdigest()
        if not secret or not hmac.compare_digest(signature, expected):
            raise ValueError()
        raw = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
        facts = _ProjectionFacts.model_validate(json.loads(raw, object_pairs_hook=_unique_json))
        if facts.captured_at > int(time.time()) + 60:
            raise ValueError()
    except (ValueError, TypeError, UnicodeError, ValidationError, RecursionError):
        raise HTTPException(422, "Invalid captured mail reference") from None
    if facts.scope != scope or facts.id != item_id or facts.id.split("-")[0] != validity:
        raise HTTPException(409, "Captured mailbox scope or epoch changed")
    return facts


def build_icloud_mail_router(engine=None) -> APIRouter:
    def preferences(validity, alias):
        if engine is None:  # Pure source-reader embedding/tests; production binds its engine.
            return None, lambda item, message: None
        from clinical_icloud_preferences import read_preferences, scope_key, metadata, classify, is_checked
        scope = scope_key(_settings()[0], alias)
        try:
            revision, state = read_preferences(engine, scope)
            meta = metadata(scope, validity, revision)
        except HTTPException as error:
            if error.status_code != 503:
                raise
            meta = {"mailbox_key": scope, "uidvalidity": validity, "revision": None, "available": False}
            state = None
        def project(item, message):
            ref = _projection_reference(scope, item, message)
            if ref is not None:
                item["projection_ref"] = ref
            if state is None:
                item["category"], item["category_origin"] = "review", "unavailable"
            else:
                item["checked"] = is_checked(state, scope, item["id"])
                item["category"], item["category_origin"] = classify(
                    state, scope, validity, item["id"].split("-")[1], message, item["category"])
        return meta, project

    sync = _InboxSync()

    def listed(mail, validity, alias, limit, cursor=None, *, unseen=False, view="clinical", headers=None):
        meta, project = preferences(validity, alias)
        result = _list_items(mail, validity, alias, limit, cursor, unseen_only=unseen,
            view="all" if meta and not meta["available"] else view, project_header=project, header_cache=headers)
        if meta is not None:
            result["triage"] = meta
        return result

    router = APIRouter(
        prefix="/clinical/icloud-mail", tags=["clinical-icloud-mail"],
        dependencies=[Depends(_require_clinical_key)],
    )

    if engine is not None:
        @router.post("/category-projection")
        async def category_projection(request: Request, response: Response):
            from clinical_icloud_preferences import _origin, classify, projection, read_preferences, scope_key, is_checked
            _origin(request)
            _no_store(response)
            if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/json":
                raise HTTPException(415, "JSON projection request required")
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > _PROJECTION_BODY_LIMIT:
                    raise HTTPException(413, "Projection request exceeds safe limit")
                raw.extend(chunk)
            try:
                query = _ProjectionRequest.model_validate(json.loads(raw, object_pairs_hook=_unique_json))
                if len({entry.id for entry in query.items}) != len(query.items):
                    raise ValueError()
            except (ValueError, TypeError, UnicodeError, ValidationError, RecursionError):
                raise HTTPException(422, "Invalid category projection request") from None

            def result(mail, validity, alias):
                scope = scope_key(_settings()[0], alias)
                revision, state = read_preferences(engine, scope)  # ONE immutable preference snapshot.
                rows = []
                for entry in query.items:
                    epoch, uid = entry.id.split("-")
                    if epoch != validity:
                        raise HTTPException(409, "Captured mailbox scope or epoch changed")
                    if entry.projection_ref is not None:
                        facts = _projection_facts(entry.projection_ref, scope, validity, entry.id)
                        # The canonical classifier parses these exact sender/subject facts.
                        message = {"From": facts.display_from, "Subject": facts.subject}
                        suggested, captured, ref = facts.suggested, facts.captured_at, entry.projection_ref
                    else:
                        try:
                            message, _ = _fetch_headers(mail, uid)
                            summary = _summary(uid, validity, message, alias, include_nonclinical=True)
                        except _BadMessage:
                            raise HTTPException(404, "Captured mail item unavailable") from None
                        if summary is None:
                            raise HTTPException(404, "Captured mail item unavailable")
                        suggested = summary["category"]
                        ref = _projection_reference(scope, summary, message)
                        captured = summary.get("source_captured_at", int(time.time()))
                    category, origin = classify(state, scope, validity, uid, message, suggested)
                    rows.append({"id": entry.id, "category": category, "category_origin": origin,
                                 "checked": is_checked(state, scope, entry.id),
                                 "projection_ref": ref, "source_captured_at": captured})
                return {"source": "icloud_mail", **projection(scope, validity, revision, state), "items": rows}
            return await run_in_threadpool(_read, result)

    @router.get("/peek")
    def peek(response: Response):
        _no_store(response)
        return {
            "source": "icloud_mail", "scope": "recipient_alias_inbox_only",
            "filter": "unseen",
            **_read(lambda mail, validity, alias: listed(
                mail, validity, alias, 4, unseen=True)),
        }

    @router.get("/recent")
    def recent_mail(response: Response,
                    view: str = Query(default="clinical", pattern="^(clinical|all|administrative|checked)$")):
        _no_store(response)
        snapshot = sync.recent()
        if snapshot is None or engine is None:
            return {"available": False}
        validity = snapshot.validity
        alias = _settings()[2]
        meta, project = preferences(validity, alias)
        if not meta["available"]:
            return {"available": False}
        result = _list_items(None, validity, alias, 20, view=view, project_header=project,
                             header_cache=snapshot, recent=True)
        if not result or not result["items"] or result["skipped_count"] or sync.recent() is not snapshot:
            return {"available": False}
        return {"available": True, "captured_at": snapshot.captured_at, "triage": meta,
                "source": "icloud_mail", "scope": "recipient_alias_inbox_only",
                "filter": "all", "view": view, **result}

    @router.get("/sync")
    def prepare_mail(response: Response):
        _no_store(response)

        def prepare(mail, validity, alias, headers):
            _list_items(mail, validity, alias, _MAX_CANDIDATES, view="all", header_cache=headers)
            return {"prepared": True}

        return _read(prepare, sync=sync, warm=True)

    @router.get("")
    def list_mail(
        response: Response,
        limit: int = Query(default=20, ge=1, le=25),
        cursor: str | None = Query(default=None, max_length=40),
        view: str = Query(default="clinical", pattern="^(clinical|all|administrative|checked)$"),
        mode: str = Query(default="direct", pattern="^(direct|sync|refresh)$"),
    ):
        _no_store(response)
        def read_page(mail, validity, alias, headers=None):
            return listed(mail, validity, alias, limit, cursor, view=view, headers=headers)

        synchronized = mode != "direct" and cursor is None
        return {
            "source": "icloud_mail", "scope": "recipient_alias_inbox_only",
            "filter": "all", "view": view,
            **_read(read_page, sync=sync if synchronized else None, refresh=mode == "refresh"),
        }

    @router.get("/items/{item_id}")
    def read_mail(item_id: str, response: Response):
        _no_store(response)

        def result(mail, validity, alias):
            message = _message(mail, validity, alias, item_id)
            header = _summary(item_id.split("-")[1], validity, message, alias, include_nonclinical=True)
            meta, project = preferences(validity, alias)
            project(header, message)
            available = _detail_attachments(message, _attachments(message))
            return {
                "source": "icloud_mail", **({"triage": meta} if meta is not None else {}), "item": {
                    **header, "body": _body(message),
                    "attachments_unavailable": max(0, _attachment_count(message) - len(available)),
                    "attachments": available,
                },
            }
        return _read(result)

    @router.get("/items/{item_id}/attachments/{index}")
    def download(item_id: str, index: int):
        if not 0 <= index <= 100:
            raise HTTPException(404, "Attachment not found")

        def result(mail, validity, alias):
            message = _message(mail, validity, alias, item_id)
            for number, _name, content_type, data in _attachments(message):
                if number == index:
                    ext = _ALLOWED_ATTACHMENTS[content_type]
                    return Response(
                        content=data, media_type="application/octet-stream",
                        headers={
                            "Content-Disposition": 'attachment; filename="clinical-attachment-' + str(index) + ext + '"',
                            "Cache-Control": "private, no-store",
                            "X-Content-Type-Options": "nosniff",
                            "Content-Security-Policy": "sandbox",
                        },
                    )
            raise HTTPException(404, "Attachment not found")
        return _read(result)

    return router
