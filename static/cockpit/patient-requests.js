(() => {
"use strict";
const paths = {
  home:'M3 10 12 3l9 7v10H15v-7H9v7H3z',
  inbox:'M3 13 6 4h12l3 9v7H3z M3 13h5l1.5 3h5l1.5-3h5',
  calendar:'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2Z M7 3v4m10-4v4M3 10h18',
  calendarCheck:'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2Z M7 3v4m10-4v4M3 10h18m-12 5 2 2 4-4',
  reset:'M3 4v6h6 M3.5 10a9 9 0 1 1 1.8 8',
  search:'M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5',
  sort:'M8 5h13M8 10h10M8 15h7M3 4v16m-2.5-3L3 20l3-3',
  down:'m6 9 6 6 6-6', up:'m6 15 6-6 6 6', right:'m9 6 6 6-6 6', back:'M20 12H4m6-6-6 6 6 6',
  flag:'M5 21V4m0 1q3-3 8-1t7-1v11q-3 2-7 0t-8 1',
  folder:'M3 7V5a1 1 0 0 1 1-1h5l2 3h9a1 1 0 0 1 1 1v10q0 2-2 2H5q-2 0-2-2ZM3 10h18',
  phone:'M4 3h4l2 5-3 2q2 5 7 7l2-3 5 2v4q0 2-3 1Q5 18 3 6q-.5-3 1-3Z',
  close:'m6 6 12 12M18 6 6 18', check:'m4 12 5 5L20 6',
  arrow:'M4 12h16m-6-6 6 6-6 6', compare:'M4 7h16l-4-4m4 14H4l4 4',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 11v5m0-9v.25',
  note:'M6 3h8l5 5v13H5V3ZM14 3v6h5M9 13h6m-6 4h6',
  time:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0ZM12 6v6l4 2'
};
const $ = id => document.getElementById(id);
function icon(key,style='') {
  return '<svg aria-hidden="true" class="'+style+'" viewBox="0 0 24 24"><path d="'+paths[key]+'"/></svg>';
}
document.querySelectorAll('[data-icon]').forEach(node => node.outerHTML=icon(node.dataset.icon));
const source = "/clinical/reception-calls/requests";
const reception = "https://ortho-reception-backend-v2.onrender.com/dashboard";
const categories = new Map([
  ["all", "Όλα"], ["prescription", "Συνταγές"], ["osteoporosis", "Οστεοπόρωση"],
  ["referral", "Παραπεμπτικά"], ["results", "Αποτελέσματα"], ["medication", "Αγωγή"],
  ["documents", "Έγγραφα"], ["appointment", "Ραντεβού"], ["callback", "Επανακλήσεις"], ["message", "Μηνύματα"]
]);
const views = new Map([
  ["open", "Εκκρεμή"], ["attention", "Χρειάζεται προσοχή"],
  ["identity", "Για ταυτοποίηση"], ["done", "Διεκπεραιωμένα"]
]);
const genericSummaries = new Set([
  "Αίτημα επικοινωνίας", "Αίτημα τηλεφωνικής επικοινωνίας", "Εκκρεμές αίτημα ραντεβού"
]);
const actions = {
  osteoporosis: "Έλεγξε τι ζητήθηκε για τη θεραπεία και αν υπάρχει σχετική επίσκεψη.",
  prescription: "Έλεγξε την τελευταία συνταγή και πότε τη χρειάζεται ο ασθενής.",
  referral: "Έλεγξε το παραπεμπτικό και όσα απομένουν πριν απαντήσεις.",
  results: "Βρες την εξέταση που αναφέρει ο καλών και επικοινώνησε για το αποτέλεσμα.",
  medication: "Έλεγξε την καταγεγραμμένη αγωγή πριν απαντήσεις.",
  documents: "Έλεγξε ποιο έγγραφο ζητήθηκε και αν έχει ήδη εκδοθεί.",
  appointment: "Σύγκρινε το αίτημα με το πρόγραμμα και επιβεβαίωσε την ώρα με τον καλούντα.",
  callback: "Επέστρεψε την κλήση.",
  message: "Διάβασε το μήνυμα και απάντησε στον καλούντα."
};
const tz = {timeZone: "Asia/Nicosia"};
const dayFormat = new Intl.DateTimeFormat("el-CY", {...tz, weekday: "long", day: "numeric", month: "short"});
const timeFormat = new Intl.DateTimeFormat("el-CY", {...tz, hour: "2-digit", minute: "2-digit", hour12: false});
const dateFormat = new Intl.DateTimeFormat("el-CY", {...tz, day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false});
const collator = new Intl.Collator("el");
const root = $("list");
const status = $("source-status");
const notice = $("notice");
const selected = {view: "open", category: "all"};
const collapsed = new Set();
const expanded = new WeakMap();
const opened = new WeakSet();
let rows = [];
let calendar = null;
let coverage = null;
let calendarState = "";
let session;
let saving = false;

function el(tag, text, cls) {
  const item = document.createElement(tag);
  if (text) item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

function decorated(item, glyph, label) {
  const mark = el("span");
  mark.innerHTML = icon(glyph);
  item.append(mark.firstElementChild, document.createTextNode(label));
  return item;
}

function button(label, fn, cls = "btn", glyph) {
  const item = el("button", glyph ? "" : label, cls);
  item.type = "button";
  if (glyph) decorated(item, glyph, label);
  item.addEventListener("click", fn);
  return item;
}

function link(label, href, cls, glyph) {
  const a = el("a", glyph ? "" : label, cls);
  a.href = href;
  if (href.startsWith("/static/cockpit/?booking=") || href === reception) {
    a.target = "_blank";
    a.rel = "noopener noreferrer";
  }
  if (glyph) decorated(a, glyph, label);
  return a;
}

function bookingUid(booking) {
  return booking.uid.startsWith("cal.com:") ? booking.uid : "cal.com:" + booking.uid;
}

function bookingHref(booking) {
  return "/static/cockpit/?" + new URLSearchParams({booking: bookingUid(booking), booking_date: booking.day});
}

function context(row) {
  return row.scheduleCheck ? row : calendar?.matches?.[row.todo_id];
}

function bookingsFor(row) {
  return context(row)?.bookings || [];
}

window.addEventListener("storage",async e=>{
  if(session && e.key?.startsWith(window.CockpitCallColour?.prefix)){
    await window.CockpitCallColour.hydrate(rows); if(session)draw();
  }
});
function clinicLabel(clinic) {
  return {limassol: "Λεμεσός", evrychou: "Ευρύχου"}[clinic] || clinic;
}

function matchNeedsIdentity(row) {
  const match = context(row);
  return row.handled === null || (match?.possible && !match.bookings.length);
}

function findings(row) {
  if (row.scheduleCheck) return ["Πολλαπλές κρατήσεις την ίδια ημέρα"];
  const items = [];
  if (row.urgent) items.push("Σήμανση επείγοντος από τη Γραμματεία");
  if (row.delivery_issue) items.push("Η παράδοση του μηνύματος χρειάζεται επιβεβαίωση");
  const reference = context(row)?.reference_issue;
  if (row.types.includes("appointment") && reference) items.push(reference);
  if (row.incomplete_booking) items.push("Εκκρεμεί η διευθέτηση ραντεβού");
  if (row.repeat > 1) items.push(row.repeat + " ανοιχτά αιτήματα με το ίδιο περιεχόμενο");
  return items;
}

function suggestion(row) {
  if (row.scheduleCheck) return "Επιβεβαίωσε ποιες κρατήσεις ισχύουν πριν αλλάξεις το πρόγραμμα.";
  if (row.types.includes("appointment") && context(row)?.reference_issue) return "Σύγκρινε το αρχικό μήνυμα με την κράτηση πριν επιβεβαιώσεις ώρα.";
  if (row.delivery_issue) return "Έλεγξε στη Γραμματεία αν έφτασε το μήνυμα πριν το προωθήσεις ξανά.";
  if (row.legacy_notice) return "Έλεγξε στη Γραμματεία αν χρειάζεται επανάκληση.";
  if (row.transfer_notice && row.types[0] === "callback") return "Επέστρεψε την κλήση και διευκρίνισε τον λόγο επικοινωνίας.";
  if (row.repeat > 1) return "Έλεγξε αν δόθηκε απάντηση στην προηγούμενη επικοινωνία και κάλεσε για την εκκρεμότητα.";
  return actions[row.types[0]] || actions.message;
}

function dialFor(row) {
  if (!/^\+?[0-9 ()-]{5,40}$/.test(row.phone || "")) return null;
  const dial = row.phone.replace(/[^0-9+]/g, "");
  return dial.replace(/\D/g, "").length >= 5 ? "tel:" + dial : null;
}

function invalidate(message = "") {
  session?.abort();
  session = null;
  rows = [];
  calendar = coverage = null;
  calendarState = "";
  saving = false;
  status.replaceChildren();
  notice.replaceChildren();
  $("query").value = "";
  draw();
  if (message) {
    status.append(document.createTextNode(message),
      button("Σύνδεση", () => window.dispatchEvent(new Event("clinical:request-login"))));
  }
}

async function request(url, active, body, requestSignal = active.signal) {
  const response = await fetch(url, {
    credentials: "same-origin", cache: "no-store", signal: requestSignal,
    headers: body ? {"Accept": "application/json", "Content-Type": "application/json"} : {"Accept": "application/json"},
    ...(body ? {method: "POST", body: JSON.stringify(body)} : {})
  });
  if (active === session && [401, 403].includes(response.status)) {
    window.dispatchEvent(new Event("clinical:unauthenticated"));
  }
  if (!response.ok) throw new Error("Request unavailable");
  return response.json();
}

async function load({keepSearch = false} = {}) {
  if (saving) return;
  const query = keepSearch ? $("query").value : "";
  invalidate();
  $("query").value = query;
  const active = session = new AbortController();
  status.textContent = "Φόρτωση αιτημάτων από τη Γραμματεία…";
  calendarState = "loading";
  try {
    const data = await request(source, active);
    if (active !== session) return;
    if (data?.source !== "reception_requests" ||
        !["ambiguous_identity", "known_reception_requests"].includes(data.coverage) ||
        !Array.isArray(data.requests)) throw new Error("Invalid Reception requests");
    rows = data.requests;
    await window.CockpitCallColour?.hydrate(rows);
    if (active !== session) return;
    coverage = data.coverage;
    status.replaceChildren();
    draw();
  } catch (_) {
    if (active !== session) return;
    calendarState = "";
    status.replaceChildren(document.createTextNode("Τα αιτήματα της Γραμματείας δεν είναι διαθέσιμα."),
      button("Επανάληψη", () => load({keepSearch: true})));
    return;
  }
  try {
    const result = await request(source + "/context", active);
    if (active !== session) return;
    if (!Array.isArray(result.checks) || !Array.isArray(result.possible_groups) ||
        !result.matches || !Number.isFinite(Date.parse(result.fetched_at))) throw new Error("Invalid calendar");
    for (const check of result.checks) {
      check.scheduleCheck = true;
      check.logged_at = check.bookings[0].start;
      check.types = ["appointment"];
    }
    calendar = result;
    calendarState = "ready";
  } catch (_) {
    if (active !== session) return;
    calendarState = "unavailable";
  }
  if (!saving) draw();
}

async function setHandled(row, handled, checkbox) {
  if (saving || !session) return;
  const active = session;
  const position = Array.from(root.querySelectorAll("input")).indexOf(checkbox);
  const old = row.handled;
  saving = true;
  if (checkbox) checkbox.checked = old;
  root.querySelectorAll("input").forEach(input => {input.disabled = true;});
  $("refresh").disabled = true;
  notice.textContent = "Καταχώριση στη Γραμματεία…";
  let saved = false;
  try {
    const receipt = await request(source + (row.scheduleCheck ? "/context/handled" : "/handled"),
      active, {todo_id: row.todo_id, handled});
    if (active !== session) return;
    if (receipt?.todo_id !== row.todo_id || receipt.handled !== handled) throw new Error("Invalid receipt");
    row.handled = handled;
    if (!row.scheduleCheck && handled) await window.CockpitCallColour?.clear(row);
    saved = true;
  } catch (_) {
    if (active !== session) return;
    notice.textContent = "Η αλλαγή δεν επιβεβαιώθηκε. Ανανέωσε για να ελέγξεις την κατάσταση.";
  } finally {
    if (active === session) {
      saving = false;
      $("refresh").disabled = false;
      draw();
      if (checkbox) {
        const remaining = root.querySelectorAll("input:not(:disabled)");
        (remaining[Math.min(Math.max(position, 0), remaining.length - 1)] ||
          $("views").querySelector('[aria-pressed="true"]')).focus({preventScroll: true});
      }
    }
  }
  if (!saved) return;
  notice.replaceChildren(document.createTextNode(handled ?
    (row.scheduleCheck ? "Ο έλεγχος κρατήσεων ολοκληρώθηκε." : "Το αίτημα διεκπεραιώθηκε.") :
    "Επανήλθε στις εκκρεμότητες."),
    button("Αναίρεση", () => setHandled(row, old), "link"));
}

function calendarCell(row) {
  const cell = el("div", "", "cell calendar");
  cell.append(el("span", "Ημερολόγιο", "label"));
  const slots = bookingsFor(row);
  if (!slots.length) {
    let label = "Δεν τεκμηριώθηκε σχετική κράτηση.";
    if (calendarState === "loading") label = "Έλεγχος ημερολογίου…";
    if (calendarState === "unavailable") label = "Το ημερολόγιο δεν είναι διαθέσιμο.";
    if (context(row)?.possible) label = "Πιθανή αντιστοίχιση ονόματος. Χρειάζεται ταυτοποίηση.";
    if (row.booking_confirmed) {
      cell.append(el("p", "Καταγράφηκε επιβεβαιωμένη κράτηση στη Γραμματεία.", "hint"));
    }
    cell.append(el("p", label, "hint"));
    return cell;
  }
  const days = new Map();
  for (const booking of slots) {
    const key = booking.day + (booking.future ? "/next" : "/past");
    if (!days.has(key)) days.set(key, []);
    days.get(key).push(booking);
  }
  for (const bookings of days.values()) {
    const first = bookings[0];
    const group = el("div", "", "calendar-group");
    group.append(decorated(el("div", "", "when"), "calendar",
      (first.future ? "" : "Προηγούμενο · ") + dayFormat.format(new Date(first.start))));
    const sameClinic = bookings.every(item => item.clinic === first.clinic);
    if (sameClinic && first.clinic) group.append(el("p", clinicLabel(first.clinic), "clinic"));
    for (const booking of bookings) {
      const slot = link("", bookingHref(booking), "slot");
      slot.append(el("strong", timeFormat.format(new Date(booking.start)) + "–" + timeFormat.format(new Date(booking.end)), "request-clock"),
        el("span", [sameClinic ? "" : clinicLabel(booking.clinic), booking.reason || "Χωρίς αιτιολογία"].filter(Boolean).join(" · ")));
      decorated(slot, "right", "");
      group.append(slot);
    }
    cell.append(group);
  }
  return cell;
}

function addSource(pane, row) {
  if (row.narrative) pane.append(el("h4", "Σύνοψη κλήσης"), el("p", row.narrative, "quote"));
  if (row.original) {
    const message = el("div", "", "sheet-line");
    message.append(el("h4", "Καταγεγραμμένο μήνυμα"), el("p", row.original, "quote"));
    pane.append(message);
  }
  const open = link("Άνοιγμα Γραμματείας", reception, "link");
  const actions = el("div", "", "next-buttons");
  actions.append(open);
  pane.append(actions);
}

function addComparison(pane, row) {
  pane.append(el("h3", "Κρατήσεις που χρειάζονται επιβεβαίωση"));
  const grid = el("div", "", "divide");
  for (const booking of row.bookings) {
    const card = el("div");
    card.append(el("h4", timeFormat.format(new Date(booking.start)) + "–" + timeFormat.format(new Date(booking.end))),
      el("p", [clinicLabel(booking.clinic), booking.reason || "Χωρίς αιτιολογία"].filter(Boolean).join(" · ")),
      link("Άνοιγμα στο Cockpit", bookingHref(booking), "link", "right"));
    grid.append(card);
  }
  pane.append(grid, el("p", "Ολοκλήρωσε τον έλεγχο αφού επιβεβαιώσεις ποιες κρατήσεις ισχύουν.", "hint request-hint"));
}

function canCheckChart(row) {
  return row.handled !== null && !context(row)?.possible && bookingsFor(row).length > 0;
}

function planDecision(fact) {
  const sources = {heidi_today: "Heidi", gesy_today: "ΓεΣΥ σήμερα", gesy_previous: "ΓεΣΥ προηγούμενο",
    dia_summary: "Σύνοψη Dia", clinician_edit: "Ιατρική καταγραφή"};
  const certainty = {certain: "", uncertain: "Αβέβαιο", conflicting: "Αντικρουόμενα στοιχεία"};
  const verification = {source_stated: "Καταγραφή από πηγή", clinician_confirmed: ""};
  const roles = Array.isArray(fact.source_roles) ?
    fact.source_roles.slice(0, 3).map(role => Object.hasOwn(sources, role) ? sources[role] : "Μη προσδιορισμένη πηγή") : [];
  const labels = [
    Object.hasOwn(certainty, fact.certainty) ? certainty[fact.certainty] : "Βεβαιότητα μη διαθέσιμη",
    Object.hasOwn(verification, fact.verification) ? verification[fact.verification] : "Επαλήθευση μη διαθέσιμη",
    roles.length ? "Πηγή · " + roles.join(", ") : ""
  ].filter(Boolean);
  const item = el("li", fact.text);
  if (labels.length) item.append(el("small", labels.join(" · "), "hint"));
  return item;
}

async function loadPlan(row, pane, active, signal) {
  pane.textContent = "Έλεγχος σύνδεσης με τον φάκελο…";
  try {
    const slots = bookingsFor(row);
    let patient = "";
    let linked = null;
    for (const booking of slots) {
      const result = await request("/clinical/calendar/visit-brief/chart-read", active, {
        booking_uid: bookingUid(booking), target_date: booking.day
      }, signal);
      if (active !== session || signal.aborted || !pane.isConnected) return;
      const start = Date.parse(booking.start);
      if (result?.mode !== "chart_linked" || typeof result.patient_id !== "string" ||
          !result.patient_id.trim() || (patient && result.patient_id !== patient) ||
          result.booking?.booking_uid !== bookingUid(booking) || !Number.isFinite(start) ||
          Date.parse(result.booking.start_at) !== start) {
        pane.textContent = "Δεν επιβεβαιώθηκε ενιαία σύνδεση με φάκελο για τις σχετικές κρατήσεις.";
        return;
      }
      patient = result.patient_id;
      if (!linked || String(result.latest_visit?.date || "") > String(linked.latest_visit?.date || "")) {
        linked = {...result, slot: booking};
      }
    }
    const plan = linked.latest_visit;
    pane.replaceChildren(el("h3", "Τελευταίο καταγεγραμμένο πλάνο"));
    if (plan?.date) pane.append(el("p", plan.date, "hint"));
    const decisions = (plan?.decisions || []).filter(fact => typeof fact?.text === "string" && fact.text.trim());
    if (decisions.length) {
      const list = el("ul");
      for (const fact of decisions) list.append(planDecision(fact));
      pane.append(list);
    } else pane.append(el("p", "Δεν υπάρχει καταγεγραμμένο πλάνο."));
    const chart = link("Φάκελος", bookingHref(linked.slot), "btn", "folder");
    chart.setAttribute("aria-label", "Φάκελος μέσω επιβεβαιωμένης κράτησης");
    const toolbar = el("div", "", "next-buttons");
    toolbar.append(chart);
    pane.append(toolbar);
  } catch (_) {
    if (active === session && !signal.aborted) pane.textContent = "Το πλάνο δεν είναι διαθέσιμο αυτή τη στιγμή.";
  }
}

function article(row) {
  const entry = el("article", "", "entry");
  const colour=window.CockpitCallColour?.get(row);
  if(colour) { entry.classList.add("request-colour-"+colour); entry.setAttribute("data-call-colour",colour); }
  const grid = el("div", "", "grid-row");
  const done = row.handled === true;
  const checkContainer = el(row.todo_id ? "label" : "div", "", "check");
  if (row.todo_id) {
    const check = el("input");
    check.type = "checkbox";
    check.checked = done;
    check.disabled = saving;
    const label = row.scheduleCheck ? "ελέγχου κρατήσεων" : "αιτήματος";
    check.setAttribute("aria-label", (done ? "Επαναφορά " : "Ολοκλήρωση ") + label + " · " + row.name);
    check.addEventListener("change", () => setHandled(row, !done, check));
    checkContainer.append(check);
  } else {
    checkContainer.className = "no-check";
    decorated(checkContainer, "info", "");
  }
  const contact = el("div", "", "cell contact");
  const avatar = el("span", (row.name || "").trim().split(/\s+/).slice(0,2).map(x=>x[0]).join("").toLocaleUpperCase("el"), "cx-initials");
  avatar.setAttribute("aria-hidden", "true");
  contact.append(el("strong", row.name, "name"));
  const dial = dialFor(row);
  if (dial) contact.append(link(row.phone, dial, "phone", "phone"));
  contact.append(el("div", row.scheduleCheck ? "Έλεγχος κρατήσεων" :
    (row.legacy_notice || row.transfer_notice ? "Ειδοποίηση σύνδεσης" : "Επικοινωνία") +
    " · " + dateFormat.format(new Date(row.logged_at)), "hint"));
  if (!row.todo_id) contact.append(el("p", "Χρειάζεται έλεγχος στη Γραμματεία.", "hint"));
  const topic = el("div", "", "cell request");
  topic.append(el("span", "Αίτημα ή εύρημα", "label"));
  const issues = findings(row);
  const firstSentence = row.narrative?.match(/^.{1,240}?[.!;;](?=\s|$)/su)?.[0];
  const lead = row.legacy_notice ? "Πιθανή ειδοποίηση αναπάντητης σύνδεσης με τον γιατρό" :
    genericSummaries.has(row.summary) && firstSentence ? firstSentence : row.summary;
  if (colour) topic.append(el("p", "Δική σου επιλογή · "+({red:"Προσοχή",amber:"Ενέργεια",blue:"Ενημέρωση"})[colour], "colour-label"));
  if (issues.length) topic.append(el("strong", issues.join(" · "), "topic"));
  if (!row.scheduleCheck) topic.append(el(issues.length ? "p" : "strong", lead || "Δεν καταγράφηκε αίτημα.", issues.length ? "" : "topic"));
  if (row.legacy_notice || row.transfer_notice) {
    topic.append(el("p", "Η ειδοποίηση σύνδεσης δεν προσδιορίζει τι ζήτησε ο καλών.", "hint request-hint"));
  }

  const next = el("div", "", "cell next");
  next.append(el("span", "Επόμενη ενέργεια", "label"),
    el("p", done ? (row.scheduleCheck ? "Ο έλεγχος ολοκληρώθηκε." : "Η επικοινωνία διεκπεραιώθηκε.") : suggestion(row)));
  const buttons = el("div", "", "next-buttons");
  if (dial && !done) buttons.append(link("Κλήση", dial, "btn", "phone"));
  const pane = el("div", "", "pane");
  pane.hidden = true;
  const controls = [];
  let activePlan;
  const toggle = (target, key, label, cls, glyph) => {
    const trigger = button(label, () => {
      activePlan?.abort();
      const show = expanded.get(row) !== key || pane.hidden;
      expanded.delete(row);
      pane.replaceChildren();
      pane.hidden = !show;
      controls.forEach(control => control.setAttribute("aria-expanded", String(show && control === trigger)));
      if (!show) return;
      if (key !== "plan") expanded.set(row, key);
      if (key === "comparison") addComparison(pane, row);
      if (key === "source") addSource(pane, row);
      if (key === "plan") {
        pane.hidden = false;
        const controller = activePlan = new AbortController();
        const active = session;
        if (!active) return;
        const signal = controller.signal;
        const stop = () => controller.abort();
        active.signal.addEventListener("abort", stop, {once: true});
        loadPlan(row, pane, active, signal).finally(() => active.signal.removeEventListener("abort", stop));
        expanded.set(row, key);
      }
    }, cls, glyph);
    trigger.setAttribute("aria-expanded", "false");
    controls.push(trigger);
    target.append(trigger);
    if (expanded.get(row) === key && key !== "plan") {
      trigger.setAttribute("aria-expanded", "true");
      pane.hidden = false;
      if (key === "comparison") addComparison(pane, row);
      if (key === "source") addSource(pane, row);
    } else if (key === "plan" && expanded.get(row) === key) expanded.delete(row);
  };
  if (row.scheduleCheck) toggle(buttons, "comparison", "Σύγκριση ωρών", "btn primary", "compare");
  if (canCheckChart(row)) toggle(buttons, "plan", "Πλάνο", "btn", "note");
  if (!row.scheduleCheck) toggle(topic, "source",
    row.narrative ? "Σύνοψη κλήσης" : "Στοιχεία επικοινωνίας", "link summary-toggle", "down");
  if (buttons.childElementCount) next.append(buttons);
  grid.append(checkContainer, contact, topic, calendarCell(row), next);
  const detail = el("div", "", "cx-request-detail");
  detail.append(grid, pane);
  const title = el("span", "", "cx-request-copy");
  const stamp = dateFormat.format(new Date(row.logged_at));
  title.append(el("strong", row.name), el("small", stamp + " · " +
    (row.scheduleCheck ? "Έλεγχος ωρών" : lead || "Δεν καταγράφηκε αίτημα.")));
  const arrow = el("span", "", "cx-request-arrow");
  const summary = button("", () => {
    if (opened.has(row)) opened.delete(row);
    else opened.add(row);
    sync();
  }, "cx-request-head");
  const colourText=colour ? ({red:"Προσοχή",amber:"Ενέργεια",blue:"Ενημέρωση"})[colour]+" · δική σου επιλογή" : "";
  const sourceIssues=issues.map(issue=>issue==="Σήμανση επείγοντος από τη Γραμματεία" && colour ? "Γραμματεία: ένδειξη προτεραιότητας" : issue);
  summary.append(avatar, title, el("span", [colourText,...sourceIssues].filter(Boolean).join(" · ") || row.types.map(t => categories.get(t)).filter(Boolean).join(" · "), "cx-tag"), arrow);
  function sync() {
    detail.hidden = !opened.has(row);
    summary.setAttribute("aria-expanded", String(!detail.hidden));
    arrow.textContent = detail.hidden ? "Άνοιγμα ›" : "Σύμπτυξη ⌃";
  }
  sync();
  entry.append(summary, detail);
  return entry;
}

function section(key, title, entries, drawEntry, red = false) {
  if (!entries.length) return;
  const block = el("section", "", "section" + (red ? " is-alert" : ""));
  const header = el("div", "", "section-head");
  const heading = el("h2", red ? "" : title);
  if (red) decorated(heading, "flag", title);
  heading.append(el("span", String(entries.length), "badge"));
  const stack = el("div", "", "stack");
  stack.append(...entries.map(drawEntry));
  const toggle = button("", () => {
    if (collapsed.has(key)) collapsed.delete(key);
    else collapsed.add(key);
    sync();
  }, "link");
  const sync = () => {
    stack.hidden = collapsed.has(key);
    toggle.setAttribute("aria-expanded", String(!stack.hidden));
    toggle.textContent = stack.hidden ? "Εμφάνιση" : "Σύμπτυξη";
    toggle.setAttribute("aria-label", toggle.textContent + " · " + title);
  };
  sync();
  header.append(heading, toggle);
  block.append(header, stack);
  root.append(block);
}

function searchText(value) {
  return String(value || "").normalize("NFD").replace(/\p{M}/gu, "").toLocaleLowerCase("el").replace(/ς/g, "σ");
}

function matchesQuery(row) {
  const terms = searchText($("query").value).trim().split(/\s+/);
  const number = (row.phone || "").replace(/\D/g, "");
  const hay = searchText([row.name, row.phone, number, row.summary, row.narrative, row.original,
    ...row.types.map(type => categories.get(type)), ...findings(row), ...bookingsFor(row).map(booking => booking.reason)].join(" "));
  return terms.every(term => hay.includes(term));
}

function draw() {
  const all = [...rows, ...(calendar?.checks || [])];
  const pending = all.filter(row => row.handled !== true);
  const attention = pending.filter(row => findings(row).length);
  const advisory = calendar?.possible_groups || [];
  const byView = {
    open: pending,
    attention,
    identity: pending.filter(matchNeedsIdentity),
    done: all.filter(row => row.handled === true)
  };
  for (const [view] of views) {
    const control = $("views").querySelector('[data-view="' + view + '"]');
    control.setAttribute("aria-pressed", String(selected.view === view));
    control.querySelector(".badge").textContent = coverage ?
      String(byView[view].length + (view === "identity" ? advisory.length : 0)) : "–";
  }
  const matchingRows = byView[selected.view].filter(matchesQuery);
  const matchingGroups = ["open", "identity"].includes(selected.view) ? advisory.filter(row =>
    searchText(row.name + " " + row.day).includes(searchText($("query").value.trim()))) : [];
  // Calendar checks and search context are part of the list; avoid partial counts.
  const countsAvailable = !!coverage && calendarState === "ready";
  for (const control of $("categories").children) {
    const key = control.dataset.category;
    // An unknown handled state could belong to either open or done; do not
    // present an exact status count for a category affected by that uncertainty.
    const uncertain = rows.some(row => row.handled === null && matchesQuery(row) &&
      (selected.view !== "attention" || findings(row).length > 0) &&
      (key === "all" || row.types.includes(key)));
    const count = countsAvailable && !uncertain ? String(matchingRows.filter(row =>
      key === "all" || row.types.includes(key)).length +
      (selected.view === "identity" && ["all", "appointment"].includes(key) ? matchingGroups.length : 0)) : "–";
    control.setAttribute("aria-pressed", String(key === selected.category));
    control.querySelector(".category-count").textContent = count;
    const option = $("mobileCategory").querySelector('option[value="' + key + '"]');
    option.textContent = (key === "all" ? "Όλες οι κατηγορίες" : categories.get(key)) + " · " + count;
  }
  $("mobileCategory").value = selected.category;
  $("calendar-status").textContent = coverage ? ({
    loading: "Έλεγχος ημερολογίου…",
    unavailable: "Το ημερολόγιο δεν απάντησε",
    ready: calendar ? "Ημερολόγιο · Έλεγχος " + dateFormat.format(new Date(calendar.fetched_at)) : ""
  })[calendarState] || "" : "";
  $("refresh").disabled = saving;
  root.replaceChildren();
  $("results").textContent = "";
  $("columns").hidden = !coverage;
  if (!coverage) return;
  const order = $("sort").value;
  const compare = (a, b) => order === "name" ? collator.compare(a.name, b.name) :
    (order === "oldest" ? 1 : -1) * (Date.parse(a.logged_at) - Date.parse(b.logged_at));
  const filtered = matchingRows.filter(row =>
    selected.category === "all" || row.types.includes(selected.category)).sort(compare);
  const flagged = selected.view === "done" ? [] : filtered.filter(row => findings(row).length);
  const priority=row=>{const c=window.CockpitCallColour?.get(row);return c ? c==="red" : !!row.urgent;};
  flagged.sort((a, b) => Number(priority(b)) - Number(priority(a)) ||
    Number(b.scheduleCheck || false) - Number(a.scheduleCheck || false));
  section("attention", views.get("attention"), flagged, article, true);
  const rest = filtered.filter(row => !flagged.includes(row));
  if (order === "groups") {
    for (const [key, title] of categories) {
      if (key !== "all") section(key, title, rest.filter(row =>
        (selected.category === "all" ? row.types[0] : selected.category) === key), article);
    }
  } else section("ordered", views.get(selected.view), rest, article);
  if (["open", "identity"].includes(selected.view) && ["all", "appointment"].includes(selected.category)) {
    section("identity", "Έλεγχος ταυτότητας στο πρόγραμμα", matchingGroups, group => {
      const div = el("div", "", "identity-row");
      div.append(el("strong", group.name), el("p", dayFormat.format(new Date(group.day + "T12:00:00Z")) +
        " · " + group.count + " εγγραφές με το ίδιο όνομα. Χρειάζεται επιβεβαίωση ταυτότητας.", "hint"));
      return div;
    });
  }
  if (!root.childElementCount) {
    const empty = el("div", "", "blank");
    empty.append(el("h2", "Κανένα αίτημα σε αυτή την προβολή"));
    if (selected.category !== "all" || $("query").value) {
      empty.append(button("Καθαρισμός φίλτρων", () => {
        selected.category = "all";
        $("query").value = "";
        draw();
        $("query").focus();
      }));
    }
    root.append(empty);
  }
}

for (const [view, title] of views) {
  const item = button(title, () => {selected.view = view; draw();}, "tab", view === "attention" ? "flag" : null);
  item.dataset.view = view;
  item.append(el("span", "", "badge"));
  $("views").append(item);
}
for (const [key, title] of categories) {
  const item = button(title, () => {selected.category = key; draw();}, "filter");
  item.dataset.category = key;
  item.append(document.createTextNode(" "), el("span", "–", "category-count"));
  $("categories").append(item);
  const option = el("option", key === "all" ? "Όλες οι κατηγορίες" : title);
  option.value = key;
  $("mobileCategory").append(option);
}
$("mobileCategory").addEventListener("change", event => {selected.category = event.target.value; draw();});
$("query").addEventListener("input", draw);
$("sort").addEventListener("change", draw);
$("refresh").addEventListener("click", () => load({keepSearch: true}));
document.addEventListener("keydown", event => {
  if (event.key === "/" && !event.ctrlKey && !event.metaKey && !event.altKey &&
      !event.target.matches("input, textarea, select, [contenteditable]")) {
    event.preventDefault();
    $("query").focus();
  }
});
window.addEventListener("clinical:authenticated", () => load());
window.addEventListener("clinical:unauthenticated", () => invalidate("Απαιτείται σύνδεση στο Cockpit."));
window.addEventListener("pagehide", () => invalidate());
window.addEventListener("pageshow", event => {if (event.persisted) load();});
load();
})();
