(() => {
  "use strict";
  const dialog = document.getElementById("patientRequestsDialog");
  if (!dialog) return;
  const list = document.getElementById("patientRequestsList");
  const filters = document.getElementById("patientRequestsFilters");
  const count = document.getElementById("patientRequestsCount");
  const status = document.getElementById("patientRequestsStatus");
  const history = document.getElementById("patientRequestsHistory");
  const close = document.getElementById("patientRequestsClose");
  const source = "/clinical/reception-calls/requests";
  const reception = "https://ortho-reception-backend-v2.onrender.com/dashboard";
  const categories = [
    ["prescription", "Συνταγές"], ["osteoporosis", "Οστεοπόρωση"], ["referral", "Παραπεμπτικά"], ["results", "Αποτελέσματα"],
    ["medication", "Ερωτήσεις αγωγής"], ["documents", "Έγγραφα"], ["appointment", "Ραντεβού"],
    ["callback", "Επανακλήσεις"], ["message", "Μηνύματα"]
  ];
  const date = new Intl.DateTimeFormat("el-CY", {
    timeZone: "Asia/Nicosia", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false
  });
  const time = new Intl.DateTimeFormat("el-CY", {timeZone: "Asia/Nicosia", hour: "2-digit", minute: "2-digit", hour12: false});
  let rows = [];
  let coverage = null;
  let calendar = null;
  let calendarState = "loading";
  let category = "all";
  let done = false;
  let epoch = 0;
  let saving = false;
  let changed = false;
  let opener = null;

  function node(tag, value, className) {
    const element = document.createElement(tag);
    if (value) element.textContent = value;
    if (className) element.className = className;
    return element;
  }

  async function request(url, ticket, options = {}) {
    const response = await fetch(url, {
      credentials: "same-origin", cache: "no-store",
      headers: {"Accept": "application/json", "Content-Type": "application/json"},
      ...options
    });
    if (ticket === epoch && dialog.open && (response.status === 401 || response.status === 403)) {
      window.dispatchEvent(new Event("clinical:unauthenticated"));
    }
    if (!response.ok) throw new Error("Reception request unavailable");
    return response.json();
  }

  async function setHandled(row, desired, checkbox) {
    const ticket = epoch;
    saving = true;
    close.disabled = history.disabled = true;
    for (const button of filters.querySelectorAll("button")) button.disabled = true;
    checkbox.checked = row.handled;
    for (const control of list.querySelectorAll("input")) control.disabled = true;
    status.textContent = "Καταχώριση στη Γραμματεία…";
    try {
      const receipt = await request(source + (row.scheduleCheck ? "/context/handled" : "/handled"), ticket, {
        method: "POST", body: JSON.stringify({todo_id: row.todo_id, handled: desired})
      });
      if (ticket !== epoch || !dialog.open) return;
      if (receipt?.todo_id !== row.todo_id || receipt.handled !== desired) throw new Error("Invalid receipt");
      row.handled = desired;
      changed = true;
      status.textContent = desired ? "Το αίτημα διεκπεραιώθηκε." : "Το αίτημα επανήλθε στις εκκρεμότητες.";
    } catch (_) {
      if (ticket !== epoch || !dialog.open) return;
      status.textContent = "Η αλλαγή δεν επιβεβαιώθηκε. Το αίτημα παραμένει στη λίστα.";
    } finally {
      if (ticket === epoch && dialog.open) {
        saving = false;
        const index = Number(checkbox.dataset.rowIndex);
        draw();
        const remaining = Array.from(list.querySelectorAll("input:not(:disabled)"));
        const next = remaining.find(input => Number(input.dataset.rowIndex) >= index) || remaining.at(-1);
        (next || history).focus();
      }
    }
  }

  const actions = {
    osteoporosis: "Έλεγξε τι ζητήθηκε για τη θεραπεία και αν υπάρχει σχετική επίσκεψη.",
    prescription: "Έλεγξε την τελευταία συνταγή και την ημερομηνία που τη χρειάζεται ο ασθενής.",
    referral: "Έλεγξε το παραπεμπτικό και όσα απομένουν πριν απαντήσεις.",
    results: "Βρες την εξέταση που αναφέρει ο καλών και επικοινώνησε για το αποτέλεσμα.",
    medication: "Έλεγξε την καταγεγραμμένη αγωγή πριν απαντήσεις στην ερώτηση.",
    documents: "Έλεγξε ποιο έγγραφο ζητήθηκε και αν έχει ήδη εκδοθεί.",
    appointment: "Σύγκρινε το αίτημα με το πρόγραμμα και επιβεβαίωσε την ώρα με τον καλούντα.",
    callback: "Επέστρεψε την κλήση.",
    message: "Διάβασε το μήνυμα και απάντησε στον καλούντα."
  };

  function findings(row) {
    const match = calendar?.matches?.[row.todo_id];
    const items = [];
    if (row.scheduleCheck) return ["Πολλαπλές κρατήσεις την ίδια ημέρα"];
    if (row.delivery_issue) items.push("Η παράδοση του μηνύματος χρειάζεται επιβεβαίωση");
    if (row.urgent) items.push("Σήμανση επείγοντος από τη Γραμματεία");

    if (row.types.includes("appointment") && match?.reference_issue) items.push(match.reference_issue);
    if (row.incomplete_booking) items.push("Εκκρεμεί η διευθέτηση ραντεβού");
    if (row.repeat > 1) items.push(row.repeat + " ανοιχτά αιτήματα με το ίδιο περιεχόμενο");
    return items;
  }

  function suggestion(row, match) {
    if (row.scheduleCheck) return "Έλεγξε αν ισχύουν όλες οι κρατήσεις πριν αλλάξεις το πρόγραμμα.";
    if (row.types.includes("appointment") && match?.reference_issue) return "Σύγκρινε το αρχικό μήνυμα με την κράτηση πριν επιβεβαιώσεις ώρα.";
    if (row.delivery_issue) return "Έλεγξε στη Γραμματεία αν έφτασε το μήνυμα πριν το προωθήσεις ξανά.";
    if (row.legacy_notice) return "Έλεγξε στη Γραμματεία αν χρειάζεται επανάκληση.";
    if (row.transfer_notice && row.types[0] === "callback") return "Επέστρεψε την κλήση και διευκρίνισε τον λόγο επικοινωνίας.";
    if (row.repeat > 1) return "Έλεγξε αν δόθηκε απάντηση στην προηγούμενη επικοινωνία και κάλεσε για την εκκρεμότητα.";
    return actions[row.types[0]] || actions.message;
  }

  function drawRow(row) {
    const item = node("li", "", "pr-row");
    item.dataset.viewKey = row.todo_id || "visible-" + rows.indexOf(row);
    const control = node("div", "", "pr-check");
    if (row.todo_id) {
      const check = node("input");
      check.type = "checkbox";
      check.checked = row.handled === true;
      check.disabled = saving;
      check.dataset.rowIndex = String(rows.indexOf(row));
      const actionLabel = row.scheduleCheck ? (done ? "Επαναφορά ελέγχου" : "Ολοκλήρωση ελέγχου κρατήσεων") :
        (done ? "Επαναφορά αιτήματος" : "Διεκπεραίωση αιτήματος");
      check.setAttribute("aria-label", actionLabel + " · " + row.name);
      check.addEventListener("change", () => void setHandled(row, check.checked, check));
      control.append(check);
    }
    const content = node("div", "", "pr-content");
    const who = node("div", "", "pr-person");
    who.append(node("strong", row.name), node("span", date.format(new Date(row.logged_at)), "pr-time"));
    const match = row.scheduleCheck ? {bookings: row.bookings, duplicate_days: [row.day]} : calendar?.matches?.[row.todo_id];
    const summary = row.legacy_notice ? "Πιθανή ειδοποίηση αναπάντητης σύνδεσης με τον γιατρό" : row.summary;
    const reasons = done ? [] : findings(row);
    content.append(who);
    if (reasons.length) content.append(node("p", reasons.join(" · "), "pr-finding"));
    if (!row.scheduleCheck) {
      const generic = ["Αίτημα επικοινωνίας", "Αίτημα τηλεφωνικής επικοινωνίας", "Εκκρεμές αίτημα ραντεβού"].includes(summary);
      const lead = row.narrative?.match(/^.{1,240}?[.!;;](?=\s|$)/su)?.[0];
      content.append(node("p", generic && lead ? lead : summary, "pr-preview"));
    }
    if (!done) content.append(node("p", suggestion(row, match), "pr-action"));
    if (row.transfer_notice || row.legacy_notice) content.append(node("p", "Η ειδοποίηση σύνδεσης δεν προσδιορίζει τι ζήτησε ο καλών.", "pr-note"));
    if (match?.bookings.length) {
      const bookings = node("div", "", "pr-bookings");
      for (const booking of match.bookings) {
        const clinic = {limassol: "Λεμεσός", evrychou: "Ευρύχου"}[booking.clinic] || "";
        const link = node("a", "", "pr-slot");
        link.append(node("strong", date.format(new Date(booking.start)) + "–" + time.format(new Date(booking.end))));
        if (clinic || booking.reason) link.append(node("span", [clinic, booking.reason].filter(Boolean).join(" · ")));
        const arrow = node("span", "↗");
        arrow.setAttribute("aria-hidden", "true");
        link.append(arrow);
        const url = new URL("/static/cockpit/", location.origin);
        url.searchParams.set("booking", booking.uid.startsWith("cal.com:") ? booking.uid : "cal.com:" + booking.uid);
        url.searchParams.set("booking_date", booking.day);
        link.href = url.href;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        bookings.append(link);
      }
      content.append(bookings);
    } else if (row.booking_confirmed || match?.possible || row.types.includes("appointment")) {
      const note = row.booking_confirmed ? "Η Γραμματεία κατέγραψε επιβεβαιωμένη κράτηση." :
        match?.possible ? "Πιθανή αντιστοίχιση ονόματος. Χρειάζεται επιβεβαίωση ταυτότητας." :
        calendarState === "ready" ? "Δεν τεκμηριώθηκε αντιστοίχιση στο διαθέσιμο πρόγραμμα." : "";
      if (note) content.append(node("p", note, "pr-note"));
    }
    const links = node("div", "", "pr-links");
    if (/^\+?[0-9 ()-]{5,40}$/.test(row.phone || "")) {
      const dial = row.phone.replace(/[^0-9+]/g, "");
      if (dial.replace(/\D/g, "").length >= 5) {
        const call = node("a", "Κλήση " + row.phone, "pr-dial");
        call.href = "tel:" + dial;
        links.append(call);
      }
    }
    if (!row.todo_id) links.append(node("span", "Η διεκπεραίωση χρειάζεται ταυτοποίηση στη Γραμματεία.", "pr-note"));
    if (links.childNodes.length) content.append(links);
    const details = node("details", "", "pr-details");
    details.append(node("summary", row.narrative ? "Σύνοψη κλήσης και αρχικό μήνυμα" : "Στοιχεία επικοινωνίας"));
    if (row.narrative) {
      details.append(node("strong", "Σύνοψη κλήσης"), node("p", row.narrative));
    }
    if (row.original || row.legacy_notice) {
      details.append(node("strong", "Καταγεγραμμένο μήνυμα"), node("p", row.original || row.summary));
    }
    const original = node("a", "Άνοιγμα Γραμματείας");
    original.href = reception;
    original.target = "_blank";
    original.rel = "noopener noreferrer";
    details.append(original);
    if (!row.scheduleCheck) content.append(details);
    item.append(control, content);
    return item;
  }

  function group(label, entries, urgent = false) {
    if (!entries.length) return;
    const section = node("section", "", urgent ? "pr-group pr-urgent" : "pr-group");
    const heading = node("h3", label);
    heading.append(node("span", String(entries.length), "pr-group-count"));
    const items = node("ul", "", "pr-rows");
    for (const row of entries) items.append(drawRow(row));
    section.append(heading, items);
    list.append(section);
  }

  function draw() {
    const open = rows.filter(row => row.handled === false).length;
    const uncertain = rows.filter(row => row.handled === null).length;
    count.textContent = coverage ? open + (open === 1 ? " εκκρεμές" : " εκκρεμή") +
      (uncertain ? " · " + uncertain + " για επιβεβαίωση" : "") : "";
    const checks = calendar?.checks || [];
    const openChecks = checks.filter(row => !row.handled).length;
    if (openChecks) count.textContent += " · " + openChecks + (openChecks === 1 ? " έλεγχος κρατήσεων" : " έλεγχοι κρατήσεων");
    history.textContent = done ? "Πίσω στα εκκρεμή" :
      "Διεκπεραιωμένα " + (rows.filter(row => row.handled === true).length + checks.filter(row => row.handled).length);
    history.setAttribute("aria-pressed", String(done));
    for (const button of filters.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.kind === category));
      button.disabled = saving || !coverage || (done && button.dataset.kind === "attention");
    }
    history.disabled = saving || !coverage;
    close.disabled = saving;
    list.replaceChildren();
    if (!coverage) return;
    const sourceNote = document.getElementById("patientRequestsCalendar");
    if (sourceNote) sourceNote.textContent = calendarState === "loading" ? "Έλεγχος ημερολογίου…" :
      calendarState === "unavailable" ? "Το ημερολόγιο δεν απάντησε. Τα αιτήματα είναι διαθέσιμα." :
      "Ημερολόγιο · έλεγχος " + date.format(new Date(calendar.fetched_at));
    const matching = rows.filter(row => (row.handled === true) === done &&
      (category === "all" || (category === "attention" ? !done && findings(row).length : row.types.includes(category))));
    const selectedChecks = ["all", "attention", "appointment"].includes(category) ? checks.filter(row => row.handled === done) : [];
    const advisory = !done && ["all", "appointment"].includes(category) ? calendar?.possible_groups || [] : [];
    if (!matching.length && !selectedChecks.length && !advisory.length) {
      list.append(node("p", done ? "Κανένα διεκπεραιωμένο αίτημα σε αυτή την επιλογή." : "Καμία εκκρεμότητα σε αυτή την επιλογή."));
      return;
    }
    const prioritized = done ? [] : matching.filter(row => findings(row).length).sort((a, b) => Number(b.urgent) - Number(a.urgent) || Number(!!calendar?.matches?.[b.todo_id]?.duplicate_days.length) - Number(!!calendar?.matches?.[a.todo_id]?.duplicate_days.length));
    const other = matching.filter(row => done || !findings(row).length);
    const urgent = prioritized.filter(row => row.urgent);
    group("Χρειάζεται προσοχή", [...urgent, ...selectedChecks.filter(() => !done), ...prioritized.filter(row => !row.urgent)], true);
    if (done) group("Έλεγχοι κρατήσεων", selectedChecks);
    for (const [kind, label] of categories) {
      group(label, other.filter(row => (category === "all" ? row.types[0] : category) === kind));
    }
    if (advisory.length) {
      const section = node("section", "", "pr-group");
      section.append(node("h3", "Έλεγχος ταυτότητας στο πρόγραμμα"));
      for (const entry of advisory) section.append(node("p", entry.name + " · " + entry.day +
        " · " + entry.count + " εγγραφές με το ίδιο όνομα. Τα στοιχεία επικοινωνίας δεν αρκούν για ταυτοποίηση.", "pr-note"));
      list.append(section);
    }
  }

  for (const [kind, label] of [["all", "Όλα"], ["attention", "Χρειάζεται προσοχή"], ...categories]) {
    const button = node("button", label, "pr-filter");
    button.type = "button";
    button.dataset.kind = kind;
    button.addEventListener("click", () => { category = kind; status.textContent = ""; draw(); });
    filters.append(button);
  }
  history.addEventListener("click", () => { done = !done; if (category === "attention") category = "all"; status.textContent = ""; draw(); });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => { if (saving) event.preventDefault(); });
  dialog.addEventListener("close", () => {
    epoch++;
    calendar = null;
    calendarState = "loading";
    rows = [];
    document.getElementById("patientRequestsCalendar").textContent = "";
    coverage = null;
    saving = false;
    status.textContent = "";
    draw();
    if (changed) window.CockpitHomeAttention?.refresh(false);
    if (opener?.isConnected && !opener.closest("[hidden]")) opener.focus();
    changed = false;
    opener = null;
  });
  window.addEventListener("clinical:unauthenticated", () => { if (dialog.open) dialog.close(); });

  async function open() {
    if (dialog.open || window.CockpitSynthetic === true) return;
    opener = document.activeElement;
    const ticket = ++epoch;
    rows = [];
    coverage = null;
    category = "all";
    calendar = null;
    calendarState = "loading";
    document.getElementById("patientRequestsCalendar").textContent = "";
    done = saving = changed = false;
    draw();
    status.textContent = "Φόρτωση αιτημάτων από τη Γραμματεία…";
    dialog.showModal();
    try {
      const data = await request(source, ticket);
      if (ticket !== epoch || !dialog.open) return;
      if (data?.source !== "reception_requests" ||
          !["ambiguous_identity", "known_reception_requests"].includes(data.coverage) ||
          !Array.isArray(data.requests)) throw new Error("Invalid Reception requests");
      rows = data.requests;
      coverage = data.coverage;
      status.textContent = "";
      draw();
      try {
        const context = await request(source + "/context", ticket);
        if (ticket !== epoch || !dialog.open) return;
        for (const check of context.checks) {
          check.scheduleCheck = true;
          check.logged_at = check.bookings[0].start;
          check.types = ["appointment"];
        }
        calendar = context;
        calendarState = "ready";
      } catch (_) {
        if (ticket !== epoch || !dialog.open) return;
        calendarState = "unavailable";
      }
      if (!saving) {
        const expanded = new Set(Array.from(list.querySelectorAll("details[open]"),
          detail => detail.closest(".pr-row").dataset.viewKey));
        const active = document.activeElement;
        const activeRow = active?.closest(".pr-row")?.dataset.viewKey;
        const scroll = dialog.scrollTop;
        draw();
        for (const item of list.querySelectorAll(".pr-row")) {
          const key = item.dataset.viewKey;
          const detail = item.querySelector("details");
          if (detail && expanded.has(key)) detail.open = true;
          if (key === activeRow) {
            const target = active.tagName === "A" ? Array.from(item.querySelectorAll("a")).find(a => a.href === active.href) :
              item.querySelector(active.tagName.toLowerCase());
            target?.focus({preventScroll: true});
          }
        }
        dialog.scrollTop = scroll;
      }
    } catch (_) {
      if (ticket !== epoch || !dialog.open) return;
      status.textContent = "Τα αιτήματα της Γραμματείας δεν είναι διαθέσιμα.";
    }
  }

  window.CockpitPatientRequests = {open};
})();
