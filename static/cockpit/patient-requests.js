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
    ["prescription", "Συνταγές"], ["referral", "Φυσιοθεραπεία"], ["results", "Αποτελέσματα"],
    ["medication", "Ερωτήσεις αγωγής"], ["documents", "Έγγραφα"], ["appointment", "Ραντεβού"],
    ["callback", "Επανακλήσεις"], ["message", "Μηνύματα"]
  ];
  const date = new Intl.DateTimeFormat("el-CY", {
    timeZone: "Asia/Nicosia", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false
  });
  let rows = [];
  let coverage = null;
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
      const receipt = await request(source + "/handled", ticket, {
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

  function drawRow(row) {
    const item = node("li", "", "pr-row");
    const checkLabel = node("label", "", "pr-check");
    const check = node("input");
    check.type = "checkbox";
    check.checked = row.handled === true;
    check.disabled = saving || !row.todo_id;
    check.dataset.rowIndex = String(rows.indexOf(row));
    check.setAttribute("aria-label", (done ? "Επαναφορά αιτήματος" : "Διεκπεραίωση αιτήματος") + " · " + row.name);
    check.addEventListener("change", () => void setHandled(row, check.checked, check));
    checkLabel.append(check);

    const details = node("details", "", "pr-details");
    const summary = node("summary", "", "pr-summary");
    const who = node("span", "", "pr-person");
    who.append(node("strong", row.name), node("span", date.format(new Date(row.logged_at)), "pr-time"));
    const calendar = row.booking_confirmed ? "Επιβεβαιωμένη κράτηση" : "—";
    summary.append(who, node("span", row.summary, "pr-preview"), node("span", calendar, "pr-calendar"));
    const evidence = node("div", "", "pr-evidence");
    evidence.append(node("p", row.summary));
    const links = node("div", "", "pr-links");
    if (/^\+?[0-9 ()-]{5,40}$/.test(row.phone)) {
      const dialTarget = row.phone.replace(/[^0-9+]/g, "");
      if (dialTarget.replace(/\D/g, "").length >= 5) {
        const call = node("a", "Κλήση · " + row.phone);
        call.href = "tel:" + dialTarget;
        links.append(call);
      }
    }
    const original = node("a", "Άνοιγμα στη Γραμματεία");
    original.href = reception;
    original.target = "_blank";
    original.rel = "noopener noreferrer";
    links.append(original);
    evidence.append(links);
    if (!row.todo_id) evidence.append(node("p", "Η ταυτότητα του αιτήματος χρειάζεται επιβεβαίωση στη Γραμματεία."));
    details.append(summary, evidence);
    item.append(checkLabel, details);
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
    count.textContent = coverage === "ambiguous_identity" ? "Αριθμός μη διαθέσιμος" :
      coverage ? open + (open === 1 ? " εκκρεμές" : " εκκρεμή") : "";
    history.textContent = done ? "Πίσω στα εκκρεμή" :
      "Διεκπεραιωμένα " + rows.filter(row => row.handled === true).length;
    history.setAttribute("aria-pressed", String(done));
    for (const button of filters.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.kind === category));
      button.disabled = saving || !coverage;
    }
    history.disabled = saving || !coverage;
    close.disabled = saving;
    list.replaceChildren();
    if (!coverage) return;
    const matching = rows.filter(row => (row.handled === true) === done &&
      (category === "all" || row.types.includes(category)));
    if (!matching.length) {
      list.append(node("p", done ? "Κανένα διεκπεραιωμένο αίτημα σε αυτή την επιλογή." : "Καμία εκκρεμότητα σε αυτή την επιλογή."));
      return;
    }
    const prioritized = done ? [] : matching.filter(row => row.urgent);
    const other = matching.filter(row => done || !row.urgent);
    group("Επείγοντα", prioritized, true);
    for (const [kind, label] of categories) {
      group(label, other.filter(row => (category === "all" ? row.types[0] : category) === kind));
    }
  }

  for (const [kind, label] of [["all", "Όλα"], ...categories]) {
    const button = node("button", label, "pr-filter");
    button.type = "button";
    button.dataset.kind = kind;
    button.addEventListener("click", () => { category = kind; status.textContent = ""; draw(); });
    filters.append(button);
  }
  history.addEventListener("click", () => { done = !done; status.textContent = ""; draw(); });
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("cancel", event => { if (saving) event.preventDefault(); });
  dialog.addEventListener("close", () => {
    epoch++;
    rows = [];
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
    } catch (_) {
      if (ticket !== epoch || !dialog.open) return;
      status.textContent = "Τα αιτήματα της Γραμματείας δεν είναι διαθέσιμα.";
    }
  }

  window.CockpitPatientRequests = {open};
})();
