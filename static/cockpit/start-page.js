(() => {
  "use strict";

  // This preference contains only one allowlisted page id. It never stores a
  // credential, patient, appointment, message, case or selected record.
  const STORAGE_KEY = "clinical-excellence.start-page.v1";
  const pages = Object.freeze({
    day: Object.freeze({label: "Ημέρα μου", href: "/static/cockpit/?view=day"}),
    calendar: Object.freeze({label: "Εβδομαδιαίο ημερολόγιο", href: "/static/clinical-calendar/"}),
    inbox: Object.freeze({label: "Κλινικά εισερχόμενα", href: "/static/cockpit/#icloud-mail"}),
    cases: Object.freeze({label: "Περιστατικά ιατρείου", href: "/static/cockpit/#office-cases"}),
  });

  const valid = value => typeof value === "string" && Object.hasOwn(pages, value);

  function read() {
    try {
      const value = window.localStorage?.getItem(STORAGE_KEY);
      return valid(value) ? value : "day";
    } catch (_) {
      return "day";
    }
  }

  function write(value) {
    if (!valid(value)) return false;
    try {
      window.localStorage?.setItem(STORAGE_KEY, value);
      if (window.localStorage?.getItem(STORAGE_KEY) !== value) return false;
    } catch (_) {
      return false;
    }
    window.dispatchEvent?.(new CustomEvent("cockpit:start-page-changed", {detail:{value}}));
    return true;
  }

  function current() {
    const path = window.location?.pathname || "";
    if (path === "/static/clinical-calendar/" || path === "/static/clinical-calendar/index.html")
      return "calendar";
    if (path !== "/static/cockpit/" && path !== "/static/cockpit/index.html") return null;
    if (window.location.hash === "#icloud-mail") return "inbox";
    if (window.location.hash === "#office-cases") return "cases";
    if (window.location.hash || new URLSearchParams(window.location.search).has("chart")) return null;
    const main = document.getElementById("doctorMainView");
    const home = document.getElementById("visitWorkspaceHome");
    if ((main && main.hidden) || (home && home.hidden)) return null;
    return "day";
  }

  const href = value => pages[valid(value) ? value : read()].href;
  const label = value => pages[valid(value) ? value : read()].label;

  // Appearance only. Without an individual staff identity, use this browser profile.
  const layoutKeys = ["nav","dayDecisions","dayWork","briefDecisions","briefWork"];
  const layoutPrefix = actor => actor?.principal_id && ["clinician","secretary"].includes(actor.staff_role)
    ? "clinical-excellence.layout.v1." + encodeURIComponent(actor.principal_id) + "." : "clinical-excellence.layout.v1.browser.";

  function readLayout(prefix) {
    const choices = new Map();
    if (prefix) {
      try {
        for (const key of layoutKeys) {
          const value = window.localStorage.getItem(prefix + key);
          if (value === "0" || value === "1") choices.set(key, value === "1");
        }
      } catch (_) { /* Page-local fallback. */ }
    }
    return choices;
  }

  function writeLayout(prefix,key,folded) {
    if (!prefix || !layoutKeys.includes(key) || typeof folded !== "boolean") return;
    try { window.localStorage.setItem(prefix + key,folded ? "1" : "0"); }
    catch (_) { /* Page-local fallback. */ }
  }

  window.CockpitStartPage = Object.freeze({
    layoutPrefix, readLayout, writeLayout,
    key: STORAGE_KEY,
    read,
    write,
    current,
    href,
    label,
    values: Object.freeze(Object.keys(pages)),
  });

  // Only the generic Cockpit entry follows the preference. Direct links and
  // selected clinical states remain untouched. The allowlist prevents an
  // arbitrary stored string from becoming a navigation target.
  const path = window.location?.pathname || "";
  const genericEntry = (path === "/static/cockpit/" || path === "/static/cockpit/index.html") &&
    !window.location.search && !window.location.hash;
  const preferred = read();
  if (genericEntry && preferred !== "day") window.location.replace(pages[preferred].href);
})();
