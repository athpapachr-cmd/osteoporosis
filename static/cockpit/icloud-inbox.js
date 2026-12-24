/* Live iCloud Mail viewer: read-only, alias-scoped, never a patient chart owner. */
(() => {
  "use strict";
  const triage=window.CockpitIcloudTriage;
  const $ = id => document.getElementById(id);
  const view = $("doctorIcloudInboxView");
  if (!view) return;
  // Only enumerated, PHI-free diagnostic codes can appear in the clinician UI.
  const stageText = Object.freeze({
    CONFIG_DISABLED: "Η ανάγνωση iCloud είναι απενεργοποιημένη.",
    CONFIG_MISSING: "Λείπει υποχρεωτική ρύθμιση iCloud στον server.",
    TLS_CONNECTION_FAILED: "Απέτυχε η ασφαλής σύνδεση TLS με τον IMAP server.",
    IMAP_AUTH_FAILED: "Απέτυχε το στάδιο IMAP LOGIN. Δεν έχει επιβεβαιωθεί αν η αιτία είναι τα διαπιστευτήρια ή η επικοινωνία.",
    INBOX_SELECT_FAILED: "Απέτυχε το στάδιο ανοίγματος του INBOX. Δεν έχει επιβεβαιωθεί αν ο server αρνήθηκε το αίτημα ή διακόπηκε η επικοινωνία.",
    UIDVALIDITY_OR_UIDNEXT_FAILED: "Δεν επιστράφηκαν έγκυρα UID στοιχεία θυρίδας.",
    IMAP_SEARCH_FAILED: "Απέτυχε η περιορισμένη IMAP αναζήτηση.",
    IMAP_FLAGS_FETCH_FAILED: "Απέτυχε η ανάγνωση της κατάστασης αναγνωσμένου/μη αναγνωσμένου στο IMAP.",
    IMAP_HEADER_FETCH_FAILED: "Απέτυχε η ανάγνωση κεφαλίδων IMAP.",
    IMAP_MESSAGE_FETCH_FAILED: "Απέτυχε η ανάγνωση επιλεγμένου μηνύματος.",
    IMAP_UNEXPECTED_FAILURE: "Απρόβλεπτη τεχνική αποτυχία της πηγής IMAP."
  });
  const stageLabel = code => typeof code === "string" &&
    Object.prototype.hasOwnProperty.call(stageText, code)
      ? stageText[code] + " [" + code + "]" : null;
  window.CockpitIcloudStageMessage = stageLabel;
  // Local role is a UX hint for blocking iCloud reads, not proof of a live
  // secretary session. Only the protected staff endpoint confirms that claim.
  const secretaryIcloudSession=()=>window.CockpitStaffRole==="secretary";
  async function verifiedStaffRole(){
    try{
      const response=await fetch("/clinical/staff-session",{
        credentials:"same-origin",cache:"no-store",
        headers:{"Accept":"application/json"}
      });
      if(response.status===401||response.status===403)return "invalid";
      if(!response.ok)return "unknown";
      const actor=await response.json();
      return actor?.staff_role==="secretary"||actor?.staff_role==="clinician"
        ?actor.staff_role:"unknown";
    }catch(_){return "unknown";}
  }
  function secretaryIcloudNotice(){
    $("doctorIcloudInboxState").textContent=
      "Τα iCloud email απαιτούν σύνδεση ιατρού. Η σύνδεση γραμματείας παραμένει ενεργή.";
  }
  function staffStatusUnavailable(){
    $("doctorIcloudInboxState").textContent=
      "Δεν επιβεβαιώθηκε η συνεδρία προσωπικού [STAFF_SESSION_UNVERIFIED]. "+
      "Δεν εμφανίζονται email ασθενών.";
  }
  const state = {active:false, epoch:0, selection:0, id:null, items:[], controller:null,
    view:"clinical",
    pages:[null], pageIndex:0, nextCursor:null, skipped:0, coverageComplete:false,
    latest:null, latestAt:0, projection:null, listProjection:null, detail:null, updatingId:null, categoriesKnown:true, manager:false};
  const el = (tag, cls, value) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (value !== undefined) node.textContent = String(value);
    return node;
  };
  const current = ticket => state.active && !view.hidden && state.epoch === ticket;
  function emptySelection() {
    if (!state.active || view.hidden) return;
    $("doctorIcloudInboxDetails").replaceChildren(el("p", "clinical-inbox-empty-detail",
      "Επίλεξε ένα μήνυμα από τη λίστα για να δεις το περιεχόμενό του. Η προβολή δεν αλλάζει την κατάστασή του στο iCloud."));
  }
  let topic="";
  function clear(purgeCache=false) {
    topic="";$("deskMailTypes")?.replaceChildren();
    state.epoch++;
    state.selection++;
    state.controller?.abort();
    state.controller = null;
    state.id = null;
    state.projection=null;
    state.listProjection=null;state.detail=null;state.updatingId=null;state.categoriesKnown=true;state.manager=false;
    state.items = [];
    state.pages = [null];state.pageIndex = 0;state.nextCursor = null;
    state.skipped = 0;state.coverageComplete = false;
    $("doctorIcloudInboxRows").replaceChildren();
    $("doctorIcloudInboxDetails").replaceChildren();
    $("doctorIcloudInboxDetails").removeAttribute("aria-busy");
    $("doctorIcloudInboxState").textContent = "";
    $("doctorIcloudInboxShown").textContent = "";
    if ($("doctorIcloudPageSummary")) {
      $("doctorIcloudPageSummary").replaceChildren();
      $("doctorIcloudPageSummary").hidden = true;
    }
    if(purgeCache)$("doctorIcloudTriageNotice")?.replaceChildren();
    $("doctorIcloudReviewNotice")?.replaceChildren();
    if(purgeCache){state.latest=null;state.latestAt=0;}
  }
  function close(purgeCache=false) {
    clear(purgeCache === true);
    state.active = false;
    view.hidden = true;
  }
  const validItem = row => row && /^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(row.id) &&
    typeof row.subject === "string" && typeof row.from === "string" &&
    typeof row.date === "string" &&
    ["clinical","review","administrative","other"].includes(row.category);
  async function api(path, signal, body=null) {
    const response = await fetch("/clinical/icloud-mail" + path, {
      credentials:"same-origin", cache:"no-store", signal,
      headers:{"Accept":"application/json",...(body?{"Content-Type":"application/json"}:{})},
      ...(body?{method:"POST",body:JSON.stringify(body)}:{})
    });
    if (!response.ok) {
      const error = new Error("Mail source unavailable");
      error.status = response.status;
      if(body&&(response.status===401||response.status===403))
        window.dispatchEvent(new Event("clinical:unauthenticated"));
      if (response.status === 503) {
        try {
          const failure = await response.json();
          error.code = failure?.detail?.code;
        } catch (_) { /* Unknown response: retain generic failure. */ }
      }
      throw error;
    }
    try{return await response.json();}
    catch(_){const err=new Error("Invalid protected JSON");err.clientCode="LIST_JSON";throw err;}
  }
  function sourceError(error, target) {
    const diagnosed = error.status === 503 && stageLabel(error.code);
    const clientCode = ["LIST_JSON","LIST_SOURCE","LIST_ITEMS_MISSING",
      "LIST_ITEMS_LIMIT","LIST_ITEM_FIELDS","LIST_CURSOR","LIST_COVERAGE",
      "LIST_RENDER","LIST_AUTH_CHECK"].includes(error.clientCode)?error.clientCode:null;
    target.textContent = diagnosed
      ? "iCloud Mail: " + diagnosed + " Δεν γνωρίζουμε αν υπάρχουν νέα μηνύματα."
      : (error.status === 401 || error.status === 403)
      ? "Απαιτείται κλινική σύνδεση. Δεν εμφανίζονται μηνύματα."
      : clientCode
      ? "Το iCloud απάντησε, αλλά η πλήρης προβολή δεν μπόρεσε να επεξεργαστεί την απάντηση. ["+clientCode+"]"
      : error.status === 413
        ? "Το email υπερβαίνει το όριο ασφαλούς προβολής. Δες τα πλήρη συνημμένα στο αρχικό μήνυμα στο iCloud Mail."
        : error.status === 409
        ? "Η θυρίδα iCloud άλλαξε. Ανανέωσε από την αρχή για έγκυρη συνέχεια."
        : error.status
        ? "Η πηγή iCloud επέστρεψε σφάλμα HTTP ["+((error.status===503)?"LIST_SOURCE_503":"LIST_HTTP_ERROR")+"]."
        : "Δεν ολοκληρώθηκε η ανάγνωση στον browser [LIST_NETWORK].";
    if (error.status === 401 || error.status === 403) {
      // A denied clinician-only read may coexist with a valid secretary cookie,
      // including when shared-nav has not yet resolved the staff role.
      const ticket=state.epoch;
      void (async()=>{
        const role=await verifiedStaffRole();
        if(!current(ticket))return;
        if(role==="secretary"){
          window.CockpitStaffRole="secretary";
          secretaryIcloudNotice();
        }else if(role==="unknown"){
          staffStatusUnavailable();
        }else if(role==="clinician"){
          // Staff clinician status does not override clinician-only iCloud 401.
          window.dispatchEvent(new Event("clinical:unauthenticated"));
          window.dispatchEvent(new Event("clinical:request-login"));
        }else{
          window.dispatchEvent(new Event("clinical:unauthenticated"));
          window.dispatchEvent(new Event("clinical:request-login"));
        }
      })();
    }
  }
  // If the browser remembers secretary, fail closed before checking the
  // actual cookie. A stale or unavailable staff session must never be
  // described as active; no provider request is sent while this check runs.
  async function guardSecretarySession(){
    if(!secretaryIcloudSession())return true;
    clear(true); // Purge any prior clinician's subject/body first.
    const ticket=state.epoch;
    $("doctorIcloudInboxState").textContent="Έλεγχος συνεδρίας προσωπικού…";
    const role=await verifiedStaffRole();
    if(!current(ticket))return false;
    if(role==="secretary"){secretaryIcloudNotice();return false;}
    if(role==="unknown"){staffStatusUnavailable();return false;}
    if(role==="invalid"){
      window.dispatchEvent(new Event("clinical:unauthenticated"));
      window.dispatchEvent(new Event("clinical:request-login"));
      return false;
    }
    // An explicit verified clinician login may replace a stale UI hint.
    window.CockpitStaffRole="clinician";
    return true;
  }
  function listContractCode(data) {
    if(data?.source!=="icloud_mail"||
       data.scope!=="recipient_alias_inbox_only"||data.filter!=="all"||
       (data.view!==undefined&&data.view!==state.view))return "LIST_SOURCE";
    if(!Array.isArray(data.items))return "LIST_ITEMS_MISSING";
    if(data.items.length>25)return "LIST_ITEMS_LIMIT";
    if(data.items.some(item=>!validItem(item)))return "LIST_ITEM_FIELDS";
    if(!(data.next_cursor===null||
         (typeof data.next_cursor==="string"&&
          /^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(data.next_cursor))))
      return "LIST_CURSOR";
    if(!Number.isInteger(data.skipped_count)||data.skipped_count<0||
       typeof data.coverage_complete!=="boolean")return "LIST_COVERAGE";
    return null;
  }
  const categoryName = Object.freeze({
    clinical:"Κλινικό", administrative:"Διοικητικό",
    other:"Άλλο", review:"Χρειάζεται χαρακτηρισμό"
  });
  function rowTitle(item) {
    return (state.categoriesKnown?categoryName[item.category]:"Χαρακτηρισμός μη επιβεβαιωμένος") + " · " + item.subject;
  }
  function updateViews() {
    document.querySelectorAll("[data-icloud-view]").forEach(button => {
      const chosen=button.dataset.icloudView===state.view;
      button.setAttribute("aria-pressed",String(chosen));
      button.classList.toggle("selected",chosen);
    });
  }
  function rows() {
    const root = $("doctorIcloudInboxRows");
    root.replaceChildren();
    const candidates=state.items.filter(item=>!state.categoriesKnown||state.view==="all"||
      (state.view==="checked"?item.checked===true:state.view==="clinical"?
        !item.checked&&["clinical","review"].includes(item.category):
        ["administrative","other"].includes(item.category)));
    if(state.view==="clinical"&&state.categoriesKnown)
      candidates.sort((a,b)=>Number(a.category==="review")-Number(b.category==="review"));
    const desk=window.CockpitDesk;
    const topicFor=x=>desk?.mail(x)||"";
    const groups=[...new Set(candidates.map(topicFor))];
    if(!groups.includes(topic))topic="";
    const visible=candidates.filter(x=>!topic||topicFor(x)===topic);
    desk?.filters($("deskMailTypes"),candidates.length?[["",candidates.length],...groups.map(g=>[g,candidates.filter(x=>topicFor(x)===g).length])]:[],topic,t=>{
      if(!state.active||state.updatingId||state.manager)return;
      topic=t;state.selection++;state.id=null;state.detail=null;
      emptySelection();rows();
    });
    const summary = $("doctorIcloudPageSummary");
    if (summary) {
      summary.replaceChildren();
      summary.hidden = !state.categoriesKnown;
      if (state.categoriesKnown) {
        const label = el("span", "", "Στην τρέχουσα φορτωμένη σελίδα:");
        const clinical = candidates.filter(item => item.category === "clinical").length;
        const review = candidates.filter(item => item.category === "review").length;
        const administrative = candidates.filter(item => ["administrative","other"].includes(item.category)).length;
        summary.append(label, el("strong", "", clinical + " κλινικά"),
          el("strong", "", review + " για χαρακτηρισμό"),
          el("strong", "", administrative + " οργάνωση / λοιπά"));
      }
    }
    for (const item of visible) {
      const button = el("button", "doctor-action-row clinical-inbox-row");
      button.type = "button";
      button.disabled=state.updatingId!==null;
      button.setAttribute("aria-pressed", String(item.id === state.id));
      const body = el("span");
      if(state.categoriesKnown&&item.checked)body.append(el("span","desk-tag desk-checked","✓ Ελέγχθηκε"));
      if(desk)body.append(el("span","desk-tag",topicFor(item)));
      body.append(el("strong", "", state.updatingId!==null?
        "Ενημέρωση χαρακτηρισμού · "+item.subject:rowTitle(item)));
      body.append(el("small", "", item.from + (item.date ? " · " + new Date(item.date).toLocaleDateString("el-CY") : "")));
      button.append(body, el("span", "", "›"));
      button.addEventListener("click", () => {
        // Keep the original selection until its save is confirmed. Only open
        // a row the user actually clicked, and only in this same view.
        if(reviewInFlight?.ticket===state.epoch && reviewInFlight.selected===state.selection){
          reviewInFlight.next=item.id===state.id?null:item.id;
          return;
        }
        void select(item.id);
      });
      root.append(button);
    }
    if (!visible.length && !state.id) root.append(el("p", "clinical-inbox-note",
      state.nextCursor
        ? "Δεν βρέθηκαν μηνύματα σε αυτή την ενότητα. Υπάρχουν παλαιότερα προς έλεγχο — η λίστα ΔΕΝ είναι επιβεβαιωμένα κενή."
        : "Δεν βρέθηκαν μηνύματα στην ελεγμένη ενότητα. Η προβολή καλύπτει μόνο To/Cc του alias στον κύριο φάκελο."));
    if (!state.coverageComplete) root.append(el("p", "clinical-inbox-warning",
      "Μερική κάλυψη iCloud: " +
      (state.skipped ? state.skipped + " προβληματικά μηνύματα δεν ήταν δυνατό να ελεγχθούν. " : "") +
      (state.nextCursor ? "Υπάρχουν παλαιότερα μηνύματα για έλεγχο." :
        "Η προβολή δεν είναι εγγυημένα πλήρης.")));
    const controls = el("div", "clinical-inbox-actions");
    if (state.pageIndex > 0) {
      const newer = el("button", "doctor-command-button", "← Νεότερα");
      newer.type = "button";
      newer.addEventListener("click", () => {state.pageIndex--;load();});
      controls.append(newer);
    }
    if (state.nextCursor) {
      const older = el("button", "doctor-command-button", "Παλαιότερα →");
      older.type = "button";
      older.addEventListener("click", () => {
        state.pages = state.pages.slice(0, state.pageIndex + 1);
        state.pages.push(state.nextCursor);
        state.pageIndex++;
        load();
      });
      controls.append(older);
    }
    if (controls.children.length) root.append(controls);
    $("doctorIcloudInboxShown").textContent =
      !state.listProjection && !state.items.length && state.id ? "Επιλεγμένο μήνυμα · Ανανέωση για επιστροφή στη λίστα" :
      "Σελίδα " + (state.pageIndex + 1) + " · " + visible.length +
      (visible.length===1?" μήνυμα":" μηνύματα") + " · " + (topic || (state.view==="clinical"?"Κλινικά και αταξινόμητα προς έλεγχο":
      state.view==="checked"?"Ελεγμένα στο Cockpit":
      state.view==="administrative"?"Οργάνωση και λοιπά":"Όλα προς το email του ιατρείου"));
  }
  const sameMailbox=(a,b)=>a&&b&&a.mailbox_key===b.mailbox_key&&a.uidvalidity===b.uidvalidity;
  function presentList(data,cursor){
    if(data.triage?.available===false){state.view="all";updateViews();}
    if(cursor===null && (!triage||data.triage?.available)){state.latest=data;state.latestAt=Date.now();}
    state.projection=data.triage;
    state.listProjection=data.triage;
    state.items = data.items;
    state.nextCursor = data.next_cursor;
    state.skipped = data.skipped_count;
    state.coverageComplete = data.coverage_complete;
    $("doctorIcloudInboxState").textContent =
      "Ενημέρωση "+new Date().toLocaleTimeString("el-GR",{hour:"2-digit",minute:"2-digit"})+" · Οι κατηγορίες είναι προτάσεις ταξινόμησης, όχι ιατρική αξιολόγηση ή σύνδεση με φάκελο.";
    if(data.triage?.available===false)$("doctorIcloudInboxState").textContent=
      "Οι αποθηκευμένες κατηγορίες δεν επιβεβαιώθηκαν. Προβάλλονται όλα τα email χωρίς φιλτράρισμα· οι αλλαγές δεν είναι διαθέσιμες.";
    rows();
  }
  let liveTicket=null;
  async function load(focusId,force=false) {
    if (!state.active)return;
    if(secretaryIcloudSession() && !(await guardSecretarySession()))return;
    if(!state.active||view.hidden)return; // Closed while role verification ran.
    const cursor = state.pages[state.pageIndex];
    const ticket = ++state.epoch;
    ++state.selection;
    state.controller?.abort();
    state.id = null;state.items = [];
    $("deskMailTypes")?.replaceChildren();
    if ($("doctorIcloudPageSummary")) {
      $("doctorIcloudPageSummary").replaceChildren();
      $("doctorIcloudPageSummary").hidden = true;
    }
    state.detail=null;state.updatingId=null;state.listProjection=null;state.categoriesKnown=true;state.manager=false;
    $("doctorIcloudInboxRows").replaceChildren();
    emptySelection();
    const controller = new AbortController();
    state.controller = controller;
    $("doctorIcloudInboxState").textContent = "Ανάγνωση προστατευμένων εισερχομένων iCloud…";
    $("doctorIcloudInboxShown").textContent="";
    liveTicket=ticket;
    let sourceReturned=false,preview=null;
    const initialSelection=state.selection;
    if(triage&&!force&&!cursor&&!focusId){
      // A separate authenticated read returns only the previous successful scan.
      // It never qualifies a message or supersedes the live response.
      void api("/recent?view="+state.view,controller.signal).then(data=>{
        if(sourceReturned||!current(ticket)||state.selection!==initialSelection||!data?.available||
           !Number.isSafeInteger(data.captured_at)||listContractCode(data)||!data.items.length||
           !triage.accept(data.triage))return;
        preview=data.triage;
        presentList(data,null);
        const stamp=new Date(data.captured_at*1000).toLocaleTimeString("el-GR");
        $("doctorIcloudInboxState").textContent="Λίστα στις "+stamp+" · Έλεγχος για νέα email στο iCloud…";
      }).catch(error=>{
        if(!sourceReturned&&current(ticket)&&(error.status===401||error.status===403)){
          clear(true);sourceError(error,$("doctorIcloudInboxState"));
        }
      });
    }
    try {
      const status=await fetch("/clinical/status",{credentials:"same-origin",cache:"no-store",signal:controller.signal});
      if(!status.ok)throw {status:status.status};
      if(!current(ticket))return;
      const params=new URLSearchParams({view:state.view});
      if(cursor)params.set("cursor",cursor);
      if(triage&&!cursor)params.set("mode",force?"refresh":"sync");
      else if(triage){try{await triage.qualify();}catch(error){if(error.status===401||error.status===403)throw error;}}
      if(!current(ticket))return;
      const data = await api("?" + params.toString(), controller.signal);
      sourceReturned=true;
      if (!current(ticket)) return;
      const invalid=listContractCode(data);
      if(invalid){const err=new Error("Invalid list contract");err.clientCode=invalid;throw err;}
      if(preview){
        if(!sameMailbox(preview,data.triage)){
          clear(true);
          $("doctorIcloudInboxState").textContent="Η θυρίδα άλλαξε. Επίλεξε Ανανέωση.";
          return;
        }
        // A selection, edit or clinician decision while the provider was
        // responding owns its detail pane and revision. Never replay over it.
        if(state.selection!==initialSelection||state.updatingId||state.manager||state.listProjection!==preview){
          if(state.listProjection===preview&&triage.same(preview,data.triage)&&triage.accept(data.triage)&&
             !state.updatingId&&!state.manager&&(!state.id||data.items.some(x=>x.id===state.id))){
            presentList(data,null);
          }else{
            $("doctorIcloudInboxState").textContent="Η λίστα ενδέχεται να άλλαξε. Επίλεξε Ανανέωση όταν τελειώσεις.";
          }
          return;
        }
      }
      // The list already reselects INBOX and reads the current preferences.
      // Independently confirm a changed mailbox before accepting a new epoch.
      if(triage && data.triage?.available && !triage.accept(data.triage)){
        const prefs=await triage.qualify();
        if(!current(ticket))return;
        if(!triage.same(prefs.triage,data.triage)||!triage.accept(data.triage))throw {status:409};
      }
      presentList(data,cursor);
      if (focusId && /^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(focusId)) select(focusId);
    } catch (error) {
      if (!current(ticket)) return;
      if(sourceReturned&&!error.status&&!error.clientCode)error.clientCode="LIST_RENDER";
      // Authentication loss is never a transient source error: do not revive
      // protected email subjects/senders from a cached list after 401/403.
      if(error?.status===401||error?.status===403){
        clear(true);
        sourceError(error, $("doctorIcloudInboxState"));
        return;
      }
      if(preview&&state.selection!==initialSelection&&error.status!==409){
        $("doctorIcloudInboxState").textContent="Η ανανέωση απέτυχε. Η λίστα μπορεί να έχει αλλάξει.";
        return;
      }
      clear();
      if(cursor===null && state.latest && !triage && !state.latest.triage){
        const data=state.latest;
        state.items=data.items;state.nextCursor=data.next_cursor;
        state.skipped=data.skipped_count;state.coverageComplete=data.coverage_complete;
        rows();
        $("doctorIcloudInboxState").textContent=
          "Η ανανέωση απέτυχε. Εμφανίζεται παλαιότερη επιβεβαιωμένη λίστα (όχι τρέχουσα).";
      }else sourceError(error, $("doctorIcloudInboxState"));
    }finally{
      if(liveTicket===ticket)liveTicket=null;
    }
  }
  // The iCloud inbox is a source VIEWER, not a second clinical task engine.
  // The clinician chooses an existing patient and signed Pending explicitly.
  // No email-to-patient link, receipt, medical review or contact is saved here.
  function renderExistingPending(id,ticket,selection,_item,details) {
    pendingLookup(details,()=>current(ticket)&&selection===state.selection&&state.id===id,state.controller?.signal);
  }
  function pendingLookup(details,stillCurrent,signal,fromCall=false) {
    const panel=el("section","doctor-icloud-workflow");
    panel.append(
      el("h4","","Άνοιγμα υπάρχουσας κλινικής εκκρεμότητας"),
      el("p","clinical-inbox-note",
        fromCall?"Επιβεβαίωσε την ταυτότητα του καλούντος πριν επιλέξεις φάκελο. Η αναζήτηση δεν συνδέει την κλήση με ασθενή.":
        "Επίλεξε εσύ τον ασθενή και την εκκρεμότητά του. Το email δεν συνδέεται " +
        "αυτόματα ούτε θεωρείται παραληφθέν ή αξιολογημένο.")
    );
    const input=el("input");
    input.type="search";input.autocomplete="off";input.maxLength=120;
    input.placeholder="Ονοματεπώνυμο από τον υπάρχοντα φάκελο";
    input.setAttribute("aria-label","Αναζήτηση υπάρχοντος ασθενούς για εκκρεμότητα");
    const results=el("div","doctor-icloud-candidates");
    const note=el("p","clinical-inbox-note","");
    note.setAttribute("role","status");
    let requestNumber=0;
    const makeButton=(label,handler)=>{
      const button=el("button","doctor-command-button",label);
      button.type="button";button.addEventListener("click",handler);return button;
    };
    const searchButton=makeButton("Βρες υπάρχουσα εκκρεμότητα",searchPatients);
    const inputArea=el("div","doctor-icloud-linking");
    inputArea.append(input,searchButton);
    panel.append(inputArea,note,results);details.append(panel);
    const protectedRead=async(path)=>{
      const response=await fetch(path,{
        credentials:"same-origin",cache:"no-store",signal,
        headers:{"Accept":"application/json"}
      });
      if(!response.ok){
        const error=Error("Existing clinical source unavailable");
        error.status=response.status;throw error;
      }
      return response.json();
    };
    const handleError=error=>{
      if(!stillCurrent())return;
      if(error?.status===401||error?.status===403){
        if(fromCall){window.dispatchEvent(new Event("clinical:unauthenticated"));return;}
        clear(true);sourceError(error,$("doctorIcloudInboxState"));return;
      }
      results.replaceChildren();
      note.textContent=error?.status===503?
        "Η υπάρχουσα κλινική πηγή δεν είναι διαθέσιμη. Δεν έγινε καμία καταγραφή.":
        "Η αναζήτηση δεν ολοκληρώθηκε. Δεν έγινε σύνδεση ή αλλαγή ασθενούς.";
    };
    async function markInformation(patientId,patientName,row,version,button){
      const valid=()=>stillCurrent()&&version===requestNumber&&button.isConnected;
      if(!valid()||button.disabled||fromCall)return;
      button.disabled=true;
      const base="/clinical/patient/"+encodeURIComponent(patientId);
      try{
        const chart=await protectedRead(base+"/chart");
        if(!valid())return;
        const task=chart.patient_id===patientId && chart.pending?.find(x=>x.patient_id===patientId&&x.pending_id===row.pending_id);
        if(!task||task.description!==row.description||task.status!==row.status||task.review_date!==row.review_date||
           task.item_type!==row.item_type||task.source_encounter_id!==row.source_encounter_id||
           task.checkpoint_write_allowed!==true||!Number.isInteger(task.lifecycle?.revision)){
          note.textContent="Δεν επιβεβαιώθηκε η ίδια ενεργή υποχρέωση ή η πρόσβαση γιατρού. Έλεγξε τον φάκελο.";return;
        }
        if(!window.confirm(patientName+" · "+row.description+"\nΕπιβεβαιώνεις ότι το μήνυμα αφορά αυτή την υποχρέωση; Θα μεταφερθεί στην Προσοχή. Δεν αποθηκεύεται το email ούτε καταγράφεται παραλαβή ή αξιολόγηση.")){
          button.disabled=false;return;
        }
        if(!valid())return;
        const response=await fetch(base+"/pending/"+encodeURIComponent(row.pending_id)+"/worklist",{
          method:"POST",credentials:"same-origin",cache:"no-store",signal,
          headers:{"Content-Type":"application/json","Accept":"application/json"},
          body:JSON.stringify({mode:"information",expected_revision:task.lifecycle.revision,idempotency_key:crypto.randomUUID()})
        });
        if(!response.ok)throw Object.assign(Error("Save unavailable"),{status:response.status});
        const data=await response.json();
        if(!valid())return;
        if(data?.lifecycle?.worklist?.mode!=="information")throw Error("Verify");
        note.textContent="Νέο στοιχείο στην Προσοχή. Η υποχρέωση παραμένει ανοικτή.";
        window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
      }catch(error){
        if(!valid())return;
        if(error.status===401||error.status===403){handleError(error);return;}
        note.textContent="Δεν επιβεβαιώθηκε η επισήμανση. Έλεγξε την υποχρέωση πριν από νέα προσπάθεια.";
      }
    }
    async function loadPendings(patientId,patientName){
      if(!stillCurrent()||typeof patientId!=="string"||!patientId||patientId.length>120)return;
      const version=++requestNumber;
      results.replaceChildren();
      note.textContent="Έλεγχος υπαρχουσών εκκρεμοτήτων…";
      try{
        // This existing endpoint filters by CURRENT signed-visit membership
        // and exact patient/Pending identity; never show an unsigned legacy item.
        const items=await protectedRead("/clinical/patient/"+encodeURIComponent(patientId)+"/pending?signed_only=true");
        if(!stillCurrent()||version!==requestNumber)return;
        if(!Array.isArray(items)||items.length>500)throw Error("Invalid Pending list");
        const active=items.filter(row=>row&&row.patient_id===patientId&&
          typeof row.pending_id==="string"&&row.pending_id.length>0&&row.pending_id.length<=120&&
          typeof row.description==="string"&&
          ["open","awaiting_patient","awaiting_result"].includes(row.status));
        note.textContent=active.length?
          "Εκκρεμότητες · "+patientName+" · επίλεξε τη σωστή":
          "Δεν υπάρχει ενεργή εκκρεμότητα στον επιλεγμένο φάκελο. Δεν δημιουργήθηκε νέα.";
        for(const row of active.slice(0,20)){
          const label={open:"Ανοιχτή",awaiting_patient:"Αναμονή από ασθενή",awaiting_result:"Αναμονή αποτελέσματος"}[row.status];
          results.append(el("small","desk-next",label+(row.review_date?" · Επανέλεγχος "+row.review_date:"")));
          results.append(makeButton("Άνοιγμα εκκρεμότητας · "+row.description,()=>{
            if(!stillCurrent())return;
            if(typeof window.CockpitOpenPendingFromIcloud!=="function"){
              note.textContent="Η προβολή της υπάρχουσας εκκρεμότητας δεν είναι διαθέσιμη.";return;
            }
            if(window.CockpitOpenPendingFromIcloud(patientId,row.pending_id) && fromCall)
              details.closest("dialog")?.close();
          }));
          if(!fromCall){
            const flag=makeButton("Νέο στοιχείο → Προσοχή",()=>markInformation(patientId,patientName,row,version,flag));
            results.append(flag);
          }
        }
        if(active.length>20)results.append(el("p","clinical-inbox-note",
          "Εμφανίζονται οι πρώτες 20 εκκρεμότητες. Άνοιξε τον φάκελο για τις υπόλοιπες."));
      }catch(error){handleError(error);}
    }
    async function searchPatients(){
      const query=input.value.trim();
      if(!stillCurrent())return;
      const version=++requestNumber;
      results.replaceChildren();
      if(query.length<3){
        note.textContent="Γράψε τουλάχιστον τρεις χαρακτήρες ονοματεπωνύμου.";return;
      }
      note.textContent="Αναζήτηση στον υπάρχοντα κλινικό κατάλογο…";
      try{
        const people=await protectedRead(
          "/clinical/patients?query="+encodeURIComponent(query.slice(0,120))+"&limit=20");
        if(!stillCurrent()||version!==requestNumber||query!==input.value.trim())return;
        if(!Array.isArray(people)||people.length>20)throw Error("Invalid patient list");
        note.textContent=people.length?
          (fromCall?"Επίλεξε τον επιβεβαιωμένο φάκελο. Το όνομα μόνο του δεν αρκεί.":
          "Επίλεξε τον σωστό ασθενή. Η αναζήτηση δεν επιβεβαιώνει την ταυτότητα του email."):
          "Δεν βρέθηκε υπάρχων φάκελος. Δεν δημιουργήθηκε νέος ασθενής.";
        for(const person of people){
          if(!person||typeof person.patient_id!=="string"||
             !person.patient_id||person.patient_id.length>120)continue;
          const demographics=person.demographics||{};
          const name=demographics.full_name||demographics.fullName||
            demographics.name||"Κλινικός φάκελος";
          if(typeof name!=="string")continue;
          const dob=typeof demographics.dob==="string"?demographics.dob:"";
          const entry=el("div","doctor-icloud-candidate");
          entry.append(el("p","clinical-inbox-note",name+(dob?" · "+dob:"")));
          entry.append(makeButton("Δες εκκρεμότητες",()=>loadPendings(person.patient_id,name)));
          results.append(entry);
        }
        if(people.length===20)results.append(el("p","clinical-inbox-note",
          "Εμφανίζονται έως 20 αποτελέσματα. Εξειδίκευσε το όνομα αν χρειάζεται."));
      }catch(error){handleError(error);}
    }
    // Editing the query invalidates all prior patient/Pending results, even
    // when an earlier protected request is still completing.
    input.addEventListener("input",()=>{
      ++requestNumber;
      results.replaceChildren();
      note.textContent="Η αναζήτηση άλλαξε. Επίλεξε εκ νέου τον σωστό ασθενή.";
    });
    input.addEventListener("keydown",event=>{
      if(event.key==="Enter"){event.preventDefault();searchPatients();}
    });
  }
  window.CockpitCallPendingLookup=(details,isCurrent,signal)=>{
    if(!window.CockpitSynthetic && !secretaryIcloudSession() && isCurrent())
      pendingLookup(details,isCurrent,signal,true);
  };
  function validDetail(data,id) {
    return data?.source === "icloud_mail" && validItem(data.item) &&
      data.item.id === id && typeof data.item.body === "string" &&
      Array.isArray(data.item.attachments) && data.item.attachments.length <= 60 &&
      Number.isInteger(data.item.attachments_unavailable) &&
      data.item.attachments_unavailable >= 0 && data.item.attachments_unavailable <= 10000;
  }
  let reviewInFlight=null;
  function renderMessage(data,ticket,selected,confirmedPrefs=null) {
    const id=data.item.id,details=$("doctorIcloudInboxDetails");
    state.detail=data;
    details.removeAttribute("aria-busy");
    state.projection=data.triage;
    details.replaceChildren();
    details.append(el("h3", "", rowTitle(data.item)),
      el("p", "clinical-inbox-note", "Από: " + data.item.from),
      el("p", "clinical-inbox-warning",
        "Μήνυμα μόνο για προβολή. Δεν αποτελεί επαληθευμένη ταυτότητα ή αποτέλεσμα ενταγμένο σε ιατρικό φάκελο."));
    if(triage?.accept(data.triage)&&typeof data.item.checked==="boolean"&&state.categoriesKnown){
      const bar=el("div","desk-mail-review");
      const check=el("button","doctor-command-button desk-mail-check",data.item.checked?"Επαναφορά":"Ελέγχθηκε");
      check.type="button";
      check.addEventListener("click",async()=>{
        const label=check.textContent;
        const pending={ticket,selected,next:null};
        reviewInFlight=pending;
        check.textContent="Αποθήκευση…";
        try{
          await triage.setChecked(data.item,data.triage,
            ()=>current(ticket)&&selected===state.selection&&state.id===id&&state.categoriesKnown&&!state.manager);
        }finally{
          if(reviewInFlight===pending)reviewInFlight=null;
          if(check.isConnected)check.textContent=label;
        }
      });
      bar.append(check,el("span","",data.item.checked?"Ελέγχθηκε στο Cockpit.":"Αφορά μόνο το email. Δεν ολοκληρώνει υποχρέωση ή ιατρική αξιολόγηση."));
      details.append(bar);
    }
    if(window.CockpitDesk?.mail(data.item,true)==="ΓεΣΥ"){
      details.append(el("div","desk-notice","ΓεΣΥ · Η ειδοποίηση ανάρτησης δεν επιβεβαιώνει παραλαβή ή αξιολόγηση. Έλεγξε το έγγραφο στο ΓεΣΥ και ταύτισε ασθενή, εξέταση και ημερομηνία πριν καταγράψεις το αντίστοιχο βήμα στον φάκελο."));
    }
    const body = el("div", "doctor-icloud-body", data.item.body ||
      "Δεν υπάρχει ασφαλές απλό κείμενο για εμφάνιση. Ελέγξτε τυχόν συνημμένα.");
    details.append(body);
    if (data.item.attachments_unavailable > 0) {
      details.append(el("p", "clinical-inbox-warning",
        "Υπάρχουν " + data.item.attachments_unavailable +
        " συνημμένα που δεν μπορούν να προβληθούν εδώ λόγω τύπου ή μεγέθους. Έλεγξέ τα στο αρχικό iCloud Mail."));
    }
    if (data.item.attachments.length) {
      details.append(el("h4", "", "Συνημμένα · δεν έχουν ελεγχθεί για κακόβουλα αρχεία"));
      for (const attachment of data.item.attachments) {
        if (!attachment || !Number.isInteger(attachment.index) ||
            attachment.index < 0 || attachment.index > 100 ||
            typeof attachment.name !== "string" ||
            typeof attachment.content_type !== "string") continue;
        const preview=attachment.preview_base64;
        if(["image/jpeg","image/png","image/webp"].includes(attachment.content_type) &&
           typeof preview==="string" && preview.length>0 && preview.length<=11184812 &&
           !/[^A-Za-z0-9+/=]/.test(preview)){
          const image=el("img","doctor-icloud-preview");
          image.alt=attachment.name;image.decoding="async";image.referrerPolicy="no-referrer";
          image.addEventListener("error",()=>{
            if(image.isConnected)image.replaceWith(el("p","clinical-inbox-note","Η προεπισκόπηση δεν είναι διαθέσιμη. Μπορείς να κατεβάσεις το αρχείο."));
          },{once:true});
          image.src="data:"+attachment.content_type+";base64,"+preview;
          details.append(image);
        }
        const link = el("a", "doctor-icloud-attachment",
          attachment.name + " · Λήψη (χωρίς έλεγχο κακόβουλου περιεχομένου)");
        link.href = "/clinical/icloud-mail/items/" + encodeURIComponent(id) +
          "/attachments/" + attachment.index;
        details.append(link);
      }
    }
    renderExistingPending(id,ticket,selected,data.item,details);
    if(triage && data.triage?.available){
      const controls=el("div");details.append(controls);
      void triage.editor(controls,data.item,()=>current(ticket)&&selected===state.selection&&state.id===id,data.triage,confirmedPrefs);
    }
    if(!confirmedPrefs && window.CockpitDesk && innerWidth<=850)details.scrollIntoView?.({block:"start"});
  }
  async function select(id) {
    if (!state.active || !state.categoriesKnown || state.updatingId || !/^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(id))return;
    if(secretaryIcloudSession() && !(await guardSecretarySession()))return;
    if(!state.active||view.hidden)return; // Never fetch after closing.
    const ticket = state.epoch;
    const selected = ++state.selection;
    const selectedList=state.listProjection;
    state.id = id;state.detail=null;state.updatingId=null;state.manager=false;
    rows();
    const details = $("doctorIcloudInboxDetails");
    details.replaceChildren(el("p", "clinical-inbox-note", "Φόρτωση μηνύματος…"));
    try {
      if(triage){try{await triage.qualify();}catch(error){if(error.status===401||error.status===403)throw error;}}
      if(!current(ticket)||selected!==state.selection)return;
      const data = await api("/items/" + encodeURIComponent(id), state.controller?.signal);
      if (!current(ticket) || selected !== state.selection || state.id !== id) return;
      if (!validDetail(data,id))throw Error("Invalid message");
      if(triage&&selectedList&&!sameMailbox(selectedList,data.triage)){
        clear(true);
        $("doctorIcloudInboxState").textContent="Η θυρίδα άλλαξε. Επίλεξε Ανανέωση.";
        return;
      }
      if(triage && data.triage?.available && !triage.accept(data.triage))throw {status:409};
      state.items=state.items.map(item=>item.id===id?{...data.item,body:undefined,attachments:undefined}:item);
      rows();renderMessage(data,ticket,selected);
      if(triage&&state.listProjection&&!triage.same(state.listProjection,data.triage))
        void refreshChanged(data.triage);
    } catch (error) {
      if (!current(ticket) || selected !== state.selection) return;
      if(error?.status===401||error?.status===403){
        clear(true); // Do not retain the previous page during staff-role lookup.
        sourceError(error,$("doctorIcloudInboxState"));
        return;
      }
      details.replaceChildren();
      sourceError(error, details.appendChild(el("p", "clinical-inbox-warning")));
    }
  }
  function open(id=null, initialView="clinical") {
    topic="";$("deskMailTypes")?.replaceChildren();
    state.active = true;
    view.hidden = false;
    if(["clinical","administrative","all","checked"].includes(initialView))
      state.view=initialView;
    updateViews();
    emptySelection();
    if(secretaryIcloudSession()){
      void (async()=>{
        if(await guardSecretarySession())open(id);
      })();
      return;
    }
    // Open an unread peek selection directly. The full archive may place
    // this UID many pages later; never depend on fetching page one first.
    if(typeof id==="string" && /^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(id)){
      state.epoch++;state.selection++;
      state.controller?.abort();state.controller=new AbortController();
      state.id=null;state.items=[];state.pages=[null];state.pageIndex=0;
      state.listProjection=null;state.detail=null;state.projection=null;state.updatingId=null;state.categoriesKnown=true;state.manager=false;
      state.latest=null;state.latestAt=0;
      $("doctorIcloudInboxRows").replaceChildren();
      $("doctorIcloudInboxDetails").replaceChildren();
      $("doctorIcloudInboxShown").textContent="";
      $("doctorIcloudInboxState").textContent=
        "Απευθείας προβολή επιλεγμένου email · μόνο ανάγνωση.";
      select(id);
      return;
    }
    load(id); // Reopen obtains a newly qualified source/category projection.

  }
  document.querySelectorAll("[data-icloud-view]").forEach(button => {
    button.addEventListener("click",()=>{
      if(!state.active)return;
      const value=button.dataset.icloudView;
      if(!["clinical","administrative","all","checked"].includes(value))return;
      topic="";state.view=value;updateViews();
      state.pages=[null];state.pageIndex=0;state.nextCursor=null;
      state.latest=null;state.latestAt=0;
      load();
    });
  });
  $("doctorIcloudInboxReload").addEventListener("click", () => {
    state.pages = [null];state.pageIndex = 0;load(null,true);
  });
  $("doctorIcloudRules")?.addEventListener("click",()=>{
    if(!state.active||!triage||state.updatingId)return;
    state.manager=true;
    const ticket=++state.epoch,selected=++state.selection;
    state.controller?.abort();state.controller=new AbortController();
    const managerCurrent=()=>current(ticket)&&state.manager&&selected===state.selection;
    void triage.manager($("doctorIcloudInboxDetails"),managerCurrent).then(meta=>{
      if(managerCurrent()&&meta&&state.projection&&!triage.same(meta,state.projection))void refreshChanged(meta);
    });
  });
  function applyReview(meta){
    const delta=meta?.singleItem,detail=state.detail;
    if(!meta?.worklist||!delta||!detail||!state.categoriesKnown||state.manager||state.updatingId||
       state.id!==delta.id||detail.item.id!==delta.id||typeof delta.checked!=="boolean"||
       detail.item.checked!==!delta.checked||!triage.accept(meta)||!triage.same(meta.prefs?.triage,meta)||
       !Array.isArray(meta.prefs?.rules)||meta.prefs.replayed!==false||
       meta.revision!==delta.previousRevision+1||detail.triage?.revision!==delta.previousRevision||
       !triage.same(detail.triage,state.projection)||
       (state.listProjection&&!triage.same(state.listProjection,detail.triage)))return false;

    const root=$("doctorIcloudInboxRows"),position=root.scrollTop;
    const index=Array.from(root.querySelectorAll(".clinical-inbox-row"))
      .findIndex(b=>b.getAttribute("aria-pressed")==="true");
    const drop=state.listProjection&&(state.view==="clinical"&&delta.checked||state.view==="checked"&&!delta.checked);
    const updated={...detail.item,checked:delta.checked};
    state.projection=meta.prefs.triage;
    if(state.listProjection)state.listProjection=state.projection;
    state.items=drop?state.items.filter(x=>x.id!==delta.id):
      state.items.map(x=>x.id===delta.id?{...x,checked:delta.checked}:x);
    const requested=reviewInFlight?.ticket===state.epoch && reviewInFlight.selected===state.selection
      ? reviewInFlight.next : null;
    const selection=++state.selection;
    if(drop){
      state.id=null;state.detail=null;
      emptySelection();
    }
    if(requested && state.items.some(x=>x.id===requested)){
      void select(requested);
      return true;
    }
    rows();
    root.scrollTop=position;
    if(!drop){
      renderMessage({...detail,triage:state.projection,item:updated},state.epoch,selection,meta.prefs);
    }else{
      const buttons=root.querySelectorAll(".clinical-inbox-row");
      const next=buttons[Math.min(Math.max(0,index),buttons.length-1)]||root.querySelector("button");
      if(next){
        next.focus({preventScroll:true});
        next.scrollIntoView({block:"nearest"});
      }
    }
    return true;
  }
  async function refreshChanged(meta) {
    state.latest=null;state.latestAt=0;
    if(!triage||!current(state.epoch))return;
    const previous=state.listProjection||state.detail?.triage||state.projection;
    if(previous&&(previous.mailbox_key!==meta?.mailbox_key||previous.uidvalidity!==meta?.uidvalidity)){
      clear(true);
      $("doctorIcloudInboxState").textContent="Η θυρίδα άλλαξε. Επίλεξε Ανανέωση για νέα έγκυρη προβολή.";
      return;
    }
    if(applyReview(meta))return;
    // Remote, skipped-revision or unqualified changes require the source.
    if(meta?.worklist&&!state.manager&&state.listProjection&&["clinical","checked"].includes(state.view)){
      await load();
      return;
    }
    const items=new Map(state.items.map(item=>[item.id,item]));
    if(state.detail)items.set(state.detail.item.id,state.detail.item);
    const ticket=++state.epoch,selected=++state.selection;
    state.controller?.abort();state.controller=new AbortController();
    state.categoriesKnown=false;state.updatingId="*";
    rows();
    const details=$("doctorIcloudInboxDetails");
    details.setAttribute("aria-busy","true");
    details.querySelector(".desk-mail-review")?.remove();
    const heading=details.querySelector("h3");
    if(heading&&!state.manager)heading.textContent="Ενημέρωση χαρακτηρισμού…";
    details.querySelectorAll(".doctor-icloud-preferences").forEach(section=>section.replaceChildren(
      el("p","clinical-inbox-note","Ενημέρωση χαρακτηρισμών…")));
    details.querySelectorAll("button,input,select").forEach(n=>{n.disabled=true;});
    $("doctorIcloudInboxState").replaceChildren(el("p","","Ενημέρωση χαρακτηρισμών της φορτωμένης ενότητας…"));
    try{
      if(items.size>25)throw Error("Projection limit");
      const data=items.size?await api("/category-projection",state.controller.signal,{items:Array.from(items.values(),item=>({
        id:item.id,...(item.projection_ref?{projection_ref:item.projection_ref}:{})
      }))}):meta.prefs||await triage.qualify();
      if(!current(ticket)||selected!==state.selection)return;
      if(!triage.accept(data.triage)||data.triage.mailbox_key!==meta.mailbox_key||
          data.triage.uidvalidity!==meta.uidvalidity||data.triage.revision<meta.revision)throw {status:409};
      const updates=new Map();
      if(items.size){
        if(data.source!=="icloud_mail"||!Array.isArray(data.items)||data.items.length!==items.size)throw Error("Incomplete projection");
        for(const row of data.items){
          if(!row||!items.has(row.id)||updates.has(row.id)||
              !Object.hasOwn(categoryName,row.category)||
              !["manual","rule","conflict","suggestion"].includes(row.category_origin)||
              !Number.isSafeInteger(row.source_captured_at)||row.source_captured_at<=0||
              !(row.projection_ref===null||(typeof row.projection_ref==="string"&&row.projection_ref.length<=8192)))throw Error("Invalid projection");
          updates.set(row.id,row);
        }
      }
      if(!Array.isArray(data.rules))throw Error("Missing rules");
      state.items=state.items.map(item=>({...item,...updates.get(item.id)}));
      state.projection=data.triage;
      if(state.listProjection)state.listProjection=data.triage;
      state.categoriesKnown=true;state.updatingId=null;
      rows();details.removeAttribute("aria-busy");
      if(state.detail)state.detail={...state.detail,triage:data.triage,item:{...state.detail.item,...updates.get(state.detail.item.id)}};
      if(state.manager)await triage.manager(details,()=>current(ticket)&&selected===state.selection,data);
      else if(state.detail)renderMessage(state.detail,ticket,selected);
      else emptySelection();
      if(!current(ticket)||selected!==state.selection)return;
      $("doctorIcloudInboxState").textContent="Οι χαρακτηρισμοί ενημερώθηκαν για τη φορτωμένη ενότητα. Ανανέωση για άλλα ή νέα μηνύματα· η πηγή και η κάλυψή της δεν ανανεώθηκαν.";
    }catch(error){
      if(!current(ticket)||selected!==state.selection)return;
      if(error?.status===401||error?.status===403){
        clear(true);sourceError(error,$("doctorIcloudInboxState"));return;
      }
      if(error?.status===409){
        clear(true);
        $("doctorIcloudInboxState").textContent="Δεν επιβεβαιώθηκε η ίδια θυρίδα. Επίλεξε Ανανέωση για νέα προβολή.";
        return;
      }
      state.updatingId=null;state.categoriesKnown=false;rows();
      details.removeAttribute("aria-busy");
      if(heading&&!state.manager)heading.textContent="Χαρακτηρισμός μη επιβεβαιωμένος · "+(state.detail?.item.subject||"");
      const status=$("doctorIcloudInboxState");
      status.replaceChildren(el("p","","Οι χαρακτηρισμοί δεν ενημερώθηκαν. Διατηρείται η ήδη φορτωμένη πηγή χωρίς επιβεβαιωμένες κατηγορίες."));
      const retry=el("button","doctor-command-button","Επανάληψη ενημέρωσης χαρακτηρισμών");
      retry.type="button";retry.addEventListener("click",()=>void refreshChanged(meta));status.append(retry);
    }
  }
  window.addEventListener("cockpit:icloud-triage-changed",event=>{void refreshChanged(event.detail);});
  async function qualifyReturn(){
    if(!triage||!state.active||view.hidden||document.hidden)return;
    const ticket=state.epoch;
    try{
      const prefs=await triage.qualify();
      if(current(ticket)&&state.projection&&!triage.same(prefs.triage,state.projection))void refreshChanged({...prefs.triage,prefs});
    }catch(error){
      if(current(ticket)){
        if(error.status===401||error.status===403){clear(true);sourceError(error,$("doctorIcloudInboxState"));}
        else {
          state.categoriesKnown=false;rows();
          $("doctorIcloudInboxDetails").querySelector(".desk-mail-review")?.remove();
          $("doctorIcloudInboxDetails").querySelectorAll(".doctor-icloud-preferences").forEach(section=>section.replaceChildren());
          const heading=$("doctorIcloudInboxDetails").querySelector("h3");
          if(heading&&!state.manager)heading.textContent="Χαρακτηρισμός μη επιβεβαιωμένος · "+(state.detail?.item.subject||"");
          $("doctorIcloudInboxState").textContent="Οι κατηγορίες δεν επιβεβαιώθηκαν. Επίλεξε Ανανέωση ή έλεγξε τις επιλογές ξανά.";
        }
      }
    }
  }
  window.addEventListener("focus",qualifyReturn);
  document.addEventListener("visibilitychange",qualifyReturn);
  window.addEventListener("clinical:unauthenticated", ()=>close(true));
  window.addEventListener("clinical:authenticated", ()=>close(true));
  // Automatic 5-minute refresh belongs to the unread preview owner.
  // Never replace an actively opened full-message view on a preview tick.
  let background=null;
  const idleList=()=>state.active&&!view.hidden&&!state.id&&!state.manager&&!state.updatingId&&
    state.pageIndex===0&&state.listProjection?.available&&state.categoriesKnown&&
    !$("doctorIcloudInboxRows").contains(document.activeElement);
  async function sync(){
    if(!triage||background||liveTicket===state.epoch||document.hidden||secretaryIcloudSession())return;
    if(state.active&&!state.listProjection&&!state.id)return;
    const controller=new AbortController();
    background=controller;
    const ticket=state.epoch,selection=state.selection,projection=state.listProjection;
    const visible=idleList();
    const unchanged=()=>visible&&current(ticket)&&selection===state.selection&&
      projection===state.listProjection&&idleList()&&!document.hidden;
    try{
      if(!visible){await api("/sync",controller.signal);return;}
      const data=await api("?view="+state.view+"&mode=sync",controller.signal);
      if(!unchanged())return;
      if(listContractCode(data)||!data.triage?.available)throw Error("Sync unavailable");
      if(!triage.accept(data.triage)||!triage.same(projection,data.triage)){
        void load();return;
      }
      presentList(data,null);
    }catch(error){
      if(controller.signal.aborted)return;
      if(error.status===401||error.status===403){
        if(ticket===state.epoch)window.dispatchEvent(new Event("clinical:unauthenticated"));
      }else if(unchanged()){
        $("doctorIcloudInboxState").textContent="Η ενημέρωση απέτυχε. Εμφανίζεται η τελευταία επιβεβαιωμένη λίστα.";
      }
    }finally{if(background===controller)background=null;}
  }
  for(const name of ["clinical:unauthenticated","clinical:authenticated"])
    window.addEventListener(name,()=>{background?.abort();background=null;});
  window.CockpitIcloudInbox = {open,close,sync};
})();
