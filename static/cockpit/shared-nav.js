(() => {
  "use strict";
  // Protected /clinical/login already sets the same-origin HttpOnly cookie.
  // A floating key entry is a convenience, not a new login authority.
  const ROOT = "/static/cockpit/";
  const shortcuts = [
    ["Ημέρα μου", "/static/cockpit/?view=day"],
    ["Αιτήματα ασθενών", "/static/cockpit/patient-requests/"],
    ["Εισερχόμενα ασθενών", "/static/cockpit/#icloud-mail"],
    ["Περιστατικά ιατρείου", "/static/cockpit/#office-cases"],
    ["Εβδομαδιαίο ημερολόγιο", "/static/clinical-calendar/"],
    ["Καταγραφή επίσκεψης", "/static/cockpit/visit-capture/"],
    ["RF · Ραδιοσυχνότητες", "/clinical/clinic-utilities/rf"],
    ["Παραπεμπτικό φυσιοθεραπείας", "/clinical/clinic-utilities/physio-referral"],
    ["Αναρρωτική άδεια", "/clinical/clinic-utilities/sick-leave"],
    ["Ιατρική έκθεση", "/clinical/clinic-utilities/medical-report"],
    ["Οστεοπόρωση", "/static/baseline-audit/"],
    ["Learning Hub", "/static/clinical-learning/"],
  ];

  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  };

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


Object.assign(paths,{plus:"M12 4v16M4 12h16",menu:"M3 6h18M3 12h18M3 18h18",left:"m15 6-6 6 6 6",eye:"M3 3l18 18M9 5Q17 3 22 12l-3 4 M15 19Q7 21 2 12l3-4M9 9a4 4 0 0 0 6 6",mail:"M3 5h18v14H3ZM3 6l9 7 9-7",users:"M3 21v-3q0-4 4-4h5q4 0 4 4v3M13 7a4 4 0 1 1-8 0 4 4 0 1 1 8 0M17 4q6 3 0 7m1 3q4 0 4 6",tasks:"M3 4h13M3 4v17h17V11m-12 0 4 4L22 4",pin:"M20 10q0 5-8 12-8-7-8-12a8 8 0 1 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0",more:"M5 12h.2M12 12h.2M19 12h.2",book:"M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14",star:"M3 12h4l3-9 4 18 3-9h4",lock:"M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3M12 14v3"});

  function icon(key) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg","svg");
    const path = document.createElementNS(svg.namespaceURI,"path");
    svg.setAttribute("viewBox","0 0 24 24");
    svg.setAttribute("aria-hidden","true");
    svg.classList.add("ce-icon");
    path.setAttribute("d",paths[key]);
    svg.append(path);
    return svg;
  }
  Object.assign(paths,{
    filters:"M3 7h8m5 0h5M3 17h4m5 0h9M11 5h5v4h-5zM7 15h5v4H7z",
    lab:"M9 3h6m-5 0v7L4 20h16l-6-10V3M7 15h10",
    spark:"M12 2Q12 12 2 12Q12 12 12 22Q12 12 22 12Q12 12 12 2M19 2v6m-3-3h6",
    folder:"M2 5h8l2 3h10v12H2zM2 10h20",
    blade:"M3 21l3-7L18 2l4 4L10 18zM6 14l4 4",
    exit:"M9 3H3v18h6M8 12h14m-5-5 5 5-5 5",
    tools:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
    search:"M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6",
    fold:"M5 15l7-7 7 7",
    arrow:"M3 12h18m-6-6 6 6-6 6",close:"M5 5l14 14M5 19 19 5"
  });
  window.CockpitIcon = icon;
  const destinations = [
    ["Ημέρα μου","home",ROOT+"?view=day"],
    ["Πρόγραμμα","calendar","/static/clinical-calendar/"],
    ["Ασθενείς","users",ROOT+"?view=patients"],
    ["Αιτήματα","inbox",ROOT+"patient-requests/"],
    ["Εισερχόμενα","mail",ROOT+"#icloud-mail"],
    ["Υποχρεώσεις","tasks",ROOT+"?view=obligations"],
    ["Γραμματέας","phone",ROOT+"?view=secretary"]
  ];
  // Only presentation choices, keyed by an authenticated staff principal.
  const layout = (() => {
    let prefix = null;
    let choices = new Map();
    function useActor(actor) {
      if (!window.CockpitLayout) return;
      const preferences = window.CockpitStartPage;
      const next = preferences?.layoutPrefix(actor) ?? null;
      if (prefix === next && next) return;
      prefix = next;
      choices = preferences?.readLayout(prefix) ?? new Map();
      window.dispatchEvent(new Event("cockpit:layout"));
    }
    function set(key, folded) {
      choices.set(key, folded);
      window.CockpitStartPage?.writeLayout(prefix,key,folded);
    }
    function toggle(label, change) {
      const button = element("button","ce-fold");
      button.type = "button";
      button.append(icon("fold"));
      button.onclick = change;
      button.showState = folded => {
        button.setAttribute("aria-expanded", String(!folded));
        button.title = (folded ? "Ανάπτυξη " : "Σύμπτυξη ") + label;
        button.setAttribute("aria-label",button.title);
      };
      return button;
    }
    function panel(section,key,label,notice) {
      const header = element("div","ce-fold-head");
      const button = toggle(label,()=>{
        set(key,!choices.get(key));
        update();
      });
      header.append(section.firstElementChild,button);
      section.prepend(header);
      if (notice) header.after(element("div","ce-fold-note",notice));
      function update() {
        const folded = choices.get(key) === true;
        section.classList.toggle("ce-folded",folded);
        button.showState(folded);
      }
      update();
      section.dataset.layoutKey = key;
      section.updateLayout = update;
    }
    return {useActor, panel, toggle, set, choice:key=>choices.get(key)};
  })();

  function workspace(nav,links,sections,menu,panel,access,home,setHome) {
    const doctor=!!document.getElementById("doctorMainView");
    const launch=(label,key,href)=>{
      const a=element("a","ce-global-button");
      a.href=href;a.append(icon(key),document.createTextNode(label));return a;
    };
    const briefing=launch("Daily Briefing","spark",ROOT+"?view=day#brief");
    sections[0].after(briefing);
    const chart=launch("Φάκελος","folder",ROOT+"?view=patients");
    chart.title="Επιλογή φακέλου από το μητρώο";
    chart.hidden=true;
    sections[2].after(chart);
    const cases=launch("Χειρουργεία","blade",ROOT+"#office-cases");

    const capture=launch("Καταγραφή επίσκεψης","plus",shortcuts[5][1]);

    const evening=launch("Κλείσιμο ημέρας","exit",ROOT+"?view=day#closing");
    links.append(evening);
    const rail=element("div","cx-rail");
    rail.append(home,links);
    nav.prepend(rail);
    function mark(){
      const visit=document.getElementById("visitWorkspacePatient");
      const showing=doctor&&!document.getElementById("doctorMainView").hidden;
      const inChart=showing&&!visit?.hidden&&!!visit?.querySelector(".pv-ready");
      if(chart.hidden===inChart)chart.hidden=!inChart;
      const sheet=showing&&document.querySelector(".cd.db-open");
      const current=inChart?chart:sheet?(sheet.querySelector(".db-dusk")?evening:briefing):
        location.hash==="#office-cases"?cases:null;
      if(!current&&showing&&visit?.hidden&&!location.hash&&!location.search.includes("patients")&&!location.search.includes("secretary"))sections[0].setAttribute("aria-current","page");
      for(const a of [chart,briefing,evening,cases])a.removeAttribute("aria-current");
      if(current){
        sections.forEach(a=>a.removeAttribute("aria-current"));
        current.setAttribute("aria-current","page");
      }
    }
    const main=document.querySelector("main");
    if(main)new MutationObserver(mark).observe(main,{attributes:true,attributeFilter:["hidden","class"],childList:true,subtree:true});
    mark();
    const shortcut=(name,key)=>{
      const b=element("button","ce-global-button");b.type="button";b.title=name;
      b.setAttribute("aria-label",name);b.append(icon(key));return b;
    };
    const tools=shortcut("Εργαλεία","tools");tools.id="cxTools";
    menu.after(tools);
    let picker;
    if(doctor){
      const search=shortcut("Αναζήτηση","search");
      menu.after(search);
      search.onclick=()=>{
        const field=document.getElementById("visitPatientSearch");
        if(field?.getClientRects().length){field.focus();field.scrollIntoView({block:"center"});}
        else if(window.CockpitStoredChart?.canLeave?.()!==false)location.assign(ROOT+"?view=patients");
      };
      tools.onclick=()=>window.CockpitTools(tools);
    }else{
      picker=element("dialog","cx-picker");picker.append(element("h2","","Εργαλεία"));
      for(const [name,url] of shortcuts.slice(6)){
        const a=launch(name,"arrow",url);a.target="_blank";a.rel="noopener noreferrer";picker.append(a);
      }
      const close=shortcut("Κλείσιμο","close");close.onclick=()=>picker.close();picker.append(close);
      document.body.append(picker);tools.onclick=()=>picker.showModal();
    }
    document.getElementById("ceGlobalAccessPanel").append(setHome);
    menu.replaceChildren(icon("menu"));
    panel.replaceChildren();
    for(const link of [cases,capture]){link.className="ce-global-shortcut";panel.append(link);}
    function collapse(){panel.hidden=true;menu.setAttribute("aria-expanded","false");}
    for(const a of links.children){
      if(a===chart)continue;
      const copy=a.cloneNode(true);copy.className="ce-global-shortcut";
      copy.removeAttribute("aria-current");panel.append(copy);
    }
    menu.setAttribute("aria-label","Πλοήγηση");
    const actions = nav.querySelector(".ce-global-actions");
    const narrow = matchMedia("(max-width: 570px)");
    const toggle = layout.toggle("μπάρας",()=>{
      layout.set("nav",!nav.classList.contains("ce-mini"));
      updateBar();
    });
    rail.append(toggle);
    for (const a of links.children) {
      a.setAttribute("aria-label",a.textContent);
      if (a !== chart) a.title = a.textContent;
      if (a !== sections[4] && a !== sections[6] && sections.includes(a)) {
        a.classList.add("ce-primary");
        panel.querySelectorAll("a").forEach(copy=>{
          if(copy.href===a.href)copy.classList.add("ce-primary");
        });
      }
    }
    function updateBar() {
      const mini = layout.choice("nav") ?? narrow.matches;
      if (!mini) collapse();
      nav.classList.toggle("ce-mini",mini);
      toggle.showState(mini);
      if (mini && menu.parentNode !== rail) {
        rail.prepend(home);
        rail.insertBefore(menu,toggle);
      } else if (!mini && menu.parentNode !== actions) {
        actions.prepend(home);
        home.after(menu);
      }
    }
    narrow.addEventListener("change",updateBar);
    window.addEventListener("cockpit:layout",()=>{
      updateBar();
      for (const section of document.querySelectorAll("[data-layout-key]")) section.updateLayout();
    });
    window.CockpitLayout = Object.freeze({panel:layout.panel,set:layout.set});
    layout.useActor(null);
    updateBar();

    nav.addEventListener("click",event=>{
      const target=event.target.closest("a,button");
      if(!target||target.target==="_blank"||target===menu||target===access||target===tools||event.metaKey||event.ctrlKey)return;
      if(panel.contains(target))collapse();
      if(target===chart){event.preventDefault();document.getElementById("visitSelectedName")?.scrollIntoView();return;}
      const day=doctor&&location.search!=="?view=secretary"&&location.search!=="?view=patients"&&
        !document.getElementById("doctorMainView").hidden&&!document.getElementById("visitWorkspaceHome").hidden;
      const brief=window.CockpitDailyBrief;
      if(day&&brief?.open&&[briefing.href,evening.href].includes(target.href)){
        event.preventDefault();event.stopPropagation();
        if(target.href===evening.href)brief.closeDay();else brief.open(0);
        document.querySelector(".db-sheet")?.scrollIntoView({block:"start"});
        return;
      }
      if(brief?.active?.()&&(target.matches("a")||target.title==="Αναζήτηση")){
        if(!brief.depart()){event.preventDefault();event.stopPropagation();return;}
        if(target.href===sections[0].href){event.preventDefault();event.stopPropagation();}
      }
    },true);
  }

  function buildBar(nav, actions, home, setHome, menu, panel, access) {
    nav.classList.add("ce-bar");
    home.classList.add("ce-logo");
    home.replaceChildren(icon("star"),element("strong","","Clinical Cockpit"));
    actions.prepend(home);
    const links=element("div","ce-links");
    const sections=destinations.map(([title,key,href],i)=>{
      const a=element("a","ce-global-button");
      a.href=href;
      a.append(icon(key),document.createTextNode(title));
      links.append(a);
      if (i===2 || i===5 || i===6) {
        const mobile=a.cloneNode(true);
        mobile.className="ce-global-shortcut ce-compact";
        panel.append(mobile);
      }
      return a;
    });
    const highlight=()=>{
      const active=location.pathname.includes("/patient-requests/")?3:
        location.pathname.startsWith("/static/clinical-calendar/")?1:
        !document.getElementById("doctorMainView")?-1:
        !document.getElementById("doctorObligationsView")?.hidden?5:
        !document.getElementById("doctorIcloudInboxView")?.hidden?4:
        document.getElementById("doctorMainView").hidden?-1:
        location.search==="?view=secretary" && !document.getElementById("visitWorkspaceHome").hidden?6:
        document.getElementById("visitWorkspaceHome").hidden || location.search==="?view=patients"?2:0;
      sections.forEach((a,i)=>i===active?a.setAttribute("aria-current","page"):a.removeAttribute("aria-current"));
    };
    highlight();
    window.addEventListener("cockpit:view-changed",highlight);
    const main=document.querySelector("main.shell");
    if(main) new MutationObserver(highlight).observe(main,{attributes:true,attributeFilter:["hidden"],subtree:true});
    menu.replaceChildren(element("span","ce-wide","Περισσότερα"),icon("menu"));
    menu.setAttribute("aria-label","Περισσότερες λειτουργίες");
    panel.append(setHome);
    if (document.getElementById("doctorMainView")) {
      for(const [label,key,view] of [["Κλήσεις Γραμματείας","phone","calls"],["Οι εργασίες μου · Notion","tasks","notion"]]){
        const a=element("a","ce-global-button pv-direct");
        a.href=ROOT+"?view="+view;
        a.title=label;a.setAttribute("aria-label",label);a.append(icon(key));
        access.before(a);
        const item=element("a","ce-global-shortcut",label);item.href=ROOT+"?view="+view;panel.append(item);
      }
      const create=element("button","ce-global-button pv-new");
      create.type="button";create.append(icon("plus"),element("span","ce-wide","Ενέργειες"));
      create.setAttribute("aria-label","Γρήγορες ενέργειες");
      create.onclick=()=>document.getElementById("doctorActionsButton")?.click();
      access.before(create);
    }
    access.replaceChildren(icon("lock"));
    access.setAttribute("aria-label","Πρόσβαση");
    const mask=element("button","ce-global-button");
    mask.type="button";mask.append(icon("eye"));
    mask.title="Απόκρυψη οθόνης";mask.setAttribute("aria-label",mask.title);
    const shield=element("dialog","ce-shield");
    const reveal=element("button","ce-global-button","Εμφάνιση οθόνης");
    shield.append(reveal);
    mask.onclick=()=>{document.body.append(shield);shield.showModal();};
    shield.onclose=()=>shield.remove();
    reveal.onclick=()=>shield.close();
    menu.before(links);
    access.before(mask);
    nav.addEventListener("click",event=>{
      if(!event.defaultPrevented&&event.button===0&&!event.ctrlKey&&!event.metaKey&&!event.shiftKey&&!event.altKey&&
         event.target.closest("a")?.href===sections[4].href&&sections[0].getAttribute("aria-current")==="page"&&
         typeof window.CockpitOpenIcloudMail==="function"){
        event.preventDefault();
        if(!panel.hidden){panel.hidden=true;menu.setAttribute("aria-expanded","false");}
        window.CockpitOpenIcloudMail(null,"clinical");
        return;
      }
      if(event.target.closest("a") && window.CockpitStoredChart?.canLeave?.()===false) event.preventDefault();
    });
    if(document.body.classList.contains("cx"))workspace(nav,links,sections,menu,panel,access,home,setHome);
    const tools=document.querySelector(".pr-page .tools");
    if(tools && document.getElementById("refresh"))tools.append(document.getElementById("refresh"));
  }
  // Standalone tools have no home controller. Keep only the count in the bar.
  function watchPriorityCalls(nav) {
    if (document.getElementById("doctorMainView") || window.CockpitSynthetic) return;
    const indicator = element("a","ce-call-indicator");
    indicator.href = ROOT+"?view=day";
    indicator.target = "_blank";
    indicator.rel = "noopener noreferrer";
    indicator.hidden = true;
    indicator.setAttribute("aria-live","polite");
    nav.after(indicator);
    const position=()=>{indicator.style.top=nav.offsetHeight+"px";};
    new ResizeObserver(position).observe(nav);
    position();
    let pending, last;
    function clear() {
      pending?.abort();
      pending = undefined;
      last = undefined;
      indicator.hidden = true;
      indicator.textContent = "";
    }
    async function check() {
      if (document.hidden || pending) return;
      const controller = new AbortController();
      pending = controller;
      try {
        const response = await fetch((window.CockpitClinicalBase||"/clinical")+"/reception-calls/requests", {
          credentials:"same-origin", cache:"no-store",
          signal:AbortSignal.any([controller.signal,AbortSignal.timeout(20000)])
        });
        if (controller.signal.aborted) return;
        if ([401,403].includes(response.status)) return clear();
        if (!response.ok) throw Error();
        const data = await response.json();
        if (controller.signal.aborted) return;
        if (data.source!=="reception_requests" || !Array.isArray(data.requests)) throw Error();
        const count = data.requests.filter(r=>r.urgent===true && r.handled!==true).length;
        const partial = data.coverage==="ambiguous_identity";
        last = count;
        indicator.textContent = (count ? "Κλήσεις με ένδειξη προτεραιότητας · "+count : "")+
          (partial ? " · Αβέβαιη ταυτοποίηση" : "")+" ↗";
        indicator.hidden = !count && !partial;
      } catch {
        if (controller.signal.aborted) return;
        indicator.hidden = false;
        indicator.textContent = "Αιτήματα · Αποτυχία ενημέρωσης"+(last ? " · Τελευταία ένδειξη "+last : "");
      } finally {
        if (pending===controller) pending=undefined;
      }
    }
    window.addEventListener("clinical:unauthenticated",clear);
    window.addEventListener("clinical:authenticated",check);
    window.addEventListener("pagehide",clear);
    window.addEventListener("pageshow",check);
    window.addEventListener("focus",check);
    document.addEventListener("visibilitychange",()=>document.hidden?clear():check());
    window.setInterval(check,120000);
    check();
  }
  function boot() {
    if (document.getElementById("ceGlobalNav")) return;
    const nav = element("nav", "ce-global-nav");
    nav.id = "ceGlobalNav";
    nav.setAttribute("aria-label", "Κοινή πλοήγηση Cockpit");
    const actions = element("div", "ce-global-actions");
    const home = element("a", "ce-global-button");
    const startPage = window.CockpitStartPage;
    home.href = startPage?.href?.() || ROOT;
    home.title = "Άνοιγμα αρχικής σελίδας";
    home.append(element("span", "ce-global-glyph", "⌂"), document.createTextNode("Αρχική"));

    const setHome = element("button", "ce-global-button ce-set-home");
    setHome.id = "ceSetHome";
    setHome.type = "button";
    setHome.hidden = true;

    const actionsButton = element("button", "ce-global-button");
    actionsButton.type = "button";
    actionsButton.id = "ceGlobalShortcuts";
    actionsButton.setAttribute("aria-expanded", "false");
    actionsButton.append(element("span", "ce-global-glyph", "⌘"),
      document.createTextNode("Συντομεύσεις"));

    const keyButton = element("button", "ce-global-button");
    keyButton.id = "ceGlobalKey";
    keyButton.type = "button";
    keyButton.title = "Προστατευμένη πρόσβαση — σύνδεση ή επανασύνδεση";
    keyButton.setAttribute("aria-expanded", "false");
    keyButton.append(element("span", "ce-global-glyph", "🔑"),
      document.createTextNode("Πρόσβαση"));

    const shortcutPanel = element("section", "ce-global-popover");
    shortcutPanel.id = "ceGlobalShortcutsPanel";
    shortcutPanel.hidden = true;
    shortcutPanel.setAttribute("aria-label", "Συντομεύσεις");
    shortcutPanel.append(element("h2", "", "Άνοιγμα λειτουργίας"));
    shortcuts.forEach(([label, url]) => {
      if (url === "/static/cockpit/patient-requests/" && window.CockpitSynthetic === true) return;
      const a = element("a", "ce-global-shortcut");
      a.href = url;
      a.append(document.createTextNode(label), element("span", "", "›"));
      shortcutPanel.append(a);
    });

    // Stale bootstrap/probe results cannot overwrite a new staff principal.
    let authRevision = 0;
    const accessPanel = element("section", "ce-global-popover");
    accessPanel.id = "ceGlobalAccessPanel";
    accessPanel.hidden = true;
    accessPanel.setAttribute("aria-label", "Clinical Key");
    accessPanel.append(element("h2", "", "Πρόσβαση στο Cockpit"));
    const explanation = element("p", "",
      "Μία σύνδεση για τις προστατευμένες οθόνες. Αν λείπει το πρόγραμμα της Γραμματείας, το κλειδί δεν διορθώνει απαραίτητα την πηγή.");
    accessPanel.append(explanation);
    const form = element("form");
    form.id = "ceGlobalLoginForm";
    const label = element("label", "", "Κλειδί πρόσβασης");
    const input = element("input");
    input.id = "ceGlobalKeyInput";
    input.type = "password";
    input.autocomplete = "current-password";
    input.required = true;
    label.append(input);
    const submit = element("button", "ce-global-submit", "Σύνδεση");
    submit.type = "submit";
    const status = element("p", "ce-global-status");
    status.id = "ceGlobalAuthStatus";
    status.setAttribute("role", "status");
    form.append(label, submit, status);
    accessPanel.append(form);
    actions.append(home, setHome, actionsButton, keyButton, shortcutPanel, accessPanel);
    nav.append(actions);
    document.body.insertBefore(nav, document.body.firstChild);
    watchPriorityCalls(nav);

    if(document.createElementNS && window.CockpitSynthetic!==true &&
       (!document.getElementById("doctorMainView") || document.querySelector('script[src*="clinical-day.js"]')))
      buildBar(nav,actions,home,setHome,actionsButton,shortcutPanel,keyButton);
    const syncStartPage = () => {
      if (!startPage) { setHome.hidden = true; home.href = ROOT; return; }
      home.href = startPage.href();
      home.title = "Άνοιγμα αρχικής σελίδας: " + startPage.label();
      const here = startPage.current();
      setHome.hidden = !here;
      if (!here) return;
      const selected = startPage.read() === here;
      setHome.textContent = selected ? "✓ Αρχική σελίδα" : "Ορισμός ως αρχικής";
      setHome.title = selected ? "Αυτή είναι η αρχική σου σελίδα" :
        "Να ανοίγει πρώτη: " + startPage.label(here);
      setHome.setAttribute("aria-pressed", String(selected));
    };
    setHome.addEventListener("click", () => {
      const here = startPage?.current?.();
      if (here && startPage.write(here)) syncStartPage();
    });
    window.addEventListener("hashchange", syncStartPage);
    window.addEventListener("cockpit:view-changed", syncStartPage);
    window.addEventListener("cockpit:start-page-changed", syncStartPage);
    window.addEventListener("storage", event => {
      if (event?.key === startPage?.key) syncStartPage();
    });
    syncStartPage();

    const close = () => {
      shortcutPanel.hidden = true;
      accessPanel.hidden = true;
      actionsButton.setAttribute("aria-expanded", "false");
      keyButton.setAttribute("aria-expanded", "false");
      input.value = "";
    };
    const openPanel = panel => {
      const wasOpen = !panel.hidden;
      close();
      panel.hidden = wasOpen;
      if (panel.hidden) return;
      (panel === accessPanel ? keyButton : actionsButton)
        .setAttribute("aria-expanded", "true");
      if (panel === accessPanel) {
        status.textContent = "Έλεγχος σύνδεσης…";
        status.dataset.kind = "";
        // Auth probe is read-only; no provider, patient or schedule API.
        const probeRevision=authRevision;
        fetch("/clinical/status", {credentials:"same-origin", cache:"no-store"})
          .then(r => {
            if (panel.hidden||probeRevision!==authRevision) return;
            status.textContent = r.ok ? "Συνδεδεμένο. Μπορείς να αλλάξεις κλειδί." :
              r.status === 401 || r.status === 403 ? "Απαιτείται σύνδεση." :
              "Δεν ήταν δυνατός ο έλεγχος. Μπορείς να δοκιμάσεις σύνδεση.";
            if (!r.ok && (r.status === 401 || r.status === 403)) {
              fetch((window.CockpitClinicalBase||"/clinical")+"/staff-session", {credentials:"same-origin", cache:"no-store"})
                .then(async staff => {
                  if (staff.ok&&!panel.hidden&&probeRevision===authRevision) {
                    const identity=await staff.json();
                    if(panel.hidden||probeRevision!==authRevision)return;
                    window.CockpitStaffRole=identity.staff_role;
                    layout.useActor(identity);
                    status.textContent="Συνδεδεμένο προσωπικό: "+
                      (identity.staff_role==="secretary"?"γραμματεία":"γιατρός")+".";
                  }
                }).catch(()=>{});
            }
          })
          .catch(() => {
            if (!panel.hidden&&probeRevision===authRevision)
              status.textContent = "Δεν ήταν δυνατός ο έλεγχος σύνδεσης.";
          });
        input.focus();
      }
    };

    actionsButton.addEventListener("click", () => openPanel(shortcutPanel));
    keyButton.addEventListener("click", () => openPanel(accessPanel));
    document.addEventListener("pointerdown", e => {
      if (!nav.contains(e.target)) close();
    });
    document.addEventListener("keydown", e => {
      if (e.key === "Escape") close();
    });
    form.addEventListener("submit", async e => {
      e.preventDefault();
      const key = input.value;
      input.value = "";
      if (!key || submit.disabled) return;
      const loginRevision=++authRevision;
      submit.disabled = true;
      status.dataset.kind = "";
      status.textContent = "Σύνδεση…";
      try {
        const response = await fetch("/clinical/login", {
          method: "POST",
          credentials: "same-origin",
          cache: "no-store",
          headers: {"Content-Type":"application/json"},
          body: JSON.stringify({key}),
        });
        if(loginRevision!==authRevision)return;
        if (!response.ok) {
          status.dataset.kind = "error";
          status.textContent = response.status === 401 ? "Λανθασμένο Clinical Key." :
            response.status === 503 ? "Η κλινική σύνδεση δεν είναι ρυθμισμένη." :
            "Δεν ολοκληρώθηκε η σύνδεση. Δοκίμασε ξανά.";
          return;
        }
        const result=await response.json();
        if(loginRevision!==authRevision)return;
        window.CockpitStaffRole=result.staff_role||null;
        status.dataset.kind = "success";
        status.textContent = result.staff_role==="secretary"?
          "Συνδέθηκες ως γραμματεία. Πρόσβαση μόνο σε επιτρεπόμενες προβολές.":
          "Συνδέθηκες. Οι κλινικές προβολές ανανεώνονται.";
        window.dispatchEvent(new Event("clinical:authenticated"));
      } catch (_) {
        if(loginRevision!==authRevision)return;
        status.dataset.kind = "error";
        status.textContent = "Αποτυχία σύνδεσης. Έλεγξε το δίκτυο και δοκίμασε ξανά.";
      } finally {
        submit.disabled = false;
      }
    });
    // A protected consumer can request the common key panel, without embedding
    // a second password form or keeping any secret in local/session storage.
    window.addEventListener("clinical:request-login", () => openPanel(accessPanel));
    window.addEventListener("clinical:unauthenticated",()=>{
      authRevision++;
      window.CockpitStaffRole=null;
      layout.useActor(null);
    });
    // Role is only a presentation hint. Server validates every protected request.
    function refreshActor() {
      const revision=++authRevision;
      fetch((window.CockpitClinicalBase||"/clinical")+"/staff-session",{credentials:"same-origin",cache:"no-store"})
        .then(r=>r.ok?r.json():null)
        .then(v=>{
          if(revision===authRevision){
            window.CockpitStaffRole=v?.staff_role||null;
            layout.useActor(v);
          }
        })
        .catch(()=>{
          if(revision===authRevision)window.CockpitStaffRole=null;
        });
    }
    if(window.CockpitLayout)window.addEventListener("clinical:authenticated",()=>{
      layout.useActor(null);
      refreshActor();
    });
    refreshActor();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
