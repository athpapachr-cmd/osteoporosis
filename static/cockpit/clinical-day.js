(() => {
  "use strict";
  if (window.CockpitSynthetic || !window.CockpitIcon) return;
  const $ = id => document.getElementById(id);
  const home=$("visitWorkspaceHome"), root=$("doctorAttentionList");
  const base=(window.CockpitClinicalBase||"/clinical"), api=base+"/reception-calls/requests";
  const secretary=location.search==="?view=secretary";
  const requests="/static/cockpit/patient-requests/", week="/static/clinical-calendar/";
  const nav=window.CockpitHomeAttentionNavigation;
  const zone="Asia/Nicosia", fmt=options=>new Intl.DateTimeFormat("el-CY",{timeZone:zone,...options});
  const time=fmt({hour:"2-digit",minute:"2-digit",hourCycle:"h23"});
  const short=fmt({day:"numeric",month:"short"});
  const full=fmt({weekday:"long",day:"numeric",month:"long",year:"numeric"});
  const iso=new Intl.DateTimeFormat("en-CA",{timeZone:zone,year:"numeric",month:"2-digit",day:"2-digit"});
  const today=()=>iso.format(Date.now());
  const dayLabel=d=>!Number.isFinite(Date.parse(d+"T12:00Z"))?"Έλεγχος ημερομηνίας":
    d===today()?"Σήμερα":short.format(new Date(d+"T12:00Z"));
  const stamp=d=>dayLabel(iso.format(new Date(d)))+" · "+time.format(new Date(d));
  const norm=s=>s.normalize("NFD").replace(/\p{M}/gu,"").trim().toLowerCase().replace(/\s+/g," ");
  const title={osteoporosis:"Οστεοπόρωση",prescription:"Συνταγές",results:"Αποτελέσματα",appointment:"Ραντεβού",
    callback:"Επανακλήσεις",message:"Μηνύματα",medication:"Αγωγή",referral:"Παραπεμπτικά",documents:"Έγγραφα"};
  const icon=window.CockpitIcon;
  function el(tag,cls="",...children){
    const item=document.createElement(tag);
    if(cls)item.className=cls;
    item.append(...children.filter(x=>x!=null));
    return item;
  }
  function button(label,fn,cls="cd-btn"){
    const b=el("button",cls,label); b.type="button";b.onclick=fn;return b;
  }
  function link(label,href,cls="cd-link",external=false){
    const a=el("a",cls,label);a.href=href;
    if(external){a.target="_blank";a.rel="noopener noreferrer";}
    return a;
  }
  const heading=(glyph,label,...rest)=>el("h2","cd-title",icon(glyph),label,...rest);
  const pill=n=>el("span","cd-count",String(n));
  const dialog=el("dialog","cd-dialog");
  dialog.setAttribute("aria-labelledby","cd-title");
  document.body.append(dialog);
  let viewingCheck=null;
  function show(label,...body){
    viewingCheck=null;
    const h=el("h2","",label);h.id="cd-title";
    const close=button("×",()=>dialog.close(),"cd-dialog-close");
    close.setAttribute("aria-label","Κλείσιμο");close.title="Κλείσιμο";
    dialog.replaceChildren(el("div","cd-dialog-head",h,close),...body.filter(x=>x!=null));
    if(!dialog.open)dialog.showModal();
  }
  dialog.onclose=()=>{if(!dialog.open)dialog.replaceChildren();};
  const clock=el("span"), count=pill(0), last=el("span"), feedback=el("div","cd-feedback");
  feedback.setAttribute("role","status");
  const calendarNotice=el("div","cd-feedback");
  calendarNotice.setAttribute("role","status");
  const demo=$("captureTestPatient");
  const sources=button("Πηγές",()=>show("Πηγές ημέρας",...coverage().map(s=>el("p","",s)),
    el("p","","Οι υπενθυμίσεις επανάκλησης εμφανίζονται σε αυτό το πρόγραμμα περιήγησης όταν είναι ανοιχτή η Ημέρα μου."),demo));
  sources.setAttribute("aria-label","Πηγές");
  const sourceNotice=el("div","day-source-note");
  sourceNotice.hidden=true;
  const search=$("visitPatientSearch"), searchBlock=search.parentElement;
  const searchMenu=el("div","cd-results");
  const add=button("Καταγραφή επίσκεψης",()=>window.CockpitPatientEntry.open({capture:true,name:search.value}),"cd-btn cd-main");
  add.prepend(icon("plus"));
  const tools=el("div","cd-tools",add);
  search.placeholder="Ασθενής ή λειτουργία…";
  searchBlock.append(searchMenu,button("⌘ K",()=>$("doctorActionsButton").click(),"cd-key"));
  const hero=el("div","cd-hero",el("div","",el("h1","","Ημέρα μου"),el("div","cd-meta",clock,sources)),tools);
  if(!secretary){tools.append(sources);hero.append(sourceNotice);}
  if(secretary){
    home.classList.add("cd-secretary");
    hero.replaceChildren(el("div","",el("h1","","Γραμματέας"),el("div","cd-meta",clock,sources)),
      el("div","cd-actions",link("Ιστορικό κλήσεων","?view=calls"),link("Ημέρα μου","?view=day")));
    tools.hidden=true;hero.append(tools,sourceNotice);
  }
  const hours=secretary?null:window.CockpitClinicHours?.create({
    valid:()=>!!session&&!home.hidden&&!$("doctorMainView").hidden&&!home.classList.contains("db-open"),
    denied:()=>window.dispatchEvent(new Event("clinical:unauthenticated"))
  });
  home.prepend(hero,feedback,calendarNotice);
  if(hours){
    const hoursToggle=hours.node.querySelector(".ch-toggle");
    hero.firstElementChild.append(hoursToggle);
    hero.after(hours.node);
    new MutationObserver(()=>{
      if(home.hidden||$("doctorMainView").hidden||home.classList.contains("db-open"))hours.reset();
    }).observe(home,{attributes:true,attributeFilter:["hidden","class"]});
    new MutationObserver(()=>{if($("doctorMainView").hidden)hours.reset();})
      .observe($("doctorMainView"),{attributes:true,attributeFilter:["hidden"]});
  }
  home.classList.add("cd");
  const dock=el("details","day-dock");
  $("doctorMainView").prepend(dock);
  const footer=el("div","cd-between cd-foot",last);
  home.append(footer);
  // Keep the command owners and their live badges. The peeks are distinct
  // from navigating to the full inbox or obligations screen.
  const quick=el("div","cd-quick");
  for(const [id,label,glyph] of [["doctorInboxButton","Μη αναγνωσμένα","mail"],["doctorTasksButton","Πρόσφατες υποχρεώσεις","tasks"]]){
    const b=$(id);
    b.querySelector("[aria-hidden]").replaceWith(icon(glyph),document.createTextNode(label));
    quick.append(b);
  }
  if($("patientEntryHome"))quick.append($("patientEntryHome"));
  if(demo){
    demo.remove();
    demo.addEventListener("click",()=>dialog.close());
  }
  const agendaPanel=home.querySelector(".cockpit-appointment-panel");
  const more=el("details","day-more",el("summary","","Λοιπές υποχρεώσεις"),quick);
  quick.prepend(searchBlock);
  quick.append(button("Όλα τα email →",()=>window.CockpitOpenIcloudMail(),"cd-link"));
  footer.before(more);
  agendaPanel.classList.add("cd-unfold");
  const unfold=button("",()=>{agendaPanel.classList.toggle("cd-unfold");syncAgenda();},"cd-link cd-unfold-button");
  let agendaLabel="";
  function syncAgenda(){
    const open=agendaPanel.classList.contains("cd-unfold");
    unfold.textContent=open?"⌃":(agendaLabel||"Ανάπτυξη")+" ⌄";
    unfold.title=open?"Σύμπτυξη προγράμματος":"Ανάπτυξη προγράμματος";
    unfold.setAttribute("aria-label",unfold.title);
    unfold.setAttribute("aria-expanded",String(open));
  }
  const first=home.querySelector(".home-agenda-heading h3");
  first.replaceChildren(icon("calendar"),link("Πρόγραμμα",week,"cd-link",true),count);
  first.className="cd-title";first.after(unfold,link("Πλήρες ημερολόγιο →",week,"cd-link cx-week",true));
  const dayTools=el("div","cd-meta");
  for(const [text,id,label] of [["‹","doctorDayPrevious","Προηγούμενη ημέρα"],["Σήμερα","","Πρόγραμμα ημέρας"],["›","doctorDayNext","Επόμενη ημέρα"]]){
    const b=button(text,()=>{
      $("doctorDateButton").click();
      if(id)$(id)?.click();
    },id?"cd-btn":"cd-link");
    b.setAttribute("aria-label",label);dayTools.append(b);
  }
  $("homeAgendaRefresh").before(dayTools);
  $("homeAgendaRefresh").className="cd-link";
  home.querySelector(".clinical-calendar-actions .clinical-sidebar-link")?.remove();
  const info=home.querySelector(".home-agenda-coverage");
  info.querySelector("summary").textContent="ⓘ Πληροφορίες";
  info.after($("homeAgendaRefresh"));
  const shortcuts=[["Πρόγραμμα",week],["Αιτήματα ασθενών",requests],["Εισερχόμενα","/static/cockpit/#icloud-mail"],
    ["Υποχρεώσεις","?view=obligations"],["Ιατρείο","/static/cockpit/#office-cases"],["Οστεοπόρωση","/static/baseline-audit/"]];
  function searchLinks(){
    const term=norm(search.value);
    searchMenu.replaceChildren(...shortcuts.filter(([s])=>term && norm(s).includes(term)).map(([s,h])=>link(s,h)));
    searchMenu.hidden=false;
  }
  search.addEventListener("input",searchLinks);
  search.addEventListener("focus",searchLinks);
  search.addEventListener("keydown",e=>{if(e.key==="Escape")searchMenu.hidden=true;});
  document.addEventListener("pointerdown",e=>{if(!searchBlock.contains(e.target))searchMenu.hidden=true;});
  const view=new URLSearchParams(location.search).get("view");
  if(view==="patients") {home.classList.add("cd-patients");}
  if(view==="obligations")$("homeOpenObligations").click();

  // Reception is the only owner of the two independent completion states.
  const observed=new Map();
  let clinical, userEpoch, session, calls=null, calendar=null, missingSummary=null, loaded=0, failed=[], changed=[];
  let summaryReview=null, summaryReviewPartial=false, summaryReviewPending=false, summaryReviewTicket=0;
  let tab="today", topic="", all=false, busy=false, loading=false, queued=false, timer, dueTimer;
  const retryPrefix="ce.retry.v1.";
  const retries=new Map();
  const colorLabels={red:"Κόκκινο · Προσοχή",amber:"Κεχριμπαρένιο · Ενέργεια",blue:"Γαλάζιο · Ενημέρωση"};
  const cardColor=row=>window.CockpitCallColour?.get(row)||null;
  // Only successful receipts observed in this page, never the incoming call time.
  const confirmed=new Map();
  const receiptKey=(check,id)=>(check?"booking:":"request:")+id;
  function confirmation(check,row){
    const key=receiptKey(check,row.todo_id);
    if(!row.handled)confirmed.delete(key);
    const at=confirmed.get(key);
    return at&&iso.format(at)===today()?at:null;
  }
  async function retryKey(id){
    const digest=await crypto.subtle.digest("SHA-256",new TextEncoder().encode(id));
    return retryPrefix+Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,"0")).join("");
  }
  function clearRetry(row){
    const saved=retries.get(row.todo_id);
    retries.delete(row.todo_id);
    if(saved)try{localStorage.removeItem(saved.key);}catch{}
  }
  async function readRetries(rows,active){
    try{
      const keys=Object.keys(localStorage).filter(k=>k.startsWith(retryPrefix));
      const found=new Map();
      for(const key of keys){
        const date=Number(localStorage.getItem(key));
        if(!Number.isFinite(date)||date<Date.now()-86400000||date>Date.now()+86400000)localStorage.removeItem(key);
        else found.set(key,date);
      }
      const entries=found.size?await Promise.all(rows.filter(r=>r.todo_id).map(async r=>[r,await retryKey(r.todo_id)])):[];
      if(active!==session)return;
      retries.clear();
      for(const [row,key] of entries){
        if(!found.has(key))continue;
        if(row.handled)localStorage.removeItem(key);
        else retries.set(row.todo_id,{key,date:found.get(key)});
      }
    }catch{if(session===active)retries.clear();}
  }
  let handoffs=null, section="open", directoryTicket=0, assignments=null, assignmentTicket=0, assignmentsAt=0, assignmentFilter="open";
  let handoffsAt=0, secretaryCategory="all", secretaryPeriod="all", secretaryQuery="", secretarySort="priority", secretaryCallbacks=false, secretaryFrom="", secretaryTo="", secretaryMore=false;
  let secretarySide=false;
  try { secretarySide=localStorage.getItem("ce.secretary.side.v1")==="open"; } catch {}
  const hiddenAlerts=new Map();
  const summaryRefreshText=()=>Array.isArray(summaryReview)?
    "Ενημέρωση συνοψών · εμφανίζεται η τελευταία επιβεβαιωμένη εικόνα.":"Γίνεται έλεγχος συνοψών…";
  function summaryRefreshNotice(){
    const note=el("small","cd-hint summary-review-refresh",summaryRefreshText());
    note.hidden=!summaryReviewPending;return note;
  }
  function setSummaryReviewPending(value){
    summaryReviewPending=value;
    root.querySelectorAll(".summary-review-refresh").forEach(note=>{note.textContent=summaryRefreshText();note.hidden=!value;});
  }
  async function loadSummaryReview(){
    if(!session)return;
    const active=session,ticket=++summaryReviewTicket;
    const before=JSON.stringify([summaryReview,summaryReviewPartial]);
    setSummaryReviewPending(true);
    try{
      const data=await read(base+"/reception-calls/summary-review",active);
      if(active!==session||ticket!==summaryReviewTicket)return;
      if(data?.source!=="call_summary_review"||!["available","partial"].includes(data.coverage)||
         !Array.isArray(data.items)||data.items.length>200||data.items.some(item=>!item||
           typeof item.name!=="string"||typeof item.excerpt!=="string"||item.excerpt.length>351||typeof item.call_handled!=="boolean"||
           typeof item.logged_at!=="string"||!Number.isFinite(Date.parse(item.logged_at))))throw Error();
      summaryReview=data.items;summaryReviewPartial=data.coverage==="partial";
    }catch{
      if(active!==session||ticket!==summaryReviewTicket)return;
      summaryReview=false;summaryReviewPartial=true;
    }
    setSummaryReviewPending(false);
    if(before!==JSON.stringify([summaryReview,summaryReviewPartial]))draw();
  }
  async function loadHandoffs(){
    if(!secretary||!session||window.CockpitStaffRole==="secretary")return;
    const active=session,ticket=++directoryTicket;
    const before=JSON.stringify(handoffs);
    try{
      const data=await read(base+"/patients-v2",active);
      if(active!==session||ticket!==directoryTicket)return;
      if(!Array.isArray(data))throw Error();
      const waiting=[];
      for(const person of data){
        if(!person.id||typeof person.name!=="string"||!Array.isArray(person.tasks))throw Error();
        for(const t of person.tasks){
          if(typeof t.text!=="string")continue;
          if(t.personal!==true&&t.responsible_role==="secretary"&&t.id)
            waiting.push({id:person.id,name:person.name,text:t.text,due:t.due,personal:false,pending:t.id,assignment:t.assignment,assignment_storage_ready:t.assignment_storage_ready});
        }
      }
      handoffs=waiting.sort((a,b)=>(a.due||"9999").localeCompare(b.due||"9999"));
      handoffsAt=Date.now();
    }catch{
      if(active!==session||ticket!==directoryTicket)return;
      handoffs=false;
    }
    if(before!==JSON.stringify(handoffs))draw();
  }
  async function loadAssignments(){
    if(!session||window.CockpitStaffRole==="secretary")return;
    const active=session,ticket=++assignmentTicket;
    const before=JSON.stringify(assignments);
    try{
      const rows=await window.CockpitAssignments.read(active.signal);
      if(active!==session||ticket!==assignmentTicket)return;
      assignments=rows;assignmentsAt=Date.now();
    }catch{
      if(active!==session||ticket!==assignmentTicket)return;
      assignments=false;
    }
    if(before!==JSON.stringify(assignments))draw();
  }
  function callable(row){
    const digits=String(row.phone||"").replace(/[ ()-]/g,"");
    return row.todo_id&&row.handled===false&&/^\+?[0-9]{5,15}$/.test(digits)?digits:null;
  }
  function requestTool(row){
    if(!row||row.handled!==false||!row.todo_id)return null;
    const request=norm(row.summary||"");
    const shortcut=/αδει[αε]ς? ασθενει|αναρρωτικ/.test(request)?["Άδεια","sick-leave"]:
      /παραπεμπτικ|παραπομπ/.test(request)&&request.includes("φυσιοθεραπ")?["Φυσιοθεραπεία","physio-referral"]:
      /ιατρικ[ηω].{0,6} εκθεσ/.test(request)&&!request.includes("αντιγραφ")?["Έκθεση","medical-report"]:null;
    if(!shortcut)return null;
    const tool=link(shortcut[0]+" ↗",base+"/clinic-utilities/"+shortcut[1],"cd-link");
    tool.target="_blank";
    tool.rel="noopener";
    return tool;
  }
  function dial(row){
    const digits=callable(row);
    if(!digits)return null;
    const active=session;
    const b=button("Κλήση · "+row.phone,()=>{
      if(active!==session||busy||!valid(row,false)||!calls.includes(row)||row.handled!==false){
        feedback.replaceChildren("Η κλήση δεν ξεκίνησε. Άνοιξε ξανά το τρέχον αίτημα.");
        if(dialog.open)dialog.close();
        return;
      }
      location.assign("tel:"+digits);
    },"cd-btn cd-main");
    b.disabled=busy||!valid(row,false);
    return b;
  }
  function secretaryView(){
    if(window.CockpitStaffRole==="secretary"){
      root.replaceChildren(el("p","cd-warning","Η σελίδα είναι διαθέσιμη στον γιατρό."));return;
    }
    // Never transfer focus between request actions, which can share a label.
    const activeElement=document.activeElement;
    const focused=root.contains(activeElement)&&activeElement.matches('.ss-tools .ss-search, .ss-tools select, .ss-tools input[type="date"]')?activeElement:null;
    const focusLabel=focused?.getAttribute("aria-label"),focusTag=focused?.tagName;
    let selection=null;
    if(focused instanceof HTMLInputElement && ["search","text","tel"].includes(focused.type))
      selection=[focused.selectionStart,focused.selectionEnd,focused.selectionDirection];
    const available=!!calls&&!failed.includes("Αιτήματα"),rows=available?calls:[];
    const uncertain=rows.some(r=>r.handled===null);
    const categories={all:["Όλα",[]],appointment:["Ραντεβού",["appointment"]],results:["Αποτελέσματα",["results"]],
      referral:["Παραπεμπτικά",["referral"]],documents:["Έγγραφα",["documents"]],message:["Μηνύματα",["message"]],
      medication:["Φάρμακα",["medication","prescription"]],other:["Λοιπά",["osteoporosis"]]};
    const inCategory=(r,key)=>key==="all"||categories[key][1].some(t=>r.types.includes(t))||
      (key==="other"&&!r.types.some(t=>Object.entries(categories).some(([k,v])=>k!=="all"&&k!=="other"&&v[1].includes(t))));
    const dateOf=r=>{const d=Date.parse(r.logged_at);return Number.isFinite(d)?iso.format(d):"";};
    const matchesOtherFilters=r=>{
      const d=dateOf(r);
      if(secretaryPeriod==="today"&&d!==today()||secretaryPeriod==="earlier"&&(!d||d>=today())||
        secretaryPeriod==="custom"&&(!d||(secretaryFrom&&d<secretaryFrom)||(secretaryTo&&d>secretaryTo)))return false;
      if(secretaryCallbacks&&!r.types.includes("callback"))return false;
      return !secretaryQuery||norm([r.name,r.phone,r.summary,r.narrative].filter(Boolean).join(" ")).includes(norm(secretaryQuery));
    };
    const filteredRows=rows.filter(matchesOtherFilters);
    const baseRows=filteredRows.filter(r=>section==="all"||(section==="done"?r.handled===true:r.handled!==true));
    const visible=baseRows.filter(r=>inCategory(r,secretaryCategory));
    const priority=r=>({red:3,amber:2,blue:0}[cardColor(r)]??(r.urgent?3:1));
    visible.sort((a,b)=>secretarySort==="oldest"?Date.parse(a.logged_at)-Date.parse(b.logged_at):
      secretarySort==="newest"?Date.parse(b.logged_at)-Date.parse(a.logged_at):
      priority(b)-priority(a)||Date.parse(b.logged_at)-Date.parse(a.logged_at));
    let {flags}=work();
    if(!available)flags=flags.filter(f=>!f.caller);
    for(const row of rows.filter(r=>r.repeat>1&&r.handled!==true)){
      if(!flags.some(f=>f.caller===row))flags.push({name:row.name,text:lead(row),caller:row,
        hint:"Επαναλαμβανόμενο αίτημα · έλεγξε τις προηγούμενες κλήσεις.",category:"Επαναλαμβανόμενη κλήση",
        label:"Έλεγχος κλήσης",action:()=>manage([row])});
    }
    const partial=sourceStatus();updateDock(flags,partial);
    const alerts=el("section","ss-attention",el("div","cd-between",heading("flag","Χρειάζονται προσοχή",pill(flags.length)),link("Όλα τα αιτήματα →",requests)));
    const grid=el("div","ss-alerts");
    const activeFlags=flags.filter(x=>!x.caller?.todo_id || !hiddenAlerts.has(x.caller.todo_id) || hiddenAlerts.get(x.caller.todo_id)<=Date.now());
    for(const f of activeFlags.slice(0,secretaryMore?activeFlags.length:4)){
      const card=el("article","ss-alert"+(f.urgent?" ss-alert-urgent":f.calm?" ss-alert-blue":""),
        el("small","",f.category||"Επισήμανση"),el("strong","",f.name||"Άγνωστος καλών"),el("p","",f.text),el("small","",f.hint||""));
      const actions=el("div","ss-alert-actions",button(f.label||"Άνοιγμα",f.action,"cd-btn"));
      if(f.caller?.todo_id){
        const hide=(duration)=>{hiddenAlerts.set(f.caller.todo_id,Date.now()+duration);draw();};
        actions.append(button("Το είδα",()=>hide(86400000),"cd-link"),button("Αργότερα",()=>hide(30*60000),"cd-link"));
      }
      card.append(actions);grid.append(card);
    }
    if(!activeFlags.length)grid.append(el("p","cd-hint",available?"Δεν υπάρχουν εμφανείς επισημάνσεις.":"Οι επισημάνσεις δεν επιβεβαιώθηκαν."));
    alerts.append(summaryRefreshNotice(),grid,el("small","cd-hint","Οι ενδείξεις βασίζονται σε συγκεκριμένες διατυπώσεις έως 200 διαθέσιμων κλήσεων και χρειάζονται έλεγχο. Οι διεκπεραιωμένες κλήσεις δεν εμφανίζονται εδώ. Η απουσία ένδειξης δεν επιβεβαιώνει απουσία εκκρεμότητας."),
      el("small","cd-hint","Η απόκρυψη αφορά μόνο αυτή τη συνεδρία και δεν ολοκληρώνει το αίτημα. Διατίθεται για ταυτοποιημένα αιτήματα κλήσεων."));
    if(activeFlags.length>4)alerts.append(button(secretaryMore?"Λιγότερα":"Περισσότερα",()=>{secretaryMore=!secretaryMore;draw();},"cd-link"));
    const queue=el("section","cd-panel desk-queue ss-queue");
    const openAssignments=Array.isArray(assignments)?assignments.filter(x=>x.status==="open"):[];
    const sideCount=Array.isArray(handoffs)&&Array.isArray(assignments)?handoffs.length+openAssignments.length:"—";
    const side=button((secretarySide?"Απόκρυψη αναθέσεων":"Προς γραμματεία")+" · "+sideCount,()=>{
      secretarySide=!secretarySide;try{localStorage.setItem("ce.secretary.side.v1",secretarySide?"open":"closed");}catch{}draw();
    },"cd-btn");side.setAttribute("aria-expanded",String(secretarySide));
    queue.append(el("div","cd-head cd-between",heading("phone","Προς εμένα",pill(available&&!uncertain?rows.filter(r=>r.handled===false).length:"—")),side));
    const tools=el("div","ss-tools"),statuses=el("div","cd-filters");
    for(const [key,label] of [["open","Ανοιχτά"],["done","Ολοκληρωμένα"],["all","Όλα"]]){
      const n=key==="open"?rows.filter(r=>r.handled!==true).length:key==="done"?rows.filter(r=>r.handled===true).length:rows.length;
      const b=button(label+" · "+(available&&(!uncertain||key==="all")?n:"—"),()=>{section=key;draw();},"cd-tab");b.setAttribute("aria-pressed",String(section===key));statuses.append(b);
    }
    const input=el("input","ss-search");input.type="search";input.placeholder="Ασθενής, τηλέφωνο ή θέμα…";input.value=secretaryQuery;input.setAttribute("aria-label","Αναζήτηση αιτήματος");
    input.oninput=()=>{const pos=input.selectionStart;secretaryQuery=input.value;draw();const next=root.querySelector(".ss-search");next?.focus();next?.setSelectionRange(pos,pos);};
    tools.append(el("div","ss-filterline",statuses,input));
    const chips=el("div","ss-chips");
    for(const [key,[label]] of Object.entries(categories)){
      const categoryUncertain=section!=="all"&&filteredRows.some(r=>r.handled===null&&inCategory(r,key));
      const b=button(label+" "+(available&&!categoryUncertain?baseRows.filter(r=>inCategory(r,key)).length:"—"),()=>{secretaryCategory=key;draw();},"desk-pill");b.setAttribute("aria-pressed",String(secretaryCategory===key));chips.append(b);
    }
    const period=el("select");period.setAttribute("aria-label","Περίοδος");
    for(const [v,label] of [["all","Όλες οι ημερομηνίες"],["today","Σήμερα"],["earlier","Παλαιότερα"],["custom","Επιλεγμένο διάστημα"]])period.append(new Option(label,v));
    period.value=secretaryPeriod;period.onchange=()=>{secretaryPeriod=period.value;draw();};
    const controls=el("div","ss-filterline",period);
    if(secretaryPeriod==="custom")for(const [label,value,update] of [["Από",secretaryFrom,v=>secretaryFrom=v],["Έως",secretaryTo,v=>secretaryTo=v]]){
      const date=el("input");date.type="date";date.value=value;date.setAttribute("aria-label",label);date.onchange=()=>{update(date.value);draw();};controls.append(date);
    }
    const only=button("Μόνο επανακλήσεις",()=>{secretaryCallbacks=!secretaryCallbacks;draw();},"cd-tab");only.setAttribute("aria-pressed",String(secretaryCallbacks));
    const sort=el("select");sort.setAttribute("aria-label","Ταξινόμηση");for(const [v,l] of [["priority","Προτεραιότητα"],["newest","Νεότερα"],["oldest","Παλαιότερα"]])sort.append(new Option(l,v));sort.value=secretarySort;sort.onchange=()=>{secretarySort=sort.value;draw();};
    controls.append(only,sort);tools.append(chips,controls);queue.append(tools);
    if(!available)queue.append(el("p","cd-warning",loading?"Ανανέωση αιτημάτων…":"Τα αιτήματα δεν επιβεβαιώθηκαν. Κάνε επανέλεγχο."));
    else if(!visible.length)queue.append(el("p","cd-hint","Δεν βρέθηκαν αιτήματα με αυτά τα φίλτρα."));
    for(const row of visible){
      const check=el("input");check.type="checkbox";check.checked=row.handled===true;check.disabled=typeof row.handled!=="boolean"||!row.todo_id||busy||!valid(row,false);
      check.setAttribute("aria-label",(check.checked?"Επαναφορά":"Διεκπεραίωση")+" · "+(row.name||"Άγνωστος καλών"));check.onchange=()=>save([row]);
      const info=el("div","ss-request-copy",el("strong","",row.name||"Άγνωστος καλών"),el("p","",lead(row)),
        el("small","desk-tag",(dateOf(row)?stamp(row.logged_at):"Χωρίς ημερομηνία")+" · "+(row.types.map(t=>title[t]||t).join(" · ")||"Χωρίς κατηγορία")));
      if(row.handled===null)info.append(el("small","cd-warning","Η κατάσταση χρειάζεται ταυτοποίηση στη Γραμματεία."));
      if(row.urgent)info.append(el("small","cd-warning","Ένδειξη προτεραιότητας από τη γραμματεία"));
      if(cardColor(row))info.append(el("small","desk-tag","Δική σου επιλογή · "+colorLabels[cardColor(row)]));
      if(row.repeat>1)info.append(el("small","cd-hint","Επαναλαμβανόμενο αίτημα · έλεγξε τις προηγούμενες κλήσεις."));
      const remind=retries.get(row.todo_id)?.date;
      if(remind)info.append(el("small","desk-next","Νέα προσπάθεια · "+stamp(remind)));
      const match=fresh(calendar)&&!failed.includes("Κρατήσεις")&&calendar.matches?.[row.todo_id];
      if(match?.possible)info.append(el("small","cd-warning","Πιθανή αντιστοίχιση · έλεγχος ταυτότητας"));
      else if(match?.bookings?.length)for(const slot of match.bookings)info.append(el("small","desk-next",stamp(slot.start)+" · "+slot.clinic));
      else if(row.types.includes("appointment"))info.append(el("small","cd-hint","Χρειάζεται έλεγχος στο ημερολόγιο."));
      const action=el("div","cd-actions",dial(row),requestTool(row),
        row.types.includes("appointment")?link("Πρόγραμμα ↗",week,"cd-link",true):null,
        button("Διαχείριση",()=>manage([row]),"cd-link"));
      const color=cardColor(row);
      const tone=color==="red"||(!color&&row.urgent)?" desk-hot":color==="amber"?" ss-amber":color==="blue"?" ss-blue":"";
      queue.append(el("article","desk-request ss-request"+tone,check,info,action));
    }
    queue.append(el("p","ss-foot","Η κλήση από μόνη της δεν ολοκληρώνει το αίτημα. ",link("Ιστορικό όλων των κλήσεων →","?view=calls")));
    const aside=el("section","cd-panel ss-side",el("div","cd-head cd-between",heading("tasks","Προς γραμματεία"),link("Νέα εργασία στον φάκελο →","?view=patients")),
      el("p","ss-service","Οι εργασίες είναι καταχωρισμένες στο Cockpit. Δεν τεκμηριώνεται αποστολή ή εκτέλεση από την τηλεφωνική υπηρεσία."));
    const taskFilters=el("div","cd-filters");
    for(const [key,label] of [["open","Ανοιχτές"],["done","Ολοκληρωμένες φακέλου"],["all","Όλες"]]){
      const b=button(label,()=>{assignmentFilter=key;draw();},"cd-tab");b.setAttribute("aria-pressed",String(assignmentFilter===key));taskFilters.append(b);
    }
    aside.append(taskFilters);
    if(handoffs===false||assignments===false)aside.append(el("p","cd-warning","Δεν επιβεβαιώθηκαν όλες οι πηγές αναθέσεων."));
    else if(handoffs===null||assignments===null)aside.append(el("p","cd-hint","Ανάκτηση εργασιών…"));
    const chartItems=Array.isArray(assignments)?assignments.filter(t=>assignmentFilter==="all"||t.status===assignmentFilter):[];
    const pendingItems=Array.isArray(handoffs)&&assignmentFilter!=="done"?handoffs:[];
    if(!chartItems.length&&!pendingItems.length&&Array.isArray(assignments)&&Array.isArray(handoffs))
      aside.append(el("p","cd-hint","Καμία εργασία σε αυτή την επιλογή."));
    for(const t of chartItems)aside.append(el("article","desk-handoff",el("strong","",t.patient_name),el("p","",t.text),
      el("small","",(t.day?dayLabel(t.day):"Χωρίς ημερομηνία")+" · "+(t.status==="done"?"Ολοκληρωμένη":"Τοπική · μη αποσταλείσα")),
      el("small","",window.CockpitAssignments.metadata(t)),t.instructions?el("small","","Οδηγίες · "+t.instructions):null,
      button("Φάκελος και ενέργειες",()=>{if(session&&assignments?.includes(t))window.CockpitAssignments.open(t);},"cd-link")));
    if(pendingItems.some(t=>t.assignment_storage_ready===false))aside.append(el("p","cd-warning","Δεν είναι διαθέσιμα τα στοιχεία ορισμένων αναθέσεων."));
    for(const t of pendingItems)aside.append(el("article","desk-handoff",el("strong","",t.name),el("p","",t.text),
      el("small","",(t.due?dayLabel(t.due):"Χωρίς ημερομηνία")+(t.personal?" · Εργασία φακέλου":" · Υποχρέωση γραμματείας")),
      el("small","",t.assignment_storage_ready===false?"Στοιχεία ανάθεσης μη διαθέσιμα":window.CockpitAssignments.metadata(t.assignment||{})),t.assignment?.instructions?el("small","","Οδηγίες · "+t.assignment.instructions):null,
      button("Φάκελος και ενέργειες",()=>{if(session&&handoffs?.includes(t))nav.obligations(t.pending);},"cd-link")));
    aside.append(el("p","ss-foot",[handoffsAt?"Μητρώο · "+stamp(handoffsAt):"Μητρώο · χωρίς επιβεβαίωση",
      assignmentsAt?"Αναθέσεις φακέλου · "+stamp(assignmentsAt):"Αναθέσεις φακέλου · χωρίς επιβεβαίωση"].join(" · ")));
    const workspace=el("div","ss-workspace"+(secretarySide?" ss-expanded":""),queue,secretarySide?aside:null);
    root.replaceChildren(alerts,workspace);
    if(focusLabel && focused && !focused.isConnected){
      const matches=[...root.querySelectorAll("input,select,button")].filter(n=>n.tagName===focusTag && n.getAttribute("aria-label")===focusLabel && !n.disabled && n.getClientRects().length);
      if(matches.length===1){matches[0].focus({preventScroll:true});if(selection)matches[0].setSelectionRange(...selection);}
    }
    last.replaceChildren(loading?"Ανανέωση…":loaded?"Έλεγχος · "+time.format(loaded):"",button("Επανέλεγχος",refresh,"cd-link"));
  }

  let statusSchedule=null,statuses=null,statusVersion=0,agendaError=false,displayedBooking=null;
  const refreshStatus=()=>{clearStatus();window.CockpitHomeAgenda?.syncStatus?.();};
  new MutationObserver(()=>{
    if(!home.hidden&&session&&!secretary)window.CockpitHomeAgenda?.syncStatus?.();
  }).observe(home,{attributes:true,attributeFilter:["hidden"]});
  const badges=new WeakMap();
  const badgeLabels={changed:"Νέα στοιχεία",ready:"Έτοιμη",todo:"Προετοιμασία",partial:"Μερική εικόνα",unlinked:"Σύνδεση"};
  const canonical=uid=>String(uid||"").replace(/^cal\.com:/,"");
  function match(id,start){
    if(!statuses||statuses.day!==today()||!canonical(id)||!Number.isFinite(start))return;
    return statuses.rows.find(r=>canonical(r.booking.booking_uid)===canonical(id)&&
      Date.parse(r.booking.start_at)===start&&iso.format(start)===statuses.day);
  }
  function badge(b,id,start){
    badges.set(b,[id,start]);
    const state=match(id,start)?.state;
    if(badgeLabels[state]&&!b.querySelector(".cx-state"))
      b.append(el("span","cx-state cx-"+state,badgeLabels[state]));
  }
  function clearStatus(){
    statusVersion++;
    displayedBooking=statuses=statusSchedule=null;
    agendaPanel.querySelectorAll(".cx-state").forEach(b=>b.remove());

  }
  async function prepare(list,date){
    if(statusSchedule===list&&list)return;
    clearStatus();
    if(!list?.length||date!==today()||!session||secretary||home.hidden)return;
    statusSchedule=list;
    const version=statusVersion;
    try{
      const data=await read(base+"/calendar/visit-brief/daily",session,{target_date:date});
      if(version!==statusVersion||statusSchedule!==list||date!==today()||date!==data.day||!Array.isArray(data.rows))return;
      statuses=data;
      const matched=list.map(x=>match(x.appointment_id,Date.parse(x.start_at))?.state);
      const n=k=>matched.filter(s=>s===k).length;
      const unknown=matched.filter(s=>!badgeLabels[s]).length;
      window.CockpitDailyBrief.status([n("ready")+" από "+list.length+" έτοιμα",
        n("changed")&&n("changed")+" με νεότερα",n("todo")&&n("todo")+" για προετοιμασία",
        n("unlinked")&&n("unlinked")+" για σύνδεση",n("partial")&&n("partial")+" με μερική εικόνα",
        unknown&&unknown+" χωρίς επιβεβαίωση"].filter(Boolean).join(" · "));
      agendaPanel.querySelectorAll(".hg-row").forEach(b=>{if(badges.has(b))badge(b,...badges.get(b));});
    }catch{if(version===statusVersion&&statusSchedule===list)window.CockpitDailyBrief.status("Δεν επιβεβαιώθηκε η κατάσταση προετοιμασίας");}
  }
  function reset(){
    hours?.reset();
    dock.replaceChildren();
    dock.open=false;
    const next=home.querySelector(".day-next");
    if(next){next.hidden=true;next.textContent="";}
    observed.clear();
    agendaError=false;
    sources.textContent="Πηγές";
    sourceNotice.hidden=true;sourceNotice.replaceChildren();
    footer.parentElement.querySelector(".day-bottom")?.remove();
    more.querySelector(".cd-follow")?.remove();
    more.open=false;
    clearStatus();
    window.CockpitDailyBrief?.reset?.();
    handoffs=null;handoffsAt=0;directoryTicket++;assignments=null;assignmentsAt=0;assignmentTicket++;assignmentFilter="open";
    section="open";secretaryCategory="all";secretaryQuery="";hiddenAlerts.clear();
    session?.abort();session=null;clearTimeout(timer);clearTimeout(dueTimer);
    calls=calendar=missingSummary=null;summaryReview=null;summaryReviewPartial=false;summaryReviewPending=false;summaryReviewTicket++;loaded=0;failed=[];changed=[];retries.clear();confirmed.clear();pendingReplies.clear();expanded=false;
    tab="today";topic="";all=busy=loading=queued=false;
    viewingCheck=null;dialog.close();dialog.replaceChildren();feedback.replaceChildren();last.replaceChildren();
    calendarNotice.replaceChildren();searchMenu.replaceChildren();root.replaceChildren();
  }
  function update(state){
    const previous=clinical;
    clinical=state;
    if(!session || !state.authorized || state.epoch!==userEpoch){
      reset();userEpoch=state.epoch;
      if(state.authorized){
        session=new AbortController();refresh();window.CockpitHomeAgenda?.syncStatus?.();
        if(!secretary&&["#brief","#tomorrow","#closing"].includes(location.hash)){
          const key=location.hash;
          history.replaceState(history.state,"",location.pathname+location.search);
          if(key==="#closing")window.CockpitDailyBrief.closeDay();
          else window.CockpitDailyBrief.open(Number(key==="#tomorrow"));
        }
      }
    }
    if(session){
      for(const key of ["surgeries","tasks","rf","reports"]){
        if(state[key] && state[key]!==previous?.[key] && !state[key].partial)observed.set(key,Date.now());
      }
    }
    draw();
  }
  async function read(url,active,body){
    const res=await fetch(url,{credentials:"same-origin",cache:"no-store",
      signal:AbortSignal.any([active.signal,AbortSignal.timeout(20000)]),
      ...(body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{})});
    if(active===session && [401,403].includes(res.status))window.dispatchEvent(new Event("clinical:unauthenticated"));
    if(!res.ok || active!==session)throw Error();
    const data=await res.json();
    if(active!==session)throw Error();
    return data;
  }
  function fresh(c){
    const age=Date.now()-Date.parse(c?.fetched_at);
    return age>=-60000 && age<300000 && Array.isArray(c.checks) && Array.isArray(c.possible_groups) &&
      c.matches && c.coverage_start<=today() && today()<c.coverage_end &&
      c.checks.every(r=>r.day>=c.coverage_start && r.day<c.coverage_end && r.bookings.length>=2 &&
        r.bookings.every(b=>b.day===r.day && Date.parse(b.end)>Date.parse(b.start)));
  }
  const uid=s=>s.replace(/^cal\.com:/,"");
  // A missing check alone has no resolution semantics. Compare original IDs
  // with an independent, complete Cyprus-day agenda, including DST changes.
  async function reconcile(next,active){
    const prior=[...(calendar?.checks||[]).filter(r=>!r.handled),...changed.map(x=>x.row)];
    const byDay=new Map(), result=[];
    for(const row of prior){
      if(row.day<today() || next.checks.some(c=>c.todo_id===row.todo_id))continue;
      const item={row,text:"Αλλαγή κρατήσεων · Χρειάζεται επιβεβαίωση"};
      result.push(item);
      if(row.day<next.coverage_start||row.day>=next.coverage_end)continue;
      if(next.checks.some(c=>c.bookings.some(b=>row.bookings.some(old=>uid(old.uid)===uid(b.uid))))){
        result.pop();continue;
      }
      const [y,m,d]=row.day.split("-").map(Number);
      const midnight=window.CockpitHomeAgenda.midnight;
      const q=new URLSearchParams({start:midnight(y,m,d).toISOString(),end:midnight(y,m,d+1).toISOString()});
      if(!byDay.has(row.day))byDay.set(row.day,read(base+"/calendar/agenda?"+q,active).catch(()=>null));
      const list=await byDay.get(row.day);
      if(active!==session)throw Error();
      if(!Array.isArray(list)||list.some(x=>!x.appointment_id || !Number.isFinite(Date.parse(x.start_at))))continue;
      const kept=list.filter(x=>row.bookings.some(b=>uid(b.uid)===uid(x.appointment_id)));
      if(!kept.length)item.text="Δεν βρέθηκε καμία από τις αρχικές κρατήσεις";
      if(kept.length===1 && row.bookings.some(b=>uid(b.uid)===uid(kept[0].appointment_id) &&
        Date.parse(b.start)===Date.parse(kept[0].start_at) && Date.parse(b.end)===Date.parse(kept[0].end_at))){
        item.done=true;item.text="Απομένει μία από τις αρχικές κρατήσεις · "+time.format(new Date(kept[0].start_at));
      }
    }
    return result;
  }
  async function refresh(){
    if(!session||document.hidden)return;
    if(loading||busy){queued=true;return;}
    loading=true;
    if(secretary)void loadHandoffs();
    void loadAssignments();
    void loadSummaryReview();
    const active=session;
    last.textContent="Επανέλεγχος…";
    const [queue,context,peek]=await Promise.allSettled([read(api,active),read(api+"/context",active),
      secretary?Promise.resolve(null):read(base+"/reception-calls/peek",active)]);
    if(active!==session)return;
    failed=[];
    missingSummary=Number.isInteger(peek.value?.missing_summary_count)&&peek.value.missing_summary_count>=0&&peek.value.missing_summary_count<=200
      ?peek.value.missing_summary_count:null;
    if(queue.value?.source==="reception_requests" && Array.isArray(queue.value.requests)){
      observed.set("calls",Date.now());
      calls=queue.value.requests;
      await readRetries(calls,active);
      await window.CockpitCallColour?.hydrate(calls);
    }else failed.push("Αιτήματα");
    if(active!==session)return;
    if(fresh(context.value) && (!calendar || Date.parse(context.value.fetched_at)>=Date.parse(calendar.fetched_at))){
      try{
        const updates=await reconcile(context.value,active);
        if(session!==active)return;
        changed=updates;calendar=context.value;
      }catch{if(active!==session)return;failed.push("Κρατήσεις");}
    }else failed.push("Κρατήσεις");
    // Expire only derived conclusions. Explicit decisions remain source-owned.
    if(failed.includes("Κρατήσεις")){
      changed=changed.map(({row})=>({row,text:"Αλλαγή κρατήσεων · Χρειάζεται επανέλεγχος"}));
    }
    calendarNotice.replaceChildren();
    for(const item of changed.filter(x=>x.done)){
      calendarNotice.append(el("div","",item.row.name+" · "+dayLabel(item.row.day)+" · "+item.text+
        ". Η επικοινωνία ελέγχεται χωριστά."));
    }
    loading=false;loaded=Date.now();
    if(dialog.open && viewingCheck){
      const current=calendar?.checks.find(x=>x.todo_id===viewingCheck);
      if(!current||failed.includes("Κρατήσεις")){
        dialog.close();
        if(!current && !changed.some(x=>x.done && x.row.todo_id===viewingCheck))
          calendarNotice.append("Οι κρατήσεις άλλαξαν. Έλεγξε τη νέα κατάσταση.");
      }else review(current);
    }
    draw();
    if(queued){queued=false;schedule();}
  }
  function schedule(){
    clearTimeout(timer);
    timer=setTimeout(()=>{
      if(!session||document.hidden||$("doctorMainView").hidden)return;
      refresh();
    },200);
  }
  if(secretary)new MutationObserver(()=>{
    if(!home.hidden && !$("doctorMainView").hidden && session) schedule();
  }).observe(home,{attributes:true,attributeFilter:["hidden"]});
  window.addEventListener("focus",schedule);
  document.addEventListener("visibilitychange",()=>{if(!document.hidden)schedule();});
  window.addEventListener("pageshow",e=>{if(e.persisted)location.reload();});
  window.addEventListener("pagehide",reset);
  window.addEventListener("storage",e=>{if(e.key?.startsWith(retryPrefix)||e.key?.startsWith(window.CockpitCallColour?.prefix))schedule();});
  window.addEventListener("cockpit:call-colour",()=>{if(session)draw();});
  window.addEventListener("cockpit:chart-assignments-changed",()=>{if(session)void loadAssignments();});
  window.addEventListener("cockpit:clinical-updates-changed",()=>{if(session&&secretary)void loadHandoffs();});
  window.addEventListener("cockpit:view-changed",schedule);
  window.setInterval(()=>{if(!document.hidden && Date.now()-loaded>=115000)schedule();},30000);
  new MutationObserver(()=>{
    if(!home.hidden && !$("doctorMainView").hidden && session){
      schedule();
      window.CockpitHomeAttention.refresh();
    }
  }).observe($("doctorMainView"),{attributes:true,attributeFilter:["hidden"]});
  function elapsedTimes(){
    for(const node of root.querySelectorAll("[data-retry-time]")){
      const delta=Number(node.dataset.retryTime)-Date.now();
      const minutes=Math.ceil(Math.abs(delta)/60000);
      node.textContent=delta>0?"σε "+minutes+"′":delta===0?"Τώρα":"Καθυστέρηση "+minutes+"′";
    }
    for(const node of root.querySelectorAll("[data-logged]")){
      const minutes=Math.floor((Date.now()-Date.parse(node.dataset.logged))/60000);
      const hours=Math.floor(minutes/60),days=Math.floor(hours/24);
      node.textContent=minutes>=0?"πριν "+(minutes<60?minutes+"′":hours<24?hours+(hours===1?" ώρα":" ώρες"):days+(days===1?" ημέρα":" ημέρες")):"";
    }
  }
  function tick(){elapsedTimes();if(session)updateNext();const d=new Date();clock.textContent=full.format(d)+" · "+time.format(d)+" Κύπρου";}
  tick();window.setInterval(tick,15000);
  function nextBooking(){
    return statusSchedule?.filter(row=>Date.parse(row.start_at)>Date.now()&&
      iso.format(new Date(row.start_at))===today()).sort((a,b)=>Date.parse(a.start_at)-Date.parse(b.start_at))[0];
  }
  async function openNext(){
    const active=session, booking=displayedBooking;
    if(!active||home.hidden||$("doctorMainView").hidden||home.classList.contains("db-open"))return;
    if(!booking||booking!==nextBooking()){
      updateNext();
      return;
    }
    const row=match(booking.appointment_id,Date.parse(booking.start_at));
    if(!row?.context){
      const target=agendaPanel.querySelector(".hg-row.next");
      if(target&&badges.get(target)?.[1]===Date.parse(booking.start_at)&&badges.get(target)?.[0]===("cal.com:"+canonical(booking.appointment_id)))target.click();
      return;
    }
    const current=()=>session===active&&!home.hidden&&!$("doctorMainView").hidden&&
      !home.classList.contains("db-open")&&booking===displayedBooking&&booking===nextBooking()&&statuses?.rows.includes(row);
    try{
      const data=await read(base+"/calendar/visit-brief/daily-read",active,
        {target_date:statuses.day,booking_uid:row.booking.booking_uid,context:row.context});
      if(!current())return;
      if(typeof data.patient_id!=="string"||!data.patient_id.trim()||data.context!==row.context||data.booking?.booking_uid!==row.booking.booking_uid)throw Error();
      const chart=window.CockpitStoredChart;
      if(chart.canLeave())chart.open(data.patient_id);
    }catch{
      if(current())feedback.textContent="Δεν επιβεβαιώθηκε ο φάκελος. Έλεγξε τη σύνδεση στο Πρόγραμμα.";
    }
  }
  function updateNext(){
    const next=home.querySelector(".day-next");
    if(!next)return;
    const booking=nextBooking();
    displayedBooking=booking;
    next.hidden=!booking;
    next.replaceChildren();
    if(booking){
      const name=booking.patient_display_name||"Χωρίς όνομα";
      next.append("Επόμενο ραντεβού στις "+time.format(new Date(booking.start_at))+" · ",
        el("strong","",icon("note"),name));
      next.disabled=!booking.appointment_id;
    }
  }
  window.CockpitDay={openNext,update,badge,prepare,refreshStatus,mailChanged(){if(session&&!secretary)draw();},
    agendaFailed(){
      if(!session||secretary)return;
      agendaError=true;
      window.CockpitDailyBrief?.status("Άνοιγμα ενημέρωσης ημέρας");
      draw();
    },
    agenda(n,summary="",empty=false,list,date,checked){
      agendaError=false;
      if(n!=null&&date===today()&&checked)observed.set("agenda",{at:checked,total:n});
      if(statusSchedule!==list||!list)window.CockpitDailyBrief?.agenda?.(date,n);
      prepare(list,date);
      updateNext();
      count.hidden=n==null;count.textContent=n==null?"":String(n);
      if(session&&!secretary)sourceStatus();

      agendaPanel.classList.toggle("cd-compact",!!summary);
      agendaPanel.classList.toggle("cd-empty-agenda",empty);
      agendaLabel=summary;syncAgenda();
  }};
  if(!secretary)window.CockpitDailyBrief?.mount({home,hero,el,button,link,today,time,full,stamp,week,base,
    authorized:()=>!!session, work, coverage, showJobs, unscheduled,
    showFlags:()=>{window.CockpitLayout?.set("dayDecisions",false);expanded=true;draw();root.querySelector(".cd-attention").scrollIntoView();},
    obligations:()=>nav.obligations(), cases:()=>nav.cases("surgery"),
    ready:()=>loaded&&!failed.length&&Array.isArray(assignments)&&window.CockpitDayMail?.()&&clinical.tasks?.actionsAvailable&&
      ["surgeries","tasks","rf","reports"].every(k=>clinical[k]&&!clinical[k].partial)});
  window.CockpitDay.agenda(null);

  const pendingReplies=new Set();
  function valid(row,check){
    const source=check?calendar?.checks:calls;
    return session && !loading && source?.some(x=>x.todo_id===row.todo_id && x.handled===row.handled && x.name===row.name && (check || (x.summary===row.summary && x.phone===row.phone && x.logged_at===row.logged_at))) &&
      !failed.includes(check?"Κρατήσεις":"Αιτήματα") && (check?fresh(calendar):Date.now()-loaded<300000);
  }
  async function save(rows,check=false,remaining=[]){
    if(busy||!rows.length)return;
    const active=session;
    if(!rows.every(row=>row.todo_id && valid(row,check))){
      dialog.close();feedback.textContent="Γίνεται επανέλεγχος. Επίλεξε ξανά με τα ενημερωμένα στοιχεία.";refresh();return;
    }
    busy=true;dialog.close();draw();
    const target=!rows[0].handled;
    let ok=0;
    try{
      for(const row of rows){
        if(active!==session)return;
        const body={todo_id:row.todo_id,handled:!row.handled};
        const receipt=await read(api+(check?"/context":"")+"/handled",active,body);
        if(session!==active)return;
        if(receipt.todo_id!==body.todo_id||receipt.handled!==body.handled)throw Error();
        const current=(check?calendar.checks:calls).find(x=>x.todo_id===body.todo_id);
        current.handled=body.handled;
        if(!check && body.handled)await window.CockpitCallColour?.clear(row);
        if(!secretary){
          const key=receiptKey(check,body.todo_id);
          if(body.handled)confirmed.set(key,Date.now());
          else confirmed.delete(key);
        }
        if(!check){clearRetry(row);pendingReplies.delete(row.todo_id);}
        ok++;
      }
      feedback.textContent=target ? (check?"Ο έλεγχος έκλεισε. Οι κρατήσεις δεν άλλαξαν.":"Καταχωρίστηκε η διεκπεραίωση.") :
        "Η εκκρεμότητα επανήλθε.";
      if(target&&!check&&rows.length===1&&ok===1){
        const id=rows[0].todo_id;
        feedback.append(button("Αναίρεση",()=>{
          const saved=calls?.find(r=>r.todo_id===id&&r.handled===true);
          if(active===session&&saved&&!busy&&!loading)save([saved]);
          else feedback.textContent="Έλεγξε την κατάσταση στις ολοκληρωμένες.";
        },"cd-link"));
      }
    }catch{
      if(active!==session)return;
      feedback.textContent="Επιβεβαιώθηκαν "+ok+" από "+rows.length+" ενέργειες. Έλεγξε τη νέα κατάσταση πριν επαναλάβεις.";
    }finally{
      if(active===session){
        if(ok && remaining.length){
          const rest=remaining.filter(r=>!calls.find(x=>x.todo_id===r.todo_id)?.handled);
          rest.forEach(r=>pendingReplies.add(r.todo_id));
          if(rest.length)feedback.append(" Παραμένει ανοιχτή επικοινωνία.");
        }
        busy=false;queued=false;draw();refresh();
      }
    }
  }
  function retry(row){
    const input=el("input");input.type="time";input.required=true;
    input.value=time.format(new Date(Date.now()+30*60000));
    const note=el("p","cd-hint","Ώρα Κύπρου · Η υπενθύμιση ισχύει μόνο σε αυτό το πρόγραμμα περιήγησης. Το αίτημα παραμένει ανοιχτό.");
    const active=session;
    const submit=button("Ορισμός επανάκλησης",async()=>{
      if(!input.reportValidity()||session!==active)return;
      const [hour,minute]=input.value.split(":").map(Number);
      const now=new Date(),date=new Date(now);
      date.setUTCMinutes(now.getUTCMinutes()+hour*60+minute-time.format(now).split(":").reduce((h,m)=>Number(h)*60+Number(m)),0,0);
      if(date<=now||time.format(date)!==input.value||iso.format(date)!==today()){
        note.textContent="Επίλεξε μεταγενέστερη ώρα σήμερα στην Κύπρο.";return;
      }
      try{
        const key=await retryKey(row.todo_id);
        if(active!==session)return;
        if(!valid(row,false)||busy){note.textContent="Έλεγξε ξανά το ανοιχτό αίτημα.";return;}
        localStorage.setItem(key,String(+date));
        retries.set(row.todo_id,{key,date:+date});
        tab="today";topic="";all=false;dialog.close();draw();
        feedback.textContent="Επανάκληση σήμερα στις "+input.value+" · Μόνο σε αυτό το πρόγραμμα περιήγησης.";
      }catch{note.textContent="Δεν αποθηκεύτηκε υπενθύμιση σε αυτό το πρόγραμμα περιήγησης.";}
    },"cd-btn cd-main");
    show("Δεν απάντησε · Νέα προσπάθεια",el("strong","",row.name),el("label","","Σήμερα στις ",input),note,submit);
  }
  const slots=items=>el("div","cd-slots",...items.map(b=>el("span","",time.format(new Date(b.start))+" – "+time.format(new Date(b.end)))));
  const reception="https://ortho-reception-backend-v2.onrender.com/dashboard";
  function review(row){
    const children=row.bookings.map(b=>el("div","cd-box",slots([b]),
      el("p","",({limassol:"Λεμεσός",evrychou:"Ευρύχου"}[b.clinic]||b.clinic)+" · "+(b.reason||"Χωρίς αναφορά λόγου")),
      link("Προετοιμασία και έλεγχος φακέλου","/static/cockpit/?"+new URLSearchParams({
        booking:"cal.com:"+uid(b.uid),booking_date:b.day}),"cd-link",true)));
    const decision=button(row.handled?"Επαναφορά ελέγχου":"Ισχύουν όλες οι κρατήσεις",()=>save([row],true),"cd-btn cd-main");
    decision.disabled=!valid(row,true)||busy;
    show("Έλεγχος ωρών",el("strong","",row.name+" · "+dayLabel(row.day)),...children,
      link("Άνοιγμα Γραμματείας ↗",reception,"cd-link",true),
      el("p","cd-hint","Η απόφαση αφορά μόνο αυτές τις ώρες. Δεν αλλάζει κράτηση ή εκκρεμή κλήση."),
      el("div","cd-between",decision,button("Επανέλεγχος",()=>{dialog.close();refresh();})));
    viewingCheck=row.todo_id;
  }
  const lead=r=>/^(Αίτημα (τηλεφωνικής )?επικοινωνίας|Εκκρεμές αίτημα ραντεβού)[. ]*$/i.test(r.summary)?
    (r.narrative||r.original||r.summary):r.summary||r.narrative||r.original||"Δεν αναφέρθηκε λόγος";
  function manage(group,explanation){
    const selected=new Set();
    const done=group[0].handled;
    const submit=button(done?"Επαναφορά αιτήματος":"Καταχώριση απάντησης",()=>{
      save([...selected],false,group);
    },"cd-btn cd-main");
    submit.disabled=true;
    const parts=group.map(r=>{
      const check=el("input");check.type="checkbox";
      check.disabled=!r.todo_id||!valid(r,false)||busy;
      check.onchange=()=>{if(check.checked)selected.add(r);else selected.delete(r);submit.disabled=!selected.size;};
      const box=el("div","cd-box",el("label","",check, (done?" Επαναφορά · ":" Απάντησα · ")+stamp(r.logged_at)));
      const phone=dial(r);
      if(phone)box.append(phone);
      else if(r.phone)box.append(el("small","",r.phone));
      for(const value of new Set([lead(r),r.narrative,r.original].filter(Boolean)))box.append(el("p","",value));
      if(r.urgent)box.append(el("p","cd-hint","Η γραμματεία διαβίβασε ένδειξη προτεραιότητας. Η αιτία της σήμανσης δεν διατίθεται χωριστά."));
      const tool=requestTool(r);
      if(tool)box.append(tool);
      const match=calendar?.matches?.[r.todo_id];
      if(!fresh(calendar)||failed.includes("Κρατήσεις"))box.append(el("p","","Δεν επιβεβαιώθηκε το πρόγραμμα."));
      else if(match?.possible)box.append(el("p","","Πιθανή αντιστοίχιση · επιβεβαίωσε την ταυτότητα."));
      else for(const b of match?.bookings||[])box.append(el("p","",stamp(b.start)+" · "+b.clinic+" · "+b.reason));
      if(!done && r.todo_id){
        const colors=el("select","cd-card-color",new Option("Αρχική ένδειξη",""));
        for(const [color,label] of Object.entries(colorLabels))colors.append(new Option(label,color));
        colors.value=cardColor(r)||"";
        colors.disabled=busy||!valid(r,false);
        colors.onchange=async()=>{
          if(busy||!valid(r,false)){
            colors.value=cardColor(r)||"";
            return;
          }
          try { await window.CockpitCallColour.set(r,colors.value); draw(); }
          catch { colors.value=cardColor(r)||""; feedback.textContent="Η επιλογή δεν αποθηκεύτηκε σε αυτόν τον φυλλομετρητή."; }
        };
        box.append(el("label","cd-card-choice","Χρώμα καρτέλας",colors),
          el("small","cd-hint","Αποθηκεύεται σε αυτόν τον φυλλομετρητή μέχρι τη διεκπεραίωση."));
        const reminder=retries.get(r.todo_id);
        box.append(button("Δεν απάντησε · Νέα προσπάθεια",()=>retry(r)));
        if(reminder)box.append(button("Αφαίρεση υπενθύμισης",()=>{clearRetry(r);dialog.close();draw();},"cd-link"));
      }
      return box;
    });
    const lookup=el("details","desk-lookup",el("summary","","Έλεγχος υποχρεώσεων επίσκεψης"));
    const active=session;
    show(group[0].name||"Κλήση",el("p","cd-hint",group.length>1?"Επίλεξε μόνο τις κλήσεις που κάλυψες. Η ομοιότητα δεν επιβεβαιώνει ταυτότητα.":
      group[0].todo_id?"Η διεκπεραίωση αφορά μόνο το αίτημα επικοινωνίας.":"Η ταυτότητα του αιτήματος χρειάζεται έλεγχο στη Γραμματεία."),
      explanation?el("p","cd-hint",explanation):null,...parts,el("div","cd-between",submit,link("Εισερχόμενα ↗","/static/cockpit/#icloud-mail","cd-link",true)));
    if(active && window.CockpitCallPendingLookup && window.CockpitStaffRole!=="secretary"){
      dialog.append(lookup);
      const current=()=>session===active&&dialog.open&&dialog.contains(lookup)&&!active.signal.aborted;
      window.CockpitCallPendingLookup(lookup,current,active.signal);
    }
  }
  function coverage(){
    const lines=[
      "Πρόγραμμα · "+(agendaError||count.hidden?"Δεν επιβεβαιώθηκε":$("homeAgendaFreshness").textContent||"Διαθέσιμο"),
      "Αιτήματα · "+(observed.has("calls")?stamp(observed.get("calls"))+" · ":"")+(!calls?"Χωρίς στοιχεία":calls.length+" διαθέσιμα"),
      "Κρατήσεις · "+(calendar?stamp(calendar.fetched_at)+" · έως "+dayLabel(calendar.coverage_end)+" (δεν περιλαμβάνεται)":"Χωρίς στοιχεία")
    ];
    for(const [key,label] of [["surgeries","Χειρουργεία"],["tasks","Ενεργές υποχρεώσεις"],["rf","Εγκεκριμένες RF"],["reports","Εκθέσεις"]]){
      const data=clinical?.[key];
      lines.push(label+" · "+(observed.has(key)?stamp(observed.get(key))+" · ":"")+(data==null?"Δεν επιβεβαιώθηκε":data.partial?"Μερική προβολή":"Διαθέσιμη προβολή"));
    }
    lines.push(window.CockpitDayMail?.()?"Email · σύνοψη έως 4 μηνυμάτων, όχι ολόκληρη η θυρίδα":"Email · η σύνοψη δεν επιβεβαιώθηκε");
    if(secretary)lines.push("Μητρώο και αναθέσεις · "+(handoffs===false?"Δεν επιβεβαιώθηκε":handoffs===null?"Ανάκτηση":(handoffsAt?stamp(handoffsAt)+" · ":"")+"Διαθέσιμο"));
    lines.push("Έλεγχος συνοψών · "+(summaryReviewPending?"Γίνεται ενημέρωση":summaryReview===null?"Ανάκτηση":summaryReview===false||summaryReviewPartial?"Μερική ή μη επιβεβαιωμένη εικόνα":"Έλεγχος διαθέσιμων κλήσεων"));
    lines.push("Αναθέσεις φακέλου · "+(assignments===false?"Δεν επιβεβαιώθηκε":assignments===null?"Ανάκτηση":stamp(assignmentsAt)+" · Διαθέσιμες"));
    if(clinical?.tasks&&!clinical.tasks.actionsAvailable)lines.push("Υποχρεώσεις · περιορισμένη ταυτοποίηση");
    if(failed.length)lines.push("Απέτυχε η ανανέωση · "+failed.join(", "));
    return lines;
  }
  function work(){
    const flags=[],jobs=[],deferred=[],buckets={wait:0,visit:0,none:0,later:0};
    const job=(name,text,kind,action,date="",status="today",extra={})=>jobs.push({name,text,kind,action,date,status,...extra});
    const flag=(name,text,hint,action,options={})=>flags.push({name,text,hint,action,...options});
    for(const row of Array.isArray(summaryReview)?summaryReview:[]){
      if(row.call_handled===true)continue;
      flag(row.name,row.excerpt,(row.call_handled?"Η κλήση έχει σημειωθεί ως διεκπεραιωμένη. ":"")+"Αυτόματη σύνοψη · πιθανή εκκρεμότητα χωρίς αντίστοιχο αίτημα στη διαθέσιμη προβολή. Χρειάζεται έλεγχος.",
        ()=>window.open("https://ortho-reception-backend-v2.onrender.com/dashboard","_blank","noopener"),
        {glyph:"phone",category:row.call_handled?"Σημειωμένη κλήση · πιθανή εκκρεμότητα":"Πιθανή εκκρεμότητα · σύνοψη",when:stamp(row.logged_at),label:"Ιστορικό κλήσεων",calm:true});
    }
    for(const row of calendar?.checks||[]){
      const confirmedAt=confirmation(true,row);
      if(row.handled)job(row.name,"Επιβεβαιωμένες κρατήσεις","Ραντεβού",()=>review(row),dayLabel(row.day),"done",{confirmedAt});
      else flag(row.name,row.bookings.length===2?"Δύο κρατήσεις την ίδια ημέρα":"Πολλαπλές κρατήσεις την ίδια ημέρα",
        dayLabel(row.day)+" · Επιβεβαίωσε ποιες ώρες ισχύουν.",()=>review(row),{slots:row.bookings,label:"Έλεγχος ωρών"});
    }
    for(const item of changed){
      if(item.done)job(item.row.name,item.text,"Ραντεβού",()=>window.open(week,"_blank","noopener"),dayLabel(item.row.day),"done");
      else flag(item.row.name,item.text,dayLabel(item.row.day)+" · Έλεγξε το πρόγραμμα στη Γραμματεία.",
        ()=>window.open(reception,"_blank","noopener"),{label:"Γραμματεία ↗"});
    }
    for(const x of calendar?.possible_groups||[])flag(x.name,"Πιθανή σύμπτωση ονόματος",dayLabel(x.day)+" · "+x.count+" κρατήσεις. Χρειάζεται ταυτοποίηση.",
      ()=>location.assign(requests),{label:"Αιτήματα"});
    const groups=new Map();
    for(const r of calls||[]){
      if(!r.handled)confirmed.delete(receiptKey(false,r.todo_id));
      const grouped=r.repeat>1 && r.todo_id && !r.handled && !retries.has(r.todo_id)&&!cardColor(r)&&!r.urgent;
      const key=grouped?JSON.stringify([iso.format(new Date(r.logged_at)),norm(r.name),r.phone,norm(r.summary)]):Symbol();
      if(!groups.has(key))groups.set(key,[]);
      groups.get(key).push(r);
    }
    for(const group of groups.values()){
      const r=group[0], kind=title[r.types[0]],open=()=>manage(group);
      const issues=group.map(x=>calendar?.matches?.[x.todo_id]?.reference_issue).filter(Boolean);
      const retryAt=retries.get(r.todo_id)?.date,waiting=retryAt>Date.now();
      const callDay=iso.format(new Date(retryAt||r.logged_at));
      const callStatus=callDay===today()?"today":callDay<today()?"previous":"wait";
      const reason=issues[0];
      const color=cardColor(r);
      const urgent=color?color==="red":group.some(x=>x.urgent);
      const issue=urgent&&!color?"Κλήση · προτεραιότητα γραμματείας":group.some(x=>x.delivery_issue)?"Έλεγχος παράδοσης μηνύματος":
        reason && group.some(x=>x.types.includes("appointment"))?reason:group.some(x=>x.incomplete_booking)?"Ημιτελής κράτηση":
        waiting?"":retryAt?"Ώρα επανάκλησης":
        pendingReplies.has(r.todo_id)?"Αναμένεται ακόμη απάντηση":"";
      if(!r.handled&&(color||issue)){
        const explanation=color?"Δική σου επιλογή · "+colorLabels[color]+(r.urgent?" · Ένδειξη γραμματείας · προτεραιότητα":"")+(issue?" · "+issue:""):issue;
        const category=color?colorLabels[color].split(" · ")[1]+" · δική σου επιλογή":urgent?"Αναφορά επείγοντος":issue||"Κλήση";
        flag(r.name,lead(r),explanation,()=>manage(group,explanation),{
          phone:true,caller:r,urgent,calm:color==="blue",category,
          label:"Έλεγχος κλήσης",times:group.map(x=>stamp(x.logged_at)).join(" / ")
        });
      }else{
        const repeat=r.repeat>1?"Επαναλαμβανόμενο αίτημα · ":"";
        job(r.name,lead(r),repeat+kind,open,retryAt?"Επανάκληση · "+stamp(retryAt):stamp(r.logged_at),
          r.handled?"done":callStatus,{call:r,confirmedAt:confirmation(false,r),types:r.types.map(t=>title[t]),priority:r.handled?4:0});
      }
    }
    const headers=window.CockpitDayMail?.();
    for(const mail of headers||[]){
      const group=window.CockpitDesk?.mail(mail)||"Email";
      const open=()=>{
        if(window.CockpitDayMail?.()?.some(m=>m.id===mail.id&&m.subject===mail.subject&&m.from===mail.from))
          window.CockpitOpenIcloudMail(mail.id);
        else draw();
      };
      const change=["Πρόγραμμα","Έλεγχος ραντεβού"].includes(group)&&/αλλαγ.{0,8}ωρα|μετακινηση ραντεβου/.test(norm(mail.subject));
      const posted=group==="ΓεΣΥ"&&/αναρτηση αποτελεσματ/.test(norm(mail.subject));
      const room=/^αλλαγη αιθουσας (στις|για) (?:[01]?\d|2[0-3]):[0-5]\d/.test(norm(mail.subject));
      if(change||posted||room){
        const reason=posted?"ΓεΣΥ · Ανάρτηση αποτελέσματος":room?"Αλλαγή αίθουσας με ώρα στο θέμα του email":"Αλλαγή ώρας στο θέμα του email";
        flag(mail.from,mail.subject,reason,open,{glyph:"mail",label:"Άνοιγμα email",priority:1,
          category:posted?"ΓεΣΥ · Email":"Email",calm:posted||room});
      }else job(mail.from,mail.subject,"Email",open,"","wait");
    }
    const tomorrow=new Date(Date.parse(today()+"T12:00Z")+86400000).toISOString().slice(0,10);
    const surgery=clinical.surgeries;
    if(surgery?.invalid)flag("Χειρουργεία","Έλεγχος ημερομηνίας",surgery.invalid+" με μη έγκυρη ημερομηνία",()=>nav.cases("surgery"),{label:"Χειρουργεία"});
    if(surgery?.later)job("Ιατρείο",surgery.later+" χειρουργεία μετά το επταήμερο","Χειρουργεία",()=>nav.cases("surgery"),"","wait");
    for(const r of clinical.tasks?.items||[]){
      let task=window.CockpitWorklist?.classify(r,today());
      if(task&&!r.lifecycle?.worklist&&r.responsible_role==="secretary"&&r.lifecycle?.assignment?.task_priority==="high")
        task={key:"now",rank:1,date:r.review_date||null,flag:true,reason:"Αυξημένη προτεραιότητα"};
      const open=()=>nav.obligations(clinical.tasks.actionsAvailable?r.pending_id:undefined);
      if(!task){flag(r.patient_name,r.description,"Έλεγχος ταξινόμησης",open,{glyph:"tasks",label:"Υποχρέωση"});continue;}
      const d=task.date;
      const assignmentInfo=r.responsible_role==="secretary" ? " · "+(r.checkpoint_storage_ready===false?"Στοιχεία ανάθεσης μη διαθέσιμα":window.CockpitAssignments.metadata(r.lifecycle?.assignment||{}))+(r.lifecycle?.assignment?.instructions?" · Οδηγίες: "+r.lifecycle.assignment.instructions:"") : "";
      if(task.flag)flag(r.patient_name,r.description,task.reason+(d?" · "+dayLabel(d):"")+assignmentInfo,open,
        {glyph:"tasks",label:"Άνοιξε υποχρέωση",category:task.reason==="Νέο στοιχείο"?task.reason:"Υποχρέωση",when:d?dayLabel(d):"",priority:2,calm:r.lifecycle?.worklist?.mode==="information",
         assignment:r.responsible_role==="secretary"?r.lifecycle?.assignment||{}:null,assignmentUnavailable:r.checkpoint_storage_ready===false});
      else if(task.key==="now" || (task.key==="later"&&d===tomorrow)){
        const late=d<today()&&r.lifecycle?.worklist?.mode!=="review";
        job(r.patient_name,(r.lifecycle?.worklist?.mode==="review"?"Επανέλεγχος · ":"")+r.description,
          "Υποχρεώσεις",open,(late?"Εκπρόθεσμη · ":"")+dayLabel(d)+assignmentInfo,d===tomorrow?"tomorrow":late?"late":"today",
          {late,due:d,priority:late?0:1,types:["Υποχρεώσεις",...(window.CockpitDesk?.topics(r.description)||[])]});
      }
      else if(Object.hasOwn(buckets,task.key)){
        // Preserve the worklist owner's classification and explicit next action.
        const reminder=r.lifecycle?.worklist?.reminder;
        const label=reminder&&d===reminder?"Υπενθύμιση":task.reason;
        deferred.push({name:r.patient_name,text:r.description,action:open,status:task.key,
          kind:label+assignmentInfo,date:d?dayLabel(d):""});
      }
      if(Object.hasOwn(buckets,task.key))buckets[task.key]++;
    }
    for(const a of Array.isArray(assignments)?assignments:[]){
      const open=()=>window.CockpitAssignments.open(a),meta=window.CockpitAssignments.metadata(a);
      const detail=meta+(a.instructions?" · Οδηγίες: "+a.instructions:"")+" · Τοπική ανάθεση";
      if(a.status==="done")job(a.patient_name,a.text,"Ανάθεση γραμματείας",open,a.completed_at?stamp(a.completed_at):"","done",
        {assignment:a,confirmedAt:a.completed_at?Date.parse(a.completed_at):null,types:["Αναθέσεις",meta]});
      else if(a.task_priority==="high"||(a.day&&a.day<today()))
        flag(a.patient_name,a.text,(a.day&&a.day<today()?"Εκπρόθεσμη · ":"")+detail,open,
          {assignment:a,glyph:"tasks",category:a.task_priority==="high"?"Αυξημένη προτεραιότητα · ιατρός":"Ανάθεση γραμματείας",label:"Άνοιγμα ανάθεσης",priority:0});
      else job(a.patient_name,a.text,"Ανάθεση γραμματείας",open,a.day?dayLabel(a.day):"Χωρίς προθεσμία",
        a.day&&a.day<=today()?"today":"wait",{assignment:a,due:a.day||"",types:["Αναθέσεις",meta]});
    }
    for(const r of clinical.surgeries?.attention||[]){
      const open=()=>nav.cases("surgery");
      if(r.date===today())flag(r.name,r.procedure||"Χειρουργείο","Χειρουργείο σήμερα · "+(r.time||"Χωρίς ώρα"),open,
        {label:"Χειρουργεία",category:"Χειρουργείο",when:r.time?"Αίθουσα "+r.time:"Σήμερα",priority:0});
      else job(r.name,r.procedure||"Χειρουργείο","Χειρουργεία",open,dayLabel(r.date)+" "+r.time,
        r.date===tomorrow?"tomorrow":"wait",{priority:0,due:r.date});
    }
    for(const r of clinical.reports?.items||[]){
      const open=()=>nav.cases("accidents");
      job(r.patient_name,r.writing?"Σύνταξη έκθεσης":"Έκθεση με ανεξόφλητο υπόλοιπο",
        "Εκθέσεις",open,r.date?"Καταγραφή · "+dayLabel(r.date):"Χωρίς ημερομηνία",r.date===today()?"today":"wait");
    }
    for(const r of clinical.rf?.items||[])job(r.patient_name,"Έγκριση RF χωρίς σύνδεση με χειρουργείο","RF",
      ()=>nav.cases("rf",r.id),r.decision_date?"Έγκριση · "+dayLabel(r.decision_date):"Χωρίς ημερομηνία","wait");
    flags.sort((a,b)=>Number(!!b.urgent)-Number(!!a.urgent)||Number(!!a.calm)-Number(!!b.calm)||(a.priority??3)-(b.priority??3));
    jobs.sort((a,b)=>(a.priority??3)-(b.priority??3)||(a.due||"").localeCompare(b.due||""));
    return {flags,jobs,buckets,deferred,undated:surgery?.undated};
  }
  const labels={today:"Σήμερα",active:"Ανοιχτές",previous:"Παλαιότερες κλήσεις",tomorrow:"Αύριο",late:"Εκπρόθεσμες προς έλεγχο",wait:"Λοιπές αναμονές",done:"Ολοκληρωμένες"};
  function showJobs(id){
    window.CockpitLayout?.set("dayWork",false);
    dialog.close();topic="";all=true;tab=id;draw();$("cd-jobs").scrollIntoView();
  }
  function unscheduled(){
    dialog.close();
    nav.cases("surgery");
    window.CockpitSurgeryQueue?.showUndated();
  }
  function alertCard(x){
    const card=el("article","cd-flag"+(x.calm?" desk-calm":""));
    const glyph=x.glyph||(x.phone?"phone":"calendar");
    const timing=el("span","day-time",x.when||"");
    const category=x.category||(glyph==="tasks"?"Υποχρέωση":glyph==="note"?"Έκθεση":"Πρόγραμμα");
    const details=()=>{
      if(x.caller){x.action();return;}
      show(x.text,el("p","",x.name),el("p","",x.hint),x.slots?slots(x.slots):null,
        button(x.label,()=>{dialog.close();x.action();},"cd-btn cd-main"),
        x.slots?button("Επανέλεγχος",()=>{dialog.close();refresh();}):null);
    };
    if(x.caller){
      const relative=el("strong");
      const retryAt=retries.get(x.caller.todo_id)?.date;
      if(retryAt)relative.dataset.retryTime=retryAt;
      else relative.dataset.logged=x.caller.logged_at;
      const at=retryAt||Date.parse(x.caller.logged_at);
      timing.replaceChildren(relative,el("small","",iso.format(at)===today()?time.format(at):stamp(at)));
    }
    const meta=el("span","day-card-meta",icon(glyph),el("span","",category),timing);
    const copy=button(meta,details,"cd-summary"+(x.urgent?" cd-urgent":""));
    copy.append(el("strong","day-reason",x.text));
    copy.append(el("span","cd-card-details","Λεπτομέρειες ›"));
    copy.append(el("span","day-who",x.name||"Άγνωστος καλών"));
    if(x.assignment)copy.append(el("small","cd-source-note",(x.assignmentUnavailable?"Στοιχεία ανάθεσης μη διαθέσιμα":window.CockpitAssignments.metadata(x.assignment))+
      (x.assignment.instructions?" · Οδηγίες: "+x.assignment.instructions:"")));
    if(x.caller?.urgent&&cardColor(x.caller))copy.append(el("small","cd-source-note","Ένδειξη γραμματείας · προτεραιότητα"));
    const options=button("•••",details,"day-options");
    options.setAttribute("aria-label","Λεπτομέρειες · "+x.text);
    options.title="Γιατί εμφανίζεται και επιλογές";
    const phone=x.caller&&dial(x.caller);
    if(phone)phone.textContent="Κάλεσε · "+x.caller.phone;
    const primary=phone||button(x.label,x.action);
    primary.className="day-action";
    card.append(copy,el("div","cd-actions",primary,options));
    return card;
  }
  function sourceStatus(){
    const problems=failed.slice();
    const available=[
      ...(!count.hidden||agendaError?[[!agendaError,"Πρόγραμμα"]]:[]),
      [calls&&!failed.includes("Αιτήματα"),"Αιτήματα"],
      [Array.isArray(summaryReview)&&!summaryReviewPartial,"Έλεγχος συνοψών"],
      [calendar&&!failed.includes("Κρατήσεις"),"Κρατήσεις"],
      [clinical.surgeries,"Χειρουργεία"],
      [clinical.tasks?.actionsAvailable,"Υποχρεώσεις"],
      [Array.isArray(assignments),"Αναθέσεις φακέλου"],
      [clinical.rf&&!clinical.rf.partial,"RF"],
      [clinical.reports&&!clinical.reports.partial,"Εκθέσεις"],
      [window.CockpitDayMail?.(),"Email"]
    ];
    for(const [ok,name] of available)if(!ok&&!problems.includes(name))problems.push(name);
    sources.textContent="Πηγές "+available.filter(([ok])=>ok).length+"/"+available.length;
    if(calls?.some(r=>r.handled===null))problems.push("Ταυτοποίηση αιτημάτων");
    sources.classList.toggle("day-partial",!!problems.length);
    sourceNotice.hidden=!problems.length;
    const lastAgenda=observed.get("agenda");
    const previous=agendaError&&lastAgenda&&iso.format(lastAgenda.at)===today()?
      " · Τελευταία εικόνα "+time.format(lastAgenda.at)+" · Ραντεβού τότε "+lastAgenda.total:"";
    sourceNotice.textContent=problems.length?(loading?"Ενημέρωση":"Δεν επιβεβαιώθηκαν")+" · "+problems.join(", ")+previous:"";
    return problems.length;
  }
  function updateDock(flags,partial){
    dock.replaceChildren();
    if(!flags.length&&!partial)return;
    const urgent=flags.filter(x=>x.urgent).length;
    dock.append(el("summary","",icon("flag"),flags.length?el("span","",flags.length+(flags.length===1?" επισήμανση":" επισημάνσεις")):null,
      urgent?el("strong","",urgent+" με προτεραιότητα"):null,partial?el("span","dock-coverage","Ελλιπής ενημέρωση"):null));
    const list=el("div","day-dock-list");
    for(const item of flags){
      const detail=el("span","",item.text,el("small","",item.name," · ",item.hint));
      const launch=button(detail,()=>{
        if(window.CockpitDailyBrief?.active()&&!window.CockpitDailyBrief.depart())return;
        item.action();
      },"dock-item");
      if(item.urgent)launch.classList.add("dock-red");
      if(item.calm)launch.classList.add("dock-blue");
      list.append(launch);
    }
    if(partial)list.append(button("Πηγές",()=>sources.click(),"cd-link"));
    dock.append(list);
  }
  let expanded=false;
  function draw(){
    if(!session){
      root.replaceChildren(button("Σύνδεση για τις εργασίες ημέρας",()=>window.dispatchEvent(new Event("clinical:request-login"))));return;
    }
    if(secretary){secretaryView();return;}
    const {flags,jobs,buckets}=work();
    window.CockpitDailyBrief?.sync?.();
    const attention=el("section","cd-panel cd-attention");
    const partial=sourceStatus();
    updateDock(flags,partial);
    const total=failed.includes("Αιτήματα")?null:calls?.filter(r=>!r.handled).length;
    attention.append(el("div","cd-between cd-head",heading("flag","Άμεση προσοχή",pill(flags.length)),
      link("Αιτήματα"+(total!=null?" · "+total:"")+" →",requests)));
    attention.append(summaryRefreshNotice());
    const limit=expanded?flags.length:8;
    const extraUrgent=flags.slice(limit).filter(x=>x.urgent).length;
    for(const item of flags.slice(0,limit))attention.append(alertCard(item));
    if(flags.length>limit||expanded&&flags.length>8)attention.append(button(expanded?"Λιγότερα":"Άλλες "+(flags.length-limit)+" · με ένδειξη επείγοντος "+extraUrgent,()=>{expanded=!expanded;draw();},"cd-link cd-expand"));
    const panel=el("section","cd-panel");panel.id="cd-jobs";
    panel.append(el("div","cd-between cd-head",el("h2","cd-title","Αιτήματα και υποχρεώσεις")));
    const select=el("select");select.setAttribute("aria-label","Θέμα εργασιών");
    select.append(new Option("Όλα τα θέματα",""));
    const options=new Set(jobs.flatMap(x=>x.types||[x.kind]));
    if(topic)options.add(topic);
    for(const value of [...options].sort((a,b)=>a.localeCompare(b,"el")))select.append(new Option(value,value));
    select.value=topic;select.onchange=()=>{secondary.open=false;topic=select.value;all=false;draw();};
    const filters=el("div","cd-filters");
    const filterToggle=el("summary","",icon("filters"));
    filterToggle.setAttribute("aria-label","Φίλτρα");
    filterToggle.title=topic||"Φίλτρα";
    const secondary=el("details","day-filters",filterToggle);
    secondary.open=!!root.querySelector(".day-filters[open]");
    const incomplete=!calls||failed.includes("Αιτήματα")||!clinical.tasks?.actionsAvailable||!Array.isArray(assignments);
    const selected=jobs.filter(j=>!topic||(j.types||[j.kind]).includes(topic));
    for(const [id,label] of Object.entries(labels)){
      if(id==="late"||(["wait","previous"].includes(id)&&tab!==id&&!selected.some(j=>j.status===id)))continue;
      const amount=selected.filter(j=>id==="active"?j.status!=="done":j.status===id).length;
      const toggle=button(label+" "+(incomplete&&!amount?"—":amount),()=>{secondary.open=false;tab=id;all=false;draw();},"cd-tab");
      toggle.setAttribute("aria-pressed",String(tab===id));(["today","active","done"].includes(id)?filters:secondary).append(toggle);
    }
    secondary.append(select,button(all?"Σύνοψη":"Προβολή όλων",()=>{all=!all;draw();},"cd-link"));
    const missing=link("Κλήσεις χωρίς σύνοψη · "+(missingSummary===null?"—":missingSummary),"?view=calls&missing=1");
    missing.className="cd-tab cd-missing-summary";
    if(missingSummary===null)missing.title="Ο αριθμός δεν επιβεβαιώθηκε. Άνοιξε τις κλήσεις για έλεγχο.";
    filters.append(missing,secondary);
    panel.firstElementChild.append(filters);
    if(topic)panel.append(button(topic+" ×",()=>{topic="";draw();},"cd-link day-topic"));
    const list=selected.filter(j=>tab==="active"?j.status!=="done":j.status===tab);
    if(tab==="late")list.sort((a,b)=>a.due.localeCompare(b.due));
    if(tab==="late")panel.append(el("div","cd-between cd-head",heading("tasks",labels.late,pill(list.length)),
      button("Επιστροφή στο σήμερα",()=>showJobs("today"),"cd-link")));
    for(const j of list.slice(0,all?undefined:5)){
      const row=el("div","cd-work");
      if(j.call?.todo_id){
        const check=el("input");check.type="checkbox";check.checked=j.call.handled;
        check.disabled=busy||failed.includes("Αιτήματα");
        check.setAttribute("aria-label",(check.checked?"Επαναφορά":"Διεκπεραίωση")+" αιτήματος · "+j.name);
        check.onchange=()=>{check.checked=j.call.handled;save([j.call]);};
        row.append(check);
      }else row.append(el("span","day-spacer"));
      const glyph=j.call?(j.call.types.includes("results")&&/αιμα|αναλυσ/.test(norm(j.text))?"lab":
        j.call.types.some(t=>t==="message"||t==="callback")?"phone":"note"):j.kind==="Email"?"mail":"tasks";
      row.append(icon(glyph));
      const text=el("span","",el("strong","",j.name||"Άγνωστος καλών"),el("span","cd-description",j.text));
      if(j.assignment)text.append(el("small","cd-assignment-meta",window.CockpitAssignments.metadata(j.assignment)+
        (j.assignment.instructions?" · Οδηγίες: "+j.assignment.instructions:"")));
      const action=button(text,j.action,"cd-workopen");
      action.append(el("span",j.late?"cd-tag cd-late":"cd-tag",j.date.replace(/^Σήμερα · /,""),el("small","",j.kind)));
      const scheduled=j.call&&!j.call.handled&&retries.get(j.call.todo_id)?.date;
      if(scheduled){
        const countdown=el("small","day-elapsed");
        countdown.dataset.retryTime=scheduled;
        action.querySelector(".cd-tag").append(countdown);
      }
      row.append(action);
      const tool=requestTool(j.call);
      if(tool)row.append(tool);
      if(j.call){
        const phone=dial(j.call);
        if(phone){
          phone.setAttribute("aria-label",phone.textContent);
          phone.replaceChildren(icon("phone"));
          row.append(phone);
        }
      }
      panel.append(row);
    }
    if(all&&list.length>5)panel.append(button("Σύνοψη",()=>{all=false;draw();},"cd-link cd-expand"));
    if(!list.length)panel.append(el("p","cd-hint",incomplete?"Η λίστα είναι ελλιπής.":"Δεν εμφανίζονται εργασίες με αυτή την επιλογή."));
    if(!all && list.length>5)panel.append(button(list.length===6?"Άλλη 1 εργασία":"Άλλες "+(list.length-5)+" εργασίες",()=>{all=true;draw();},"cd-link cd-expand"));
    footer.before(more);
    footer.parentElement.querySelectorAll(".day-bottom,.day-more .cd-follow").forEach(node=>node.remove());
    const overdue=jobs.filter(j=>j.status==="late").length;
    const undated=clinical.surgeries?.undated;
    {
      const links=el("div","cd-follow");
      links.setAttribute("aria-label","Άλλες εκκρεμότητες");
      links.append(button(el("span","","Χειρουργεία · Προς προγραμματισμό ",pill(undated??"—")),undated?unscheduled:()=>nav.cases("surgery"),"cd-link cd-unscheduled"));
      links.append(button(el("span","","Εκπρόθεσμες ",pill(clinical.tasks?overdue:"—")),()=>showJobs("late"),"cd-link cd-overdue"));
      const bottom=el("div","day-bottom",links,more);
      footer.before(bottom);
    }
    if(clinical.tasks){
      const links=el("div","cd-follow cd-obligation-links");
      links.setAttribute("aria-label","Ενεργές υποχρεώσεις ασθενών");
      links.append(button("Υποχρεώσεις ασθενών →",()=>nav.obligations(),"cd-link"));
      for(const [key,label] of [["wait","Σε αναμονή"],["visit","Στην επίσκεψη"],["none","Χωρίς προθεσμία"],["later","Προσεχείς"]]){
        const b=button(label,()=>nav.obligations(null,key),"cd-link");
        b.dataset.filter=key;b.append(pill(buckets[key]),icon("right"));links.append(b);
      }
      more.append(links);
    }

    if(tab==="done")panel.append(el("p","cd-hint","Διεκπεραιωμένα αιτήματα και έλεγχοι κρατήσεων της διαθέσιμης περιόδου."));
    const old=document.activeElement,focus=root.contains(old)?old.getAttribute("aria-label")||old.textContent:null;
    const layout=window.CockpitLayout;
    layout?.panel(attention,"dayDecisions","αποφάσεων",flags.some(x=>x.urgent)?"Ένδειξη επείγοντος":"");
    const counts=[labels.late+" · "+(clinical.tasks?selected.filter(j=>j.status==="late").length:"—"),
      "Ανοιχτές · "+(incomplete?"—":selected.filter(j=>j.status!=="done").length)];
    layout?.panel(panel,"dayWork","εργασιών",counts.join("  /  "));
    attention.hidden=!flags.length;
    root.replaceChildren(attention,panel);elapsedTimes();
    if(focus)Array.from(root.querySelectorAll("button,input,select")).find(x=>(x.getAttribute("aria-label")||x.textContent)===focus)?.focus({preventScroll:true});
    last.replaceChildren(loading?"Επανέλεγχος…":loaded?"Έλεγχος αιτημάτων · "+time.format(loaded):"",
      button("Επανέλεγχος",()=>{refresh();window.CockpitHomeAttention.refresh();$("homeAgendaRefresh").click();},"cd-link"));
    clearTimeout(dueTimer);
    const next=Math.min(...[...retries.values()].map(x=>x.date).filter(t=>t>Date.now()));
    if(Number.isFinite(next))dueTimer=setTimeout(()=>{draw();refresh();},next-Date.now()+10);
  }
})();
