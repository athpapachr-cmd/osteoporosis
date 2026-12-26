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
    const close=button("Κλείσιμο",()=>dialog.close(),"cd-link");
    dialog.replaceChildren(el("div","cd-between",h,close),...body.filter(x=>x!=null));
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
  const search=$("visitPatientSearch"), searchBlock=search.parentElement;
  const searchMenu=el("div","cd-results");
  const add=button("Καταγραφή επίσκεψης",()=>window.CockpitPatientEntry.open({capture:true,name:search.value}),"cd-btn cd-main");
  add.prepend(icon("plus"));
  const tools=el("div","cd-tools",add);
  search.placeholder="Ασθενής ή λειτουργία…";
  searchBlock.append(searchMenu,button("⌘ K",()=>$("doctorActionsButton").click(),"cd-key"));
  const hero=el("div","cd-hero",el("div","",el("h1","","Ημέρα μου"),el("div","cd-meta",clock,sources)),tools);
  if(!secretary)tools.append(sources);
  if(secretary){
    home.classList.add("cd-secretary");
    hero.replaceChildren(el("div","",el("h1","","Γραμματέας"),el("div","cd-meta",clock,sources)),
      el("div","cd-actions",link("Ιστορικό κλήσεων","?view=calls"),link("Ημέρα μου","?view=day")));
    tools.hidden=true;hero.append(tools);
  }
  const hours=secretary?null:window.CockpitClinicHours?.create({
    valid:()=>!!session&&!home.hidden&&!$("doctorMainView").hidden&&!home.classList.contains("db-open"),
    denied:()=>window.dispatchEvent(new Event("clinical:unauthenticated"))
  });
  home.prepend(hero,feedback,calendarNotice);
  if(hours){
    hero.after(hours.node);
    new MutationObserver(()=>{
      if(home.hidden||$("doctorMainView").hidden||home.classList.contains("db-open"))hours.reset();
    }).observe(home,{attributes:true,attributeFilter:["hidden","class"]});
    new MutationObserver(()=>{if($("doctorMainView").hidden)hours.reset();})
      .observe($("doctorMainView"),{attributes:true,attributeFilter:["hidden"]});
  }
  home.classList.add("cd");
  const dock=el("details","day-dock");
  if(!secretary)$("doctorMainView").prepend(dock);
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
  footer.before(more);
  agendaPanel.classList.add("cd-unfold");
  const unfold=button("",()=>{agendaPanel.classList.toggle("cd-unfold");syncAgenda();},"cd-link cd-unfold-button");
  let agendaLabel="";
  function syncAgenda(){
    const open=agendaPanel.classList.contains("cd-unfold");
    unfold.textContent=open?"Σύμπτυξη ⌃":(agendaLabel||"Ανάπτυξη")+" ⌄";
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
  home.querySelector(".clinical-calendar-actions").prepend($("homeAgendaRefresh"));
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
  let clinical, userEpoch, session, calls=null, calendar=null, loaded=0, failed=[], changed=[];
  let tab="today", topic="", all=false, busy=false, loading=false, queued=false, timer, dueTimer;
  const retryPrefix="ce.retry.v1.";
  const retries=new Map();
  // Display only, scoped to this unlocked page and the exact reviewed request.
  const cardColors=new Map();
  const colorLabels={red:"Κόκκινο · Προσοχή",amber:"Κεχριμπαρένιο · Ενέργεια",blue:"Γαλάζιο · Ενημέρωση"};
  function cardColor(row){
    const saved=cardColors.get(row.todo_id);
    if(!saved||row.handled!==false)return null;
    const original=saved.row;
    return original.summary===row.summary&&original.logged_at===row.logged_at&&original.urgent===row.urgent&&
      original.name===row.name&&original.phone===row.phone&&original.original===row.original&&
      original.narrative===row.narrative?saved.color:null;
  }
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
  let handoffs=null, section="out", directoryTicket=0;
  async function loadHandoffs(){
    if(!secretary||!session||window.CockpitStaffRole==="secretary")return;
    const active=session,ticket=++directoryTicket;
    try{
      const data=await read(base+"/patients-v2",active);
      if(active!==session||ticket!==directoryTicket)return;
      if(!Array.isArray(data))throw Error();
      const waiting=[];
      for(const person of data){
        if(!person.id||typeof person.name!=="string"||!Array.isArray(person.tasks))throw Error();
        for(const t of person.tasks){
          if(t.personal===true&&t.owner==="Γραμματεία"&&typeof t.text==="string"){
            waiting.push({id:person.id,name:person.name,text:t.text,due:t.due});
          }
        }
      }
      handoffs=waiting.sort((a,b)=>(a.due||"9999").localeCompare(b.due||"9999"));
    }catch{
      if(active!==session||ticket!==directoryTicket)return;
      handoffs=false;
    }
    draw();
  }
  function callable(row){
    const digits=String(row.phone||"").replace(/[ ()-]/g,"");
    return row.todo_id&&row.handled===false&&/^\+?[0-9]{5,15}$/.test(digits)?digits:null;
  }
  function requestTool(row){
    if(!row||row.handled!==false||!row.todo_id)return null;
    const request=norm(row.summary||"");
    const shortcut=request.includes("αδεια ασθενειας")||request.includes("αναρρωτικη αδεια")?["Άδεια","sick-leave"]:
      request.includes("παραπεμπτικ")&&request.includes("φυσιοθεραπ")?["Φυσιοθεραπεία","physio-referral"]:
      /συνταξη ιατρικης εκθεσης/.test(request)&&!request.includes("αντιγραφ")?["Έκθεση","medical-report"]:null;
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
    const queue=el("section","cd-panel desk-queue");
    const filters=el("div","cd-filters");
    const rows=calls||[];
    const tabs=[["out","Επανακλήσεις",rows.filter(callable)],
      ["in","Εισερχόμενα αιτήματα",rows.filter(x=>x.handled!==true)],
      ["done","Διεκπεραιωμένα",rows.filter(x=>x.handled===true)]];
    for(const [key,text,items] of tabs){
      const b=button(text+(calls&&!failed.includes("Αιτήματα")?" · "+items.length:""),()=>{section=key;draw();},"cd-tab");
      b.setAttribute("aria-pressed",String(key===section));filters.append(b);
    }
    queue.append(el("div","cd-head cd-between",heading("phone","Κλήσεις γιατρού"),link("Όλα τα αιτήματα",requests)),filters,
      el("p","cd-hint","Χειροκίνητη κλήση από τη συσκευή σου. Επιβεβαίωσε την ταυτότητα πριν δώσεις πληροφορίες. Η κλήση δεν ολοκληρώνει το αίτημα."));
    const work=tabs.find(([k])=>k===section)[2];
    if(failed.includes("Αιτήματα")||!calls)queue.append(el("p","cd-warning",loading?"Ανανέωση…":"Δεν επιβεβαιώθηκαν τα αιτήματα. Κάνε επανέλεγχο."));
    else if(!work.length)queue.append(el("p","cd-hint","Δεν υπάρχουν εγγραφές σε αυτή την επιλογή."));
    else for(const row of work.slice().sort((a,b)=>Number(!!b.urgent)-Number(!!a.urgent)||
      Number(b.types.includes("appointment"))-Number(a.types.includes("appointment")))){
      const remind=retries.get(row.todo_id)?.date;
      const match=fresh(calendar)&&!failed.includes("Κρατήσεις")&&calendar.matches?.[row.todo_id];
      const info=el("div","",el("small","desk-tag",stamp(row.logged_at)+" · "+(title[row.types[0]]||"Αίτημα")),
        el("h3","",row.name||"Άγνωστος καλών"),el("p","",lead(row)));
      if(row.repeat>1)info.append(el("small","cd-hint","Επαναλαμβανόμενο αίτημα · έλεγξε τις προηγούμενες κλήσεις."));
      if(match?.possible)info.append(el("small","cd-warning","Πιθανή αντιστοίχιση · έλεγχος ταυτότητας"));
      else if(match?.bookings?.length)for(const slot of match.bookings)info.append(el("small","desk-next",stamp(slot.start)+" · "+slot.clinic));
      else if(row.types.includes("appointment"))info.append(el("small","cd-hint","Χρειάζεται έλεγχος στο ημερολόγιο."));
      if(remind)info.append(el("p","desk-next","Νέα προσπάθεια · "+stamp(remind)));
      const controls=el("div","cd-actions",section==="out"?dial(row):null,
        button("Διαχείριση",()=>manage([row])),row.types.includes("appointment")?link("Πρόγραμμα ↗",week,"cd-link",true):null);
      queue.append(el("article","desk-request"+(row.urgent?" desk-hot":""),info,controls));
    }
    const aside=el("section","cd-panel",el("div","cd-head",heading("tasks","Αναμονή από Γραμματεία")),
      el("p","cd-hint","Εργασίες που όρισες στον φάκελο. Δεν έχουν σταλεί στην τηλεφωνική υπηρεσία."));
    if(!handoffs?.length)aside.append(el("p","cd-hint",handoffs===false?"Το μητρώο δεν είναι διαθέσιμο.":handoffs===null?"Ανάκτηση εργασιών…":"Καμία εργασία σε αναμονή."));
    else for(const t of handoffs)aside.append(el("article","desk-handoff",el("strong","",t.name),
      el("p","",t.text),el("small","",t.due?dayLabel(t.due):"Χωρίς ημερομηνία"),
      button("Φάκελος και ενέργειες",()=>{if(session&&handoffs?.includes(t))window.CockpitDeskTasks?.(t.id);},"cd-link")));
    aside.append(el("div","cd-head",link("Ασθενείς →","?view=patients")));
    root.replaceChildren(queue,aside);
    last.replaceChildren(loading?"Ανανέωση…":loaded?"Έλεγχος · "+time.format(loaded):"",button("Επανέλεγχος",refresh,"cd-link"));
  }

  let statusSchedule=null,statuses=null,statusVersion=0;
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
    statuses=statusSchedule=null;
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
    sources.textContent="Πηγές";
    footer.parentElement.querySelector(".day-bottom")?.remove();
    more.querySelector(".cd-follow")?.remove();
    more.open=false;
    clearStatus();
    window.CockpitDailyBrief?.reset?.();
    handoffs=null;directoryTicket++;section="out";
    session?.abort();session=null;clearTimeout(timer);clearTimeout(dueTimer);
    calls=calendar=null;loaded=0;failed=[];changed=[];retries.clear();cardColors.clear();confirmed.clear();pendingReplies.clear();expanded=false;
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
    const active=session;
    last.textContent="Επανέλεγχος…";
    const [queue,context]=await Promise.allSettled([read(api,active),read(api+"/context",active)]);
    if(active!==session)return;
    failed=[];
    if(queue.value?.source==="reception_requests" && Array.isArray(queue.value.requests)){
      observed.set("calls",Date.now());
      calls=queue.value.requests;
      await readRetries(calls,active);
      if(active===session){
        for(const id of cardColors.keys()){
          const current=calls?.find(row=>row.todo_id===id);
          if(!current||!cardColor(current))cardColors.delete(id);
        }
      }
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
  window.addEventListener("focus",schedule);
  document.addEventListener("visibilitychange",()=>{if(!document.hidden)schedule();});
  window.addEventListener("pageshow",e=>{if(e.persisted)location.reload();});
  window.addEventListener("pagehide",reset);
  window.addEventListener("storage",e=>{if(e.key?.startsWith(retryPrefix))schedule();});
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
      node.textContent=minutes>=0?"πριν "+(minutes<60?minutes+"′":Math.floor(minutes/60)+" ώρες"):"";
    }
  }
  function tick(){elapsedTimes();const d=new Date();clock.textContent=full.format(d)+" · "+time.format(d)+" Κύπρου";}
  tick();window.setInterval(tick,15000);
  window.CockpitDay={update,badge,prepare,refreshStatus,mailChanged(){if(session&&!secretary)draw();},agenda(n,summary="",empty=false,list,date){
    if(statusSchedule!==list||!list)window.CockpitDailyBrief?.agenda?.(date,n);
    const next=home.querySelector(".day-next");
    if(next){
      const upcoming=date===today()&&list?.filter(r=>Date.parse(r.start_at)>Date.now()).sort((a,b)=>Date.parse(a.start_at)-Date.parse(b.start_at))[0];
      next.textContent=upcoming?"Επόμενο στις "+time.format(new Date(upcoming.start_at))+" · "+(upcoming.patient_display_name||"Χωρίς όνομα"):"";
      next.hidden=!upcoming;
    }
    prepare(list,date);
    count.hidden=n==null;count.textContent=n==null?"":String(n);

    agendaPanel.classList.toggle("cd-compact",!!summary);
    agendaPanel.classList.toggle("cd-empty-agenda",empty);
    agendaLabel=summary;syncAgenda();
  }};
  if(!secretary)window.CockpitDailyBrief?.mount({home,hero,el,button,link,today,time,full,stamp,week,base,
    authorized:()=>!!session, work, coverage, showJobs, unscheduled,
    showFlags:()=>{window.CockpitLayout?.set("dayDecisions",false);expanded=true;draw();root.querySelector(".cd-attention").scrollIntoView();},
    obligations:()=>nav.obligations(), cases:()=>nav.cases("surgery"),
    ready:()=>loaded&&!failed.length&&window.CockpitDayMail?.()&&clinical.tasks?.actionsAvailable&&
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
        if(!check)cardColors.delete(row.todo_id);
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
  function manage(group){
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
      const match=calendar?.matches?.[r.todo_id];
      if(!fresh(calendar)||failed.includes("Κρατήσεις"))box.append(el("p","","Δεν επιβεβαιώθηκε το πρόγραμμα."));
      else if(match?.possible)box.append(el("p","","Πιθανή αντιστοίχιση · επιβεβαίωσε την ταυτότητα."));
      else for(const b of match?.bookings||[])box.append(el("p","",stamp(b.start)+" · "+b.clinic+" · "+b.reason));
      if(!done && r.todo_id){
        const colors=el("select","cd-card-color",new Option("Αρχική ένδειξη",""));
        for(const [color,label] of Object.entries(colorLabels))colors.append(new Option(label,color));
        colors.value=cardColor(r)||"";
        colors.disabled=busy||!valid(r,false);
        colors.onchange=()=>{
          if(busy||!valid(r,false)){
            colors.value=cardColor(r)||"";
            return;
          }
          if(colors.value)cardColors.set(r.todo_id,{row:{...r},color:colors.value});
          else cardColors.delete(r.todo_id);
          draw();
        };
        box.append(el("label","cd-card-choice","Χρώμα καρτέλας",colors),
          el("small","cd-hint","Μόνο στην ανοιχτή σελίδα · Η κλήση παραμένει ανοιχτή."));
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
      ...parts,el("div","cd-between",submit,link("Εισερχόμενα ↗","/static/cockpit/#icloud-mail","cd-link",true)));
    if(active && window.CockpitCallPendingLookup && window.CockpitStaffRole!=="secretary"){
      dialog.append(lookup);
      const current=()=>session===active&&dialog.open&&dialog.contains(lookup)&&!active.signal.aborted;
      window.CockpitCallPendingLookup(lookup,current,active.signal);
    }
  }
  function coverage(){
    const lines=[
      "Αιτήματα · "+(observed.has("calls")?stamp(observed.get("calls"))+" · ":"")+(!calls?"Χωρίς στοιχεία":calls.length+" διαθέσιμα"),
      "Κρατήσεις · "+(calendar?stamp(calendar.fetched_at)+" · έως "+dayLabel(calendar.coverage_end)+" (δεν περιλαμβάνεται)":"Χωρίς στοιχεία")
    ];
    for(const [key,label] of [["surgeries","Χειρουργεία"],["tasks","Ενεργές υποχρεώσεις"],["rf","Εγκεκριμένες RF"],["reports","Εκθέσεις"]]){
      const data=clinical?.[key];
      lines.push(label+" · "+(observed.has(key)?stamp(observed.get(key))+" · ":"")+(data==null?"Δεν επιβεβαιώθηκε":data.partial?"Μερική προβολή":"Διαθέσιμη προβολή"));
    }
    lines.push(window.CockpitDayMail?.()?"Email · σύνοψη έως 4 μηνυμάτων, όχι ολόκληρη η θυρίδα":"Email · η σύνοψη δεν επιβεβαιώθηκε");
    if(clinical?.tasks&&!clinical.tasks.actionsAvailable)lines.push("Υποχρεώσεις · περιορισμένη ταυτοποίηση");
    if(failed.length)lines.push("Απέτυχε η ανανέωση · "+failed.join(", "));
    return lines;
  }
  function work(){
    const flags=[],jobs=[],deferred=[],buckets={wait:0,visit:0,none:0,later:0};
    const job=(name,text,kind,action,date="",status="today",extra={})=>jobs.push({name,text,kind,action,date,status,...extra});
    const flag=(name,text,hint,action,options={})=>flags.push({name,text,hint,action,...options});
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
      const grouped=r.repeat>1 && r.todo_id && !r.handled && !retries.has(r.todo_id)&&!cardColor(r);
      const key=grouped?JSON.stringify([norm(r.name),r.phone,norm(r.summary)]):Symbol();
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
        waiting?"":retryAt?"Ώρα επανάκλησης":r.repeat>1?"Επαναλαμβανόμενο αίτημα · "+kind:
        pendingReplies.has(r.todo_id)?"Αναμένεται ακόμη απάντηση":"";
      const label=color?"Κλήση · "+colorLabels[color].split(" · ")[1]+" (δική σου επιλογή)":issue;
      const hint=(color&&issue?issue+" · ":"")+(retryAt?"Επανάκληση "+stamp(retryAt)+" · ":"")+lead(r);
      if(!r.handled && label)flag(r.name,label,color&&r.urgent?"Ένδειξη γραμματείας · προτεραιότητα. "+hint:hint,open,{phone:true,caller:r,originalHint:hint,urgent,calm:color==="blue",label:"Διαχείριση κλήσεων",times:group.map(x=>stamp(x.logged_at)).join("  /  ")});
      else job(r.name,lead(r),kind,open,retryAt?"Επανάκληση · "+stamp(retryAt):stamp(r.logged_at),r.handled?"done":callStatus,
        {call:r,confirmedAt:confirmation(false,r),types:r.types.map(t=>title[t]),priority:r.handled?4:0});
    }
    const headers=window.CockpitDayMail?.();
    for(const mail of headers||[]){
      const group=window.CockpitDesk?.mail(mail)||"Email";
      const open=()=>{
        if(window.CockpitDayMail?.()?.some(m=>m.id===mail.id&&m.subject===mail.subject&&m.from===mail.from))
          window.CockpitOpenIcloudMail(mail.id);
        else draw();
      };
      if(["ΓεΣΥ","Πρόγραμμα","Έλεγχος ραντεβού","Εξετάσεις","Απεικονίσεις","Αρχεία προς έλεγχο","Έγγραφα"].includes(group))
        flag(mail.from,mail.subject,group==="ΓεΣΥ"?"Ειδοποίηση · επιβεβαίωσε το έγγραφο στο ΓεΣΥ.":"Email · "+group,open,
          {glyph:"mail",label:"Άνοιγμα email",calm:group!=="Πρόγραμμα"&&group!=="Έλεγχος ραντεβού"});
      else job(mail.from,mail.subject,"Email",open,"","wait");
    }
    const tomorrow=new Date(Date.parse(today()+"T12:00Z")+86400000).toISOString().slice(0,10);
    const surgery=clinical.surgeries;
    if(surgery?.invalid)flag("Χειρουργεία","Έλεγχος ημερομηνίας",surgery.invalid+" με μη έγκυρη ημερομηνία",()=>nav.cases("surgery"),{label:"Χειρουργεία"});
    if(surgery?.later)job("Ιατρείο",surgery.later+" χειρουργεία μετά το επταήμερο","Χειρουργεία",()=>nav.cases("surgery"),"","wait");
    for(const r of clinical.tasks?.items||[]){
      const task=window.CockpitWorklist?.classify(r,today());
      const open=()=>nav.obligations(clinical.tasks.actionsAvailable?r.pending_id:undefined);
      if(!task){flag(r.patient_name,r.description,"Έλεγχος ταξινόμησης",open,{glyph:"tasks",label:"Υποχρέωση"});continue;}
      const d=task.date;
      if(task.flag)flag(r.patient_name,r.description,task.reason+(d?" · "+dayLabel(d):""),open,
        {glyph:"tasks",label:"Υποχρέωση",calm:r.lifecycle?.worklist?.mode==="information"});
      else if(task.key==="now" || (task.key==="later"&&d===tomorrow)){
        const late=d<today()&&r.lifecycle?.worklist?.mode!=="review";
        job(r.patient_name,(r.lifecycle?.worklist?.mode==="review"?"Επανέλεγχος · ":"")+r.description,
          "Υποχρεώσεις",open,(late?"Εκπρόθεσμη · ":"")+dayLabel(d),d===tomorrow?"tomorrow":late?"late":"today",
          {late,due:d,priority:late?0:1,types:["Υποχρεώσεις",...(window.CockpitDesk?.topics(r.description)||[])]});
      }
      else if(Object.hasOwn(buckets,task.key)){
        // Preserve the worklist owner's classification and explicit next action.
        const reminder=r.lifecycle?.worklist?.reminder;
        const label=reminder&&d===reminder?"Υπενθύμιση":task.reason;
        deferred.push({name:r.patient_name,text:r.description,action:open,status:task.key,
          kind:label,date:d?dayLabel(d):""});
      }
      if(Object.hasOwn(buckets,task.key))buckets[task.key]++;
    }
    for(const r of clinical.surgeries?.attention||[]){
      const open=()=>nav.cases("surgery");
      if(r.date===today())flag(r.name,r.procedure||"Χειρουργείο","Χειρουργείο σήμερα · "+(r.time||"Χωρίς ώρα"),open,
        {label:"Χειρουργεία",priority:1,calm:!!r.time});
      else job(r.name,r.procedure||"Χειρουργείο","Χειρουργεία",open,dayLabel(r.date)+" "+r.time,
        r.date===tomorrow?"tomorrow":"wait",{priority:0,due:r.date});
    }
    for(const r of clinical.reports?.items||[]){
      const open=()=>nav.cases("accidents");
      if(r.writing&&r.date===today())flag(r.patient_name,"Σύνταξη έκθεσης","Εκθέσεις · σημερινή εγγραφή",open,
        {label:"Εκθέσεις",glyph:"note",calm:true,priority:2});
      else job(r.patient_name,r.writing?"Σύνταξη έκθεσης":"Έκθεση με ανεξόφλητο υπόλοιπο",
        "Εκθέσεις",open,r.date?"Καταγραφή · "+dayLabel(r.date):"Χωρίς ημερομηνία","wait");
    }
    for(const r of clinical.rf?.items||[])job(r.patient_name,"Έγκριση RF χωρίς σύνδεση με χειρουργείο","RF",
      ()=>nav.cases("rf",r.id),r.decision_date?"Έγκριση · "+dayLabel(r.decision_date):"Χωρίς ημερομηνία","wait");
    flags.sort((a,b)=>Number(!!b.urgent)-Number(!!a.urgent)||Number(!!a.calm)-Number(!!b.calm)||(a.priority??3)-(b.priority??3));
    jobs.sort((a,b)=>(a.priority??3)-(b.priority??3)||(a.due||"").localeCompare(b.due||""));
    return {flags,jobs,buckets,deferred,undated:surgery?.undated};
  }
  const labels={today:"Σήμερα",active:"Ανοιχτές",previous:"Παλαιότερες κλήσεις",tomorrow:"Αύριο",late:"Εκπρόθεσμες προς έλεγχο",wait:"Λοιπές αναμονές",done:"Ολοκληρωμένα"};
  function showJobs(id){
    window.CockpitLayout?.set("dayWork",false);
    dialog.close();topic="";all=true;tab=id;draw();$("cd-jobs").scrollIntoView();
  }
  function unscheduled(){
    dialog.close();
    nav.cases("surgery");
    window.CockpitSurgeryQueue?.showUndated();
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
    const failedKeys=failed.slice();
    dock.replaceChildren();
    if(flags.length||failed.length){
      dock.append(el("summary","",flags.length+(flags.length===1?" επισήμανση":" επισημάνσεις")+" · "+flags.filter(x=>x.urgent).length+" κόκκινες",failed.length?" · Ελλιπής ενημέρωση":""));
      for(const x of flags)dock.append(button(x.text+(x.caller?.urgent&&cardColor(x.caller)?" · Προτεραιότητα γραμματείας":"")+" · "+(x.times||x.label),x.action,"cd-link"));
    }
    for(const [key,name] of [["surgeries","Χειρουργεία"],["tasks","Υποχρεώσεις"],["rf","RF"],["reports","Εκθέσεις"]]){
      if(clinical[key]==null)failedKeys.push(name);
    }
    const coverageCount=[calls&&!failed.includes("Αιτήματα"),calendar&&!failed.includes("Κρατήσεις"),
      clinical.surgeries,clinical.tasks?.actionsAvailable,clinical.rf&&!clinical.rf.partial,
      clinical.reports&&!clinical.reports.partial,window.CockpitDayMail?.()].filter(Boolean).length;
    sources.textContent="Πηγές "+coverageCount+"/7";
    const partial=clinical.rf?.partial || clinical.reports?.partial;
    if(clinical.tasks && !clinical.tasks.actionsAvailable)failedKeys.push("Ταυτοποίηση υποχρεώσεων");
    const total=failed.includes("Αιτήματα")?null:calls?.filter(r=>!r.handled).length;
    attention.append(el("div","cd-between cd-head",heading("flag","Χρειάζονται προσοχή",pill(flags.length)),
      link("Αιτήματα"+(total!=null?" · "+total:"")+" →",requests)));
    if(failedKeys.length)attention.append(el("p","cd-warning","Δεν επιβεβαιώθηκαν · "+failedKeys.join(", ")+". Τυχόν παλιότερα στοιχεία παραμένουν προς έλεγχο."));
    if(calls?.some(r=>r.handled===null))attention.append(el("p","cd-hint","Οι εγγραφές περιλαμβάνουν αιτήματα για ταυτοποίηση."));
    if(!loaded)attention.append(el("p","cd-hint","Έλεγχος αιτημάτων και κρατήσεων…"));
    else if(!flags.length)attention.append(el("p","cd-hint","Δεν υπάρχουν επισημάνσεις στις διαθέσιμες πηγές."));
    const limit=expanded?flags.length:8;
    const extraUrgent=flags.slice(limit).filter(x=>x.urgent).length;
    for(const x of flags.slice(0,limit)){
      const tools=el("div","cd-actions",button(x.label,x.action));
      if(x.caller){
        const tool=requestTool(x.caller);
        if(tool)tools.prepend(tool);
        const phone=dial(x.caller);
        if(phone){
          phone.className="cd-btn";
          tools.prepend(phone);
        }
      }
      const body=el("div","cd-summary",el("h3","",x.text,x.times?el("small","",x.times):null));
      if(x.caller){
        const elapsed=el("small","day-elapsed");
        elapsed.dataset.logged=x.caller.logged_at;
        body.append(elapsed);
        const retryAt=retries.get(x.caller.todo_id)?.date;
        if(retryAt){
          const countdown=el("small","day-elapsed");
          countdown.dataset.retryTime=retryAt;
          body.append(countdown);
        }
      }
      const summary=x.originalHint??x.hint;
      if(x.caller?.urgent&&cardColor(x.caller))body.append(el("div","cd-source-note","Ένδειξη γραμματείας · προτεραιότητα"));
      const hint=el("p","",el("strong","",x.name||"Άγνωστος καλών")," · "+summary);
      if(x.phone&&summary.length>100){
        const detail=el("details","cd-call",el("summary","",el("strong","",x.name||"Άγνωστος καλών")," · ",summary.slice(0,95)+"…"),hint);
        body.append(detail);
      }else body.append(hint);
      if(x.slots){body.append(slots(x.slots));tools.append(button("Επανέλεγχος",refresh,"cd-link"));}
      if(x.urgent)body.classList.add("cd-urgent");
      attention.append(el("article","cd-flag"+(x.calm?" desk-calm":""),el("span","cd-signal",icon(x.glyph||(x.phone?"phone":"calendar"))),body,tools));
    }
    if(flags.length>limit||expanded&&flags.length>8)attention.append(button(expanded?"Λιγότερα":"Άλλες "+(flags.length-limit)+" · με ένδειξη επείγοντος "+extraUrgent,()=>{expanded=!expanded;draw();},"cd-link cd-expand"));
    attention.append(el("div","desk-coverage",window.CockpitDayMail?.()?
      "Email · έως 4 μη αναγνωσμένα κλινικά ή αταξινόμητα προς έλεγχο.":"Η σύνοψη email δεν επιβεβαιώθηκε.",
      button("Όλα τα email →",()=>window.CockpitOpenIcloudMail(),"cd-link")));
    const panel=el("section","cd-panel");panel.id="cd-jobs";
    panel.append(el("div","cd-between cd-head",heading("tasks","Κλήσεις και υποχρεώσεις"),button(all?"Σύνοψη":"Προβολή όλων →",()=>{all=!all;draw();},"cd-link")));
    const select=el("select");select.setAttribute("aria-label","Θέμα εργασιών");
    select.append(new Option("Όλα τα θέματα",""));
    const options=new Set(jobs.flatMap(x=>x.types||[x.kind]));
    if(topic)options.add(topic);
    for(const value of [...options].sort((a,b)=>a.localeCompare(b,"el")))select.append(new Option(value,value));
    select.value=topic;select.onchange=()=>{topic=select.value;all=false;draw();};
    const filters=el("div","cd-filters");
    const secondary=el("details","day-filters",el("summary","","Φίλτρα"));
    const selected=jobs.filter(j=>!topic||(j.types||[j.kind]).includes(topic));
    for(const [id,label] of Object.entries(labels)){
      if(id==="late"||(["wait","previous"].includes(id)&&tab!==id&&!selected.some(j=>j.status===id)))continue;
      const toggle=button(label+" "+selected.filter(j=>id==="active"?j.status!=="done":j.status===id).length,()=>{tab=id;all=false;draw();},"cd-tab");
      toggle.setAttribute("aria-pressed",String(tab===id));(["today","active","done"].includes(id)?filters:secondary).append(toggle);
    }
    secondary.append(select);filters.append(secondary);panel.firstElementChild.append(filters);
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
      }else row.append(icon("right"));
      const text=el("span","",el("strong","",j.name||"Άγνωστος καλών"),el("span","cd-description",j.text),el("small","",j.kind));
      const action=button(text,j.action,"cd-workopen");
      action.append(el("span",j.late?"cd-tag cd-late":"cd-tag",j.date),icon("right"));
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
    if(!list.length)panel.append(el("p","cd-hint","Δεν εμφανίζονται εργασίες με αυτή την επιλογή."));
    if(!all && list.length>5)panel.append(button(list.length===6?"Άλλη 1 εργασία":"Άλλες "+(list.length-5)+" εργασίες",()=>{all=true;draw();},"cd-link cd-expand"));
    footer.before(more);
    footer.parentElement.querySelectorAll(".day-bottom,.day-more .cd-follow").forEach(node=>node.remove());
    const overdue=jobs.filter(j=>j.status==="late").length;
    const undated=clinical.surgeries?.undated;
    {
      const links=el("div","cd-follow");
      links.setAttribute("aria-label","Άλλες εκκρεμότητες");
      links.append(button(el("span","","Χειρουργεία · Προς προγραμματισμό ",pill(undated??"—")),undated?unscheduled:()=>nav.cases("surgery"),"cd-link cd-unscheduled"));
      if(overdue)links.append(button(el("span","",labels.late+" ",pill(overdue)),()=>showJobs("late"),"cd-link cd-overdue"));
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
    if(partial)panel.append(el("p","cd-hint cd-warning","Μερική κάλυψη · Δες τις πηγές για λεπτομέρειες."));
    if(tab==="done")panel.append(el("p","cd-hint","Διεκπεραιωμένα αιτήματα και έλεγχοι κρατήσεων της διαθέσιμης περιόδου."));
    const old=document.activeElement,focus=root.contains(old)?old.getAttribute("aria-label")||old.textContent:null;
    const layout=window.CockpitLayout;
    layout?.panel(attention,"dayDecisions","αποφάσεων",flags.some(x=>x.urgent)?"Ένδειξη επείγοντος":"");
    const counts=[labels.late+" · "+selected.filter(j=>j.status==="late").length,
      "Ανοιχτές προς ενέργεια · "+selected.filter(j=>j.status==="today").length];
    layout?.panel(panel,"dayWork","εργασιών",counts.join("  /  "));
    if(!flags.length&&loaded&&!failedKeys.length&&!partial&&window.CockpitDayMail?.()&&!calls?.some(r=>r.handled===null))attention.hidden=true;
    root.replaceChildren(attention,panel);elapsedTimes();
    if(focus)Array.from(root.querySelectorAll("button,input,select")).find(x=>(x.getAttribute("aria-label")||x.textContent)===focus)?.focus({preventScroll:true});
    last.replaceChildren(loading?"Επανέλεγχος…":loaded?"Έλεγχος αιτημάτων · "+time.format(loaded):"",
      button("Επανέλεγχος",()=>{refresh();window.CockpitHomeAttention.refresh();$("homeAgendaRefresh").click();},"cd-link"));
    clearTimeout(dueTimer);
    const next=Math.min(...[...retries.values()].map(x=>x.date).filter(t=>t>Date.now()));
    if(Number.isFinite(next))dueTimer=setTimeout(()=>{draw();refresh();},next-Date.now()+10);
  }
})();
