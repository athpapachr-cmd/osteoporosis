/* Standalone Clinical Obligations view: read projection from existing
 * /clinical/clinical-updates, explicit clinician metadata Save and reversible
 * delete/undo delegated to the SAME protected Pending clinical owner.
 * No new task registry, email intake or automatic clinical actions.
 */
(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const view = $("doctorObligationsView");
  if (!view) return;
  const dialog=$("doctorObligationDialog");
  const feedback=$("doctorObligationsFeedback");

  const state = { active: false, generation: 0, controller: null, rows: [],
    scope: "real", grouping: "patient", openPending: null, undo: null,
    modalOpener: null, modalBusy: false, focusPending: null, pendingAvailable:true, assignmentsAvailable:true };
  const statuses = {
    open: "Ανοικτή", awaiting_patient: "Αναμένεται από ασθενή",
    awaiting_result: "Αναμένεται αποτέλεσμα"
  };
  const categories = {
    test: "Εξετάσεις", result: "Αποτελέσματα", investigation: "Εξετάσεις",
    document: "Έγγραφα", follow_up: "Επανεξέταση", referral: "Παραπομπή",
    other: "Λοιπές", appointment:"Ραντεβού", surgery:"Χειρουργεία", message:"Μηνύματα",
    medication:"Φάρμακα", unclassified:"Χωρίς κατηγορία"
  };
  const categoryOrder = ["test", "investigation", "result", "document",
    "follow_up", "referral", "appointment", "surgery", "message", "medication", "other", "unclassified"];
  const dateGroups = [
    ["overdue", "Εκπρόθεσμες"], ["today", "Για σήμερα"],
    ["future", "Μελλοντικές"], ["undated", "Χωρίς προθεσμία"]
  ];
  const fold = v => String(v || "").normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "").toLocaleLowerCase("el").trim();
  const iso = v => typeof v === "string" && /^\d{4}-\d{2}-\d{2}$/.test(v) ? v : null;
  const dateText = v => iso(v) ? v.slice(8,10) + "/" + v.slice(5,7) + "/" + v.slice(0,4) : "χωρίς προθεσμία";
  const localeName = (a,b) => String(a||"").localeCompare(String(b||""),"el");
  function cyprusToday() {
    const p = Object.fromEntries(new Intl.DateTimeFormat("en-GB", {
      timeZone:"Asia/Nicosia",year:"numeric",month:"2-digit",day:"2-digit"
    }).formatToParts(new Date()).filter(p => p.type !== "literal")
      .map(p => [p.type, p.value]));
    return p.year + "-" + p.month + "-" + p.day;
  }
  function dateClass(item,today) {
    const due = iso(item.review_date);
    if (!due) return "undated";
    if (due < today) return "overdue";
    return due === today ? "today" : "future";
  }
  function categoryKey(item) { return item.item_type==="investigation" ? "test" : (item.item_type||"other"); }
  function label(item) { return categories[categoryKey(item)] || categories.other; }
  function validItem(row,history=false) {
    return row && typeof row === "object" &&
      (row.source==="chart" ? typeof row.assignment_id==="string" && row.assignment_id : typeof row.pending_id === "string" && row.pending_id) &&
      typeof row.patient_id === "string" && row.patient_id &&
      typeof row.description === "string" &&
      typeof row.patient_name === "string" &&
      (history?row.status==="resolved":Object.prototype.hasOwnProperty.call(statuses,row.status));
  }
  function node(tag,cls,text) {
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(text!==undefined)n.textContent=String(text);
    return n;
  }
  function summary() {
    const today=cyprusToday(),complete=state.pendingAvailable&&state.assignmentsAvailable;
    $("doctorObligationsTotal").textContent=complete?String(state.rows.length):"—";
    $("doctorObligationsOverdue").textContent=complete?String(state.rows.filter(x=>dateClass(x,today)==="overdue").length):"—";
    $("doctorObligationsToday").textContent=complete?String(state.rows.filter(x=>dateClass(x,today)==="today").length):"—";
  }
  let topic="";
  const subjects=item=>{
    if(item.source==="chart")return [item.task_category?window.CockpitAssignments.categories[item.task_category]||"Μη διαθέσιμη κατηγορία":"Χωρίς κατηγορία"];
    const groups=window.CockpitDesk?.topics(item.description);
    return groups?.length?groups:[label(item)];
  };
  function rowsToShow(ignoreTopic=false){
    const q=fold($("doctorObligationsSearch").value);
    const status=$("doctorObligationsStatusFilter").value;
    const category=$("doctorObligationsTypeFilter").value;
    return state.rows.filter(item =>
      (ignoreTopic || !topic || subjects(item).includes(topic)) &&
      (!status || item.status===status) &&
      (!category || categoryKey(item)===category) &&
      (!q || fold(item.patient_name+" "+item.description+" "+label(item)+" "+(item.instructions||"")).includes(q)));
  }
  function groupRows(items){
    const mode=state.preparing?"patient":state.grouping,today=cyprusToday(),groups=new Map();
    for(const item of items){
      const category=categoryKey(item);
      const key=mode==="patient"?item.patient_id:
        mode==="category"?category:dateClass(item,today);
      if(!groups.has(key))groups.set(key,{key,heading:mode==="patient"?
        item.patient_name:mode==="category"?label(item):
        dateGroups.find(g=>g[0]===key)[1],items:[]});
      groups.get(key).items.push(item);
    }
    const result=[...groups.values()];
    const dateRank=k=>dateGroups.findIndex(x=>x[0]===k);
    result.sort((a,b)=>mode==="patient"?localeName(a.heading,b.heading):
      mode==="category"?categoryOrder.indexOf(a.key)-categoryOrder.indexOf(b.key):
      dateRank(a.key)-dateRank(b.key));
    result.forEach(g=>g.items.sort((a,b)=>String(a.review_date||"9999").localeCompare(String(b.review_date||"9999")) ||
      localeName(a.patient_name,b.patient_name) || String(a.pending_id||a.assignment_id).localeCompare(String(b.pending_id||b.assignment_id))));
    return result;
  }
  function makeButton(parent,title,fn,className){
    const b=node("button",className||"",title);b.type="button";
    b.addEventListener("click",fn);parent.append(b);return b;
  }
  function isWritable(item){
    return item?.source!=="chart" && item?.checkpoint_write_allowed===true &&
      Number.isInteger(item?.lifecycle?.revision)&&item.lifecycle.revision>=0 &&
      ["open","awaiting_patient","awaiting_result"].includes(item.status);
  }
  const buckets=[
    ["now","Για ενέργεια","Προθεσμίες και νέα στοιχεία"],
    ["wait","Σε αναμονή","Αναμονή αποτελέσματος ή ασθενούς"],
    ["visit","Στην επίσκεψη","Για την επόμενη επίσκεψη"],
    ["none","Χωρίς προθεσμία","Χωρίς προθεσμία"],
    ["later","Προσεχείς","Επόμενες προθεσμίες"],
    ["all","Όλες","Όλες οι ενεργές υποχρεώσεις"],
    ["done","Ολοκληρωμένες","Ολοκληρωμένες υποχρεώσεις"]
  ];
  function classify(item,today){
    const {mode,reminder}=item.lifecycle?.worklist||{};
    const due=iso(item.review_date);
    if(item.status==="resolved")return {key:"done",rank:9,date:null,reason:"Ολοκληρώθηκε"};
    if(item.source==="chart"&&item.task_priority==="high")return {key:"now",rank:1,date:due,reason:"Αυξημένη προτεραιότητα"};
    if(mode==="information" || mode==="attention")
      return {key:"now",rank:2,date:due,flag:true,reason:mode==="information"?"Νέο στοιχείο":"Για έλεγχο"};
    // Explicit choices apply only until a newer clinical event supersedes them.
    if(mode==="next_visit")return {key:"visit",rank:5,date:null,reason:"Στην επίσκεψη"};
    if(mode==="waiting")return {key:"wait",rank:6,date:due,reason:"Σε αναμονή"};
    if(!mode&&item.responsible_role==="secretary"&&item.lifecycle?.assignment?.task_priority==="high")
      return {key:"now",rank:1,date:due,reason:"Αυξημένη προτεραιότητα"};
    const reminderDate=iso(reminder);
    const alarm=mode==="visit" && reminderDate;
    const date=mode==="review"?reminderDate:alarm&&(!due||alarm<due)?alarm:due;
    if(!alarm && mode!=="review"){
      if(item.checkpoints?.confirmed_keys?.includes("received")&&!item.checkpoints.completed)
        return {key:"now",rank:2,date,flag:true,reason:"Παραλήφθηκε"};
      if(item.status==="awaiting_patient"||item.status==="awaiting_result")
        return {key:"wait",rank:6,date,reason:item.status==="awaiting_result"?"Αποτέλεσμα":"Από ασθενή"};
    }
    if(date&&date<=today)return {key:"now",date,rank:date<today?0:1,flag:!!alarm,
      reason:alarm?"Υπενθύμιση":date<today?"Εκπρόθεσμη":"Σήμερα"};
    if(alarm)return {key:"visit",rank:5,date,reason:"Στην επίσκεψη"};
    return date?{key:"later",rank:7,date,reason:"Προσεχής"}:{key:"none",rank:8,date:null,reason:"Χωρίς προθεσμία"};
  }
  async function collect(read){
    const items=[],seen=new Set();
    let after="";
    do{
      const data=await read("&worklist=true"+(after?"&after="+encodeURIComponent(after):""));
      if(!Array.isArray(data?.items)||data.items.length>100)throw Error("Invalid page");
      for(const row of data.items){
        if(!row?.pending_id||seen.has(row.pending_id))throw Error("Invalid identity");
        seen.add(row.pending_id);items.push(row);
      }
      after=data.next_after;
      if(after!=null && (!after||typeof after!=="string"||after!==data.items.at(-1)?.pending_id))
        throw Error("Invalid continuation");
    }while(after);
    return {items};
  }
  function routeLabel(choice){
    if(!choice)return "";
    const text={next_visit:"Στην επόμενη επίσκεψη",visit:"Στην επίσκεψη · Υπενθύμιση "+dateText(choice.reminder),
      review:"Επανέλεγχος "+dateText(choice.reminder),waiting:"Σε αναμονή",information:"Νέο στοιχείο προς έλεγχο",attention:"Προσοχή"};
    return (choice.not_performed?"Ελέγχθηκε · δεν πραγματοποιήθηκε · ":"")+(text[choice.mode]||"");
  }
  window.CockpitWorklist={classify,collect,routeLabel};
  const pageSize=5;
  function resetList(){
    Object.assign(state,{bucket:"all",page:0,expanded:new Set(),preparing:null,slots:new Map(),
      agendaNote:"",more:new Set(),saving:false});
    $("wlOptions").open=false;
    $("wlSort").value="priority";
    for(const id of ["wlBuckets","wlRail","wlPages"])$(id).replaceChildren();
  }
  function filterChanged(){
    state.page=0;state.preparing=null;state.expanded.clear();render();
  }
  function renderBuckets(items,today){
    const bar=$("wlBuckets");bar.replaceChildren();
    for(const [key,title] of buckets){
      const count=key==="all"?items.length:items.filter(i=>classify(i,today).key===key).length;
      if(key==="done"&&window.CockpitSynthetic===true)continue;
      const button=makeButton(bar,title,()=>{
        if((key==="done")!==(state.bucket==="done")){
          $("doctorObligationsStatusFilter").value="";
          resetFeedback();load(false,key);
        }else{state.bucket=key;filterChanged();}
      });
      button.dataset.bucket=key;
      button.setAttribute("aria-pressed",String(key===state.bucket&&!state.preparing));
      if((key==="done")===(state.bucket==="done"))button.append(node("strong","",state.pendingAvailable&&state.assignmentsAvailable?count:"—"));
    }
  }
  function priority(a,b,today){
    const x=classify(a,today),y=classify(b,today);
    return x.rank-y.rank||(x.date||"9999").localeCompare(y.date||"9999")||
      (a.source_date||"9999").localeCompare(b.source_date||"9999");
  }
  function patientGroups(items,today){
    const groups=groupRows(items),sort=$("wlSort").value;
    for(const g of groups){
      g.items.sort((a,b)=>priority(a,b,today));
      const dates=g.items.map(i=>iso(i.source_date)).filter(Boolean).sort();
      g.visit=sort==="new"?dates.at(-1):dates[0];
      g.due=g.items.map(i=>classify(i,today).date).filter(Boolean).sort()[0];
    }
    const compare=(a,b)=>{
      if(sort==="name")return localeName(a.heading,b.heading);
      if(sort==="due")return (a.due||"9999").localeCompare(b.due||"9999");
      if(sort==="old")return (a.visit||"9999").localeCompare(b.visit||"9999");
      if(sort==="new")return (b.visit||"").localeCompare(a.visit||"");
      return priority(a.items[0],b.items[0],today);
    };
    return groups.sort((a,b)=>compare(a,b)||localeName(a.heading,b.heading));
  }
  function showPatients(root,items,today){
    const groups=patientGroups(items,today),pages=$("wlPages");
    const preparing=state.preparing;
    if(preparing){
      makeButton(root,"← Επιστροφή στη λίστα",()=>{state.preparing=null;render();},"wl-link");
      const first=items[0];
      if(first)makeButton(root,"Άνοιγμα στον φάκελο",()=>openOriginal(first),"wl-link");
    }
    const last=Math.max(0,Math.ceil(groups.length/pageSize)-1);
    state.page=Math.min(state.page,last);
    const start=preparing?0:state.page*pageSize;
    for(const {key,heading,items:tasks} of groups.slice(start,start+pageSize)){
      const item=tasks[0],status=classify(item,today);
      const section=node("section","doctor-obligation-group wl-patient");
      const head=node("button","wl-head");head.type="button";
      const identity=node("span"),text=node("span","",item.description),when=node("span");
      identity.className="cx-person";
      const avatar=node("span","cx-initials",heading.trim().split(/\s+/).slice(0,2).map(x=>x[0]).join("").toLocaleUpperCase("el"));
      avatar.setAttribute("aria-hidden","true");
      identity.append(avatar,node("strong","",heading));
      const subject=node("small","",subjects(item).join(" · ")+
        (iso(item.source_date)?" · "+dateText(item.source_date):""));
      text.append(subject);
      const extra=state.rows.filter(i=>i.patient_id===key).length-tasks.length;
      if(tasks.length>1)text.append(node("small","","+"+(tasks.length-1)+" ακόμη σε αυτή την προβολή"));
      if(extra)text.append(node("small","","Επιπλέον στον φάκελο · "+extra));
      when.append(node("b",status.rank===0?"wl-red":status.key==="now"?"wl-amber":"",status.reason),
        node("small","",status.date?dateText(status.date):""));
      const details=node("div","wl-detail"),arrow=node("span","wl-arrow");
      head.append(identity,text,when,arrow);
      function toggle(open){
        head.setAttribute("aria-expanded",String(open));arrow.textContent=open?"Σύμπτυξη ⌃":"Άνοιγμα ›";
        details.hidden=!open;details.replaceChildren();
        if(open){
          for(const task of tasks)details.append(rowFor(task));
          if(extra&&state.bucket!=="done")makeButton(details,"Όλες οι υποχρεώσεις ασθενούς",()=>prepare(key),"wl-link");
        }
      }
      toggle(preparing===key||state.expanded.has(key));
      head.onclick=()=>{
        if(details.hidden)state.expanded.add(key);else state.expanded.delete(key);
        toggle(details.hidden);
      };
      section.append(head,details);
      root.append(section);
    }
    if(preparing)return;
    const move=step=>{state.page+=step;render();$("wlBuckets").scrollIntoView({block:"center"});};
    if(start)makeButton(pages,"‹ Προηγούμενοι",()=>move(-1),"wl-link");
    pages.append(node("small","",(start+1)+"–"+Math.min(groups.length,start+pageSize)+" από "+groups.length+" ασθενείς"));
    if(state.page<last)makeButton(pages,$("wlSort").value==="new"?"Παλαιότερες επισκέψεις ›":"Επόμενοι ›",()=>move(1),"wl-link");
    if($("wlSort").value!=="new")makeButton(pages,"Παλαιότερες επισκέψεις",()=>{
      $("wlSort").value="old";filterChanged();
    },"wl-link");
  }
  function prepare(id){
    state.preparing=id;render();$("doctorObligationsShown").scrollIntoView({block:"center"});
  }
  function renderRail(){
    const rail=$("wlRail");rail.replaceChildren();
    if(state.scope!=="real"||window.CockpitSynthetic===true||state.bucket==="done")return;
    const waiting=new Map(),booked=new Map(),today=cyprusToday();
    for(const i of state.rows){
      const id=i.patient_id,slots=state.slots.get(id);
      if(!slots&&classify(i,today).key!=="visit")continue;
      const map=slots?booked:waiting;
      if(!map.has(id))map.set(id,{id,name:i.patient_name,slots,items:[]});
      map.get(id).items.push(i);
    }
    function panel(title,subtitle,map,upcoming){
      const box=node("section");box.append(node("h3","",title),node("p","",subtitle));
      const rows=Array.from(map.values());
      for(const g of rows){
        g.items.sort((a,b)=>priority(a,b,today));
        g.order=upcoming?g.slots[0].date+g.slots[0].time:classify(g.items[0],today).date;
      }
      rows.sort((a,b)=>String(a.order).localeCompare(String(b.order)));
      for(const g of rows.slice(0,state.more.has(title)?rows.length:3)){
        const line=node("div");
        line.append(node("strong","",g.name),node("small","",upcoming?
          g.slots.map(s=>(s.date===today?"Σήμερα":"Αύριο")+" · "+s.time).join(" / "):
          routeLabel(g.items[0].lifecycle.worklist)),
          node("small","",g.items.length+" "+(g.items.length===1?"σημείο":"σημεία")+" · "+subjects(g.items[0]).join(" · ")));
        makeButton(line,upcoming?"Προετοιμασία ›":"Δες την υποχρέωση ›",()=>prepare(g.id),"wl-link");
        box.append(line);
      }
      if(rows.length>3)makeButton(box,state.more.has(title)?"Λιγότερα":"Περισσότερα ("+(rows.length-3)+")",()=>{
        if(state.more.has(title))state.more.delete(title);else state.more.add(title);renderRail();
      },"wl-link");
      rail.append(box);
    }
    if(booked.size||state.agendaNote)panel("Στις επόμενες επισκέψεις",
      state.agendaNote||"Σήμερα και αύριο · επιβεβαιωμένες συνδέσεις με φάκελο.",booked,true);
    if(waiting.size)panel(state.agendaNote?"Υπενθυμίσεις επίσκεψης":"Χωρίς σύνδεση σήμερα ή αύριο",
      "Τα σημεία παραμένουν ανοικτά μέχρι τον έλεγχό σου.",waiting,false);
  }
  async function agenda(ticket,signal){
    const today=cyprusToday(),tomorrow=nextDay(today);
    const days=await Promise.allSettled([today,tomorrow].map(async day=>{
      const response=await fetch("/clinical/patients-v2/agenda"+(day===today?"":"?tomorrow=true"),
        {credentials:"same-origin",cache:"no-store",signal});
      if(!response.ok)throw Error("Unavailable");
      const body=await response.json();
      if(body?.day!==day||!Array.isArray(body.slots))throw Error("Invalid day");
      return body.slots.filter(s=>s.patient&&!s.ambiguous&&s.date===day&&/^\d\d:\d\d$/.test(s.time));
    }));
    if(!state.active||state.generation!==ticket||view.hidden)return;
    const missing=[];
    days.forEach((result,k)=>{
      if(result.status!=="fulfilled"){missing.push(k?"αύριο":"σήμερα");return;}
      for(const {patient,date,time} of result.value){
        if(!state.rows.some(i=>i.patient_id===patient))continue;
        if(!state.slots.has(patient))state.slots.set(patient,[]);
        state.slots.get(patient).push({date,time});
      }
    });
    state.agendaNote=missing.length?"Μη διαθέσιμο πρόγραμμα για "+missing.join(" και ")+".":"";
    renderRail();
  }
  function nextDay(day){
    return new Date(Date.parse(day)+86400000).toISOString().slice(0,10);
  }
  async function routeTask(item,mode,reminder=null,undo=false,checked=false){
    if(state.saving||!state.active||!isWritable(item))return;
    if(dialog.open){
      if(state.modalBusy)return;
      closeDialog();
    }
    const ticket=state.generation;
    state.saving=true;
    setFeedback("Αποθήκευση επιλογής…");
    try{
      const data=await postTask(item,"/worklist",{mode,reminder,...(checked?{not_performed:true}:{}),
        expected_revision:item.lifecycle.revision,idempotency_key:crypto.randomUUID()});
      if(!state.active||ticket!==state.generation)return;
      if(data?.lifecycle?.revision!==item.lifecycle.revision+1)throw Error("Verify routing");
      const saved={...item,lifecycle:data.lifecycle};
      const next=classify(saved,cyprusToday()).key;
      setFeedback(item.patient_name+" · "+(checked?"Ελέγχθηκε · δεν πραγματοποιήθηκε · ":"")+buckets.find(b=>b[0]===next)[1]+
        (reminder?" · Υπενθύμιση "+dateText(reminder):"")+". Η υποχρέωση παραμένει ανοικτή.");
      if(!undo)makeButton(feedback,"Αναίρεση",()=>routeTask(saved,"undo",null,true),"wl-link");
      state.saving=false;
      window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
    }catch(error){
      if(ticket!==state.generation||!state.active)return;
      state.saving=false;
      setFeedback(writeErrorText(error));
      load(true);
    }
  }
  function routing(item){
    const tools=node("div","wl-actions"),old=item.lifecycle.worklist,today=cyprusToday();
    if(old)tools.append(node("strong","",routeLabel(old)));
    function plan(checked,initial){
      const form=node("form"),date=node("input"),choice=node("select");
      choice.setAttribute("aria-label","Πότε να επανέλθει;");
      for(const [key,text] of [["next_visit","Στην επόμενη επίσκεψη"],["review","Ημερομηνία επανελέγχου"],["waiting","Σε αναμονή για νέο στοιχείο"]])
        choice.append(new Option(text,key));
      choice.value=initial;
      const slot=state.slots.get(item.patient_id)?.find(s=>s.date>today);
      date.type="date";date.min=today;date.value=old?.reminder>=today?old.reminder:slot?.date||"";
      date.setAttribute("aria-label","Ημερομηνία επανελέγχου");
      const sync=()=>{date.required=choice.value==="review";date.hidden=!date.required;};
      choice.onchange=sync;sync();
      form.append(node("strong","",checked?"Επιβεβαιώνω ότι δεν πραγματοποιήθηκε":"Πότε να επανέλθει;"),choice,date,
        node("small","","Η υποχρέωση μένει ανοικτή. Η επιλογή υπερισχύει της αρχικής προθεσμίας χωρίς να την αλλάξει."));
      const save=node("button","","Αποθήκευση");save.type="submit";form.append(save);
      makeButton(form,"Άκυρο",()=>tools.replaceWith(routing(item)));
      form.onsubmit=e=>{e.preventDefault();routeTask(item,choice.value,date.required?date.value:null,false,checked);};
      tools.replaceChildren(form);choice.focus();
    }
    makeButton(tools,"Ελέγχθηκε · δεν πραγματοποιήθηκε",()=>plan(true,"next_visit"));
    makeButton(tools,"Στην επίσκεψη",()=>plan(false,"next_visit"));
    makeButton(tools,"Ορισμός ημερομηνίας",()=>plan(false,"review"));
    makeButton(tools,"Σε αναμονή",()=>plan(false,"waiting"));
    makeButton(tools,"Δική μου ενέργεια σήμερα",()=>routeTask(item,"review",today));
    if(old?.mode!=="attention")makeButton(tools,"Στην Προσοχή",()=>routeTask(item,"attention"));
    if(old)makeButton(tools,"Αρχική ταξινόμηση",()=>routeTask(item,"default"));
    return tools;
  }
  function rowFor(item){
    const entry=node("div","doctor-obligation-entry");
    const row=node("button","doctor-obligation-row");
    row.type="button";
    if(item.source==="chart")row.dataset.assignmentId=item.assignment_id;
    else row.dataset.pendingId=item.pending_id;
    row.setAttribute("aria-label","Άνοιγμα υποχρέωσης "+item.description+" · "+item.patient_name);
    const primary=node("span","doctor-obligation-main");
    primary.append(node("strong","",item.description));
    if(state.grouping!=="patient")
      primary.append(node("span","doctor-obligation-patient",item.patient_name));
    const secondary=node("span","doctor-obligation-meta");
    secondary.append(node("span","desk-tag",subjects(item).join(" · ")),node("span","",label(item)+" · "+(statuses[item.status]||"Ολοκληρωμένη")));
    if(item.source==="chart"){
      secondary.append(node("span","",window.CockpitAssignments.metadata(item)+" · Τοπική ανάθεση"));
      if(item.instructions)primary.append(node("small","desk-next","Οδηγίες · "+item.instructions));
    }
    if(item.source!=="chart"&&item.responsible_role==="secretary"){
      const assignment=item.lifecycle?.assignment||{};
      secondary.append(node("span","",item.checkpoint_storage_ready===false?"Στοιχεία ανάθεσης μη διαθέσιμα":window.CockpitAssignments.metadata(assignment)));
      if(assignment.instructions)primary.append(node("small","desk-next","Οδηγίες · "+assignment.instructions));
    }
    if(iso(item.source_date))secondary.append(node("span","","Επίσκεψη "+dateText(item.source_date)));
    if(item.checkpoints?.next_checkpoint?.question)
      primary.append(node("small","desk-next",item.checkpoints.next_checkpoint.question));
    const mail=Array.isArray(item.mail_followthrough)?
      item.mail_followthrough.find(m=>m&&typeof m.item_id==="string"&&
        /^[1-9][0-9]{0,18}-[1-9][0-9]{0,18}$/.test(m.item_id)):null;
    if(mail){
      const progress=mail.source_valid===false?"Η πηγή άλλαξε — επανέλεγχος":
        mail.callback_complete?"Ο κύκλος email/επικοινωνίας καταγράφηκε":
        mail.contact_status==="notified"?"Ενημερώθηκε · εκκρεμεί επικοινωνία":
        mail.contact_status==="attempted"?"Έγινε προσπάθεια επικοινωνίας":
        mail.review_status==="reviewed_notify"?"Εξετάστηκε · χρειάζεται ενημέρωση":
        mail.review_status==="reviewed_no_contact"?"Εξετάστηκε · χωρίς ενημέρωση":
        "Συνδέθηκε email με αυτή την εκκρεμότητα";
      secondary.append(node("span","doctor-obligation-mail-progress","iCloud · "+progress));
    }
    if(iso(item.review_date)){
      secondary.append(node("span","doctor-obligation-date","Προθεσμία: "+dateText(item.review_date)));
      const group=dateClass(item,cyprusToday());
      if(classify(item,cyprusToday()).rank<=1&&!item.lifecycle?.worklist&&(group==="overdue"||group==="today"))
        secondary.append(node("span","doctor-obligation-urgent",group==="overdue"?"Εκπρόθεσμη":"Για σήμερα"));
    } else secondary.append(node("span","doctor-obligation-no-date","Χωρίς προθεσμία"));
    primary.append(secondary);
    row.append(primary,node("span","doctor-obligation-chevron","›"));
    row.addEventListener("click",()=>{
      if(!state.active)return;
      // Historical #161 uses an isolated synthetic chart endpoint with no
      // normal metadata/lifecycle routes. It stays read-only in this view.
      if(item.source==="chart")openOriginal(item);
      else if(window.CockpitSynthetic===true){
        state.openPending?.(item.patient_id,item.pending_id);
      }else showTask(item,false,row);
    });
    entry.append(row);
    if(mail && window.CockpitSynthetic!==true){
      const mailButton=makeButton(entry,"Άνοιγμα συνδεδεμένου email",()=>{
        window.CockpitOpenIcloudMail?.(mail.item_id);
      },"doctor-obligation-mail");
      mailButton.setAttribute("aria-label","Άνοιγμα συνδεδεμένου email της υποχρέωσης");
    }
    if(window.CockpitSynthetic!==true && isWritable(item)){
      const edit=makeButton(entry,"✎ Επεξεργασία",()=>showTask(item,true,edit),
        "doctor-obligation-edit");
      edit.setAttribute("aria-label","Επεξεργασία κατηγορίας και προθεσμίας: "+item.description);
    }
    if(window.CockpitSynthetic!==true&&isWritable(item)){
      const wrap=node("div","wl-task");wrap.append(entry,routing(item));return wrap;
    }
    return entry;
  }
  function openOriginal(item){
    if(item.source==="chart")window.CockpitAssignments.open({source:"chart",id:item.assignment_id,patient_id:item.patient_id});
    else state.openPending?.(item.patient_id,item.pending_id);
  }
  function render() {
    if(!state.active)return;
    const root=$("doctorObligationsRows");
    root.replaceChildren();
    const today=cyprusToday(),options=$("deskTaskTypes"),choices=new Set(state.rows.flatMap(subjects));
    if(!choices.has(topic))topic="";
    options.replaceChildren(new Option("Όλα τα θέματα",""),...[...choices].sort(localeName).map(s=>new Option(s,s)));
    options.value=topic;
    $("wlPages").replaceChildren();
    const filtered=rowsToShow();
    renderBuckets(filtered,today);renderRail();
    if(state.preparing&&!state.rows.some(x=>x.patient_id===state.preparing))state.preparing=null;
    const visible=state.preparing?state.rows.filter(x=>x.patient_id===state.preparing):
      filtered.filter(x=>state.bucket==="all"||classify(x,today).key===state.bucket);
    const heading=state.preparing?"Προετοιμασία · όλες οι ενεργές υποχρεώσεις":buckets.find(b=>b[0]===state.bucket)[2];
    $("doctorObligationsShown").textContent=heading+" · "+visible.length+
      (state.pendingAvailable&&state.assignmentsAvailable?" από "+state.rows.length:" από τα διαθέσιμα · μερική εικόνα");
    $("wlSort").disabled=state.grouping!=="patient"||!!state.preparing;
    if(!visible.length){
      root.append(node("p","doctor-obligations-empty",state.rows.length?
        "Δεν υπάρχουν υποχρεώσεις με αυτά τα φίλτρα.":
        "Δεν υπάρχουν καταγεγραμμένες υποχρεώσεις στην τρέχουσα προβολή."));
      return;
    }
    if(state.grouping==="patient"||state.preparing)return showPatients(root,visible,today);
    for(const group of groupRows(visible)){
      const section=node("section","doctor-obligation-group");
      const heading=node("h3","",group.heading);
      const count=node("span","doctor-obligation-count",group.items.length);
      const bar=node("div","doctor-obligation-group-head");
      bar.append(heading,count);section.append(bar);
      const buckets=state.grouping==="category"?
        [
          {name:"Με προθεσμία",items:group.items.filter(i=>Boolean(iso(i.review_date)))},
          {name:"Χωρίς προθεσμία",items:group.items.filter(i=>!iso(i.review_date))}
        ] : [{name:null,items:group.items}];
      for(const bucket of buckets){
        if(!bucket.items.length)continue;
        const region=node("div","doctor-obligation-subgroup");
        if(bucket.name){
          const subhead=node("div","doctor-obligation-subhead");
          subhead.append(node("h4","",bucket.name),
            node("span","doctor-obligation-count",bucket.items.length));
          region.append(subhead);
        }
        for(const item of bucket.items)region.append(rowFor(item));
        section.append(region);
      }
      root.append(section);
    }
  }

  function closeDialog(){
    const opener=state.modalOpener;
    state.modalOpener=null;
    state.modalBusy=false;
    if(dialog.open)dialog.close();
    dialog.replaceChildren(); // patient identity and editable form never remain hidden
    if(opener?.isConnected&&!view.hidden)opener.focus({preventScroll:true});
  }
  function resetFeedback(){
    feedback.replaceChildren();
    state.undo=null;
  }
  function setFeedback(message,undo){
    feedback.replaceChildren();
    feedback.append(node("span","",message));
    state.undo=undo||null;
    if(!undo)return;
    makeButton(feedback,"Αναίρεση διαγραφής",undoLast,"doctor-obligation-undo");
  }
  function writeErrorText(err){
    if(err?.status===409)return "Η υποχρέωση άλλαξε σε άλλη συνεδρία. Έλεγξε ξανά την καταγεγραμμένη κατάσταση.";
    if(err?.status===401||err?.status===403)return "Για την ενέργεια χρειάζεται έγκυρη πρόσβαση γιατρού.";
    if(err?.status===503)return "Η αποθήκευση δεν είναι διαθέσιμη αυτή τη στιγμή. Ανανέωσε την κατάσταση.";
    if(err?.status===422)return "Έλεγξε την κατηγορία και την ημερομηνία.";
    return "Δεν επιβεβαιώθηκε η ενέργεια. Ανανέωσε την κατάσταση πριν επιχειρήσεις ξανά.";
  }
  async function postTask(item,suffix,body){
    // Capture the originating session/scope BEFORE the network call; a
    // successful key switch can supersede it without a logout event.
    const requestGeneration=state.generation,requestScope=state.scope;
    const url="/clinical/patient/"+encodeURIComponent(item.patient_id)+
      "/pending/"+encodeURIComponent(item.pending_id)+suffix;
    const response=await fetch(url,{
      method:"POST",credentials:"same-origin",cache:"no-store",
      headers:{"Content-Type":"application/json","Accept":"application/json"},
      body:JSON.stringify(body)
    });
    if(!response.ok){
      const error=new Error("Clinical task change refused");error.status=response.status;
      if(response.status===401 && state.active &&
          state.generation===requestGeneration && state.scope===requestScope){
        // Only a 401 from the CURRENT session may request sign-in. A late
        // response from a superseded Undo/Save/Delete must not log out the
        // newly authenticated clinician or close their protected view.
        window.dispatchEvent(new Event("clinical:unauthenticated"));
        window.dispatchEvent(new Event("clinical:request-login"));
      }
      throw error;
    }
    return response.json();
  }
  async function undoLast(){
    const u=state.undo;
    if(!state.active||!u)return;
    resetFeedback();
    feedback.append(node("span","","Επαναφορά υποχρέωσης…"));
    // The reply belongs only to the auth/scope generation that started Undo.
    // A successful principal switch can happen without logout.
    const ticket=state.generation,scope=state.scope;
    const current=()=>state.active&&state.generation===ticket&&state.scope===scope;
    // Existing reversible Pending lifecycle owner; no second task writer.
    try{
      await postTask(u,"/lifecycle",{
        action:"restore",expected_revision:u.revision,
        cancellation_event_id:u.eventId,idempotency_key:crypto.randomUUID()
      });
      if(!current())return;
      setFeedback("Η υποχρέωση επανήλθε.");
      window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
    }catch(err){
      if(!current())return;
      setFeedback(writeErrorText(err));
      load(true);
    }
  }
  function showTask(item,expandEditor=false,opener=null){
    if(!state.active||window.CockpitSynthetic===true)return;
    closeDialog();
    state.modalOpener=opener;
    const writeAllowed=isWritable(item);
    const header=node("div","doctor-obligation-dialog-heading");
    const identity=node("div","doctor-obligation-dialog-identity");
    identity.append(node("p","doctor-obligation-patient",item.patient_name));
    identity.append(node("h3","",item.description));
    const headActions=node("div","doctor-obligation-dialog-head-actions");
    makeButton(headActions,"×",()=>{if(!state.modalBusy)closeDialog();},
      "doctor-obligation-dialog-close")
      .setAttribute("aria-label","Κλείσιμο υποχρέωσης");
    header.append(identity,headActions);dialog.append(header);
    if(item.checkpoints?.steps?.length){
      const progress=node("div","desk-progress");
      for(const step of item.checkpoints.steps){
        progress.append(node("p","",step.state==="confirmed"?"✓ "+step.meaning:
          (step.state==="not_yet"?"Όχι ακόμη · ":"Προς έλεγχο · ")+step.question));
      }
      dialog.append(progress);
    }
    const details=node("div","doctor-obligation-dialog-context");
    details.append(node("span","",label(item)+" · "+(statuses[item.status]||"Ολοκληρωμένη")));
    details.append(node("span","",iso(item.review_date)?
      "Προθεσμία: "+dateText(item.review_date):"Χωρίς προθεσμία"));
    if(!writeAllowed&&item.lifecycle?.worklist)details.append(node("strong","",routeLabel(item.lifecycle.worklist)));
    for(const stamp of item.lifecycle?.not_performed_checks||[])
      details.append(node("small","",new Date(stamp).toLocaleString("el-GR",{timeZone:"Asia/Nicosia"})+" · Ελέγχθηκε · δεν πραγματοποιήθηκε"));
    dialog.append(details);
    if(item.responsible_role==="secretary"){
      const a=item.lifecycle?.assignment||{};
      details.append(node("span","",item.checkpoint_storage_ready===false?"Στοιχεία ανάθεσης μη διαθέσιμα":window.CockpitAssignments.metadata(a)));
      if(a.instructions)details.append(node("p","","Οδηγίες · "+a.instructions));
      if(writeAllowed){
        const editor=node("details","pending-metadata-editor");
        editor.append(node("summary","","Στοιχεία ανάθεσης στη γραμματεία"));
        const fields=node("div","pending-metadata-fields");
        const catLabel=node("label","","Κατηγορία ανάθεσης"),cat=node("select");
        cat.setAttribute("aria-label","Κατηγορία ανάθεσης");
        for(const [value,title] of [["","Χωρίς κατηγορία"],...Object.entries(window.CockpitAssignments.categories)]){
          const option=node("option","",title);option.value=value;cat.append(option);
        }
        cat.value=a.task_category||"";catLabel.append(cat);
        const priorityLabel=node("label","","Προτεραιότητα"),priority=node("select");
        priority.setAttribute("aria-label","Προτεραιότητα ανάθεσης");
        for(const [value,title] of [["","Χωρίς προτεραιότητα"],...Object.entries(window.CockpitAssignments.priorities)]){
          const option=node("option","",title);option.value=value;priority.append(option);
        }
        priority.value=a.task_priority||"";priorityLabel.append(priority);
        const instructionsLabel=node("label","","Οδηγίες"),instructions=node("textarea");
        instructions.setAttribute("aria-label","Οδηγίες ανάθεσης");instructions.maxLength=2000;instructions.value=a.instructions||"";instructionsLabel.append(instructions);
        fields.append(catLabel,priorityLabel,instructionsLabel);editor.append(fields);
        const saveArea=node("div","pending-metadata-actions"),message=node("p","doctor-obligation-dialog-status","");
        message.setAttribute("role","status");
        makeButton(saveArea,"Αποθήκευση ανάθεσης",async()=>{
          if(state.modalBusy)return;
          state.modalBusy=true;saveArea.querySelectorAll("button").forEach(b=>b.disabled=true);message.textContent="Αποθήκευση…";
          const userTurn=state.generation;
          try{
            await postTask(item,"/assignment-metadata",{task_category:cat.value||null,task_priority:priority.value||null,
              instructions:instructions.value||null,expected_revision:item.lifecycle.revision,idempotency_key:crypto.randomUUID()});
            if(!state.active||userTurn!==state.generation)return;
            closeDialog();setFeedback("Τα στοιχεία ανάθεσης αποθηκεύτηκαν.");
            window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
          }catch(err){
            if(!state.active||userTurn!==state.generation)return;
            state.modalBusy=false;message.textContent=writeErrorText(err);
            makeButton(saveArea,"Ανανέωση καταγεγραμμένης κατάστασης",()=>{closeDialog();load(true);});
          }
        },"doctor-obligation-save");
        editor.append(saveArea,message);dialog.append(editor);
      }
    }
    if(writeAllowed&&!expandEditor)dialog.append(routing(item));
    const actions=node("div","doctor-obligation-dialog-actions");
    const status=node("p","doctor-obligation-dialog-status","");
    status.setAttribute("role","status");
    if(writeAllowed){
      const editor=node("details","pending-metadata-editor");
      editor.open=Boolean(expandEditor);
      editor.append(node("summary","","Αλλαγή κατηγορίας / προθεσμίας"));
      const fields=node("div","pending-metadata-fields");
      const catLabel=node("label","","Κατηγορία");
      const cat=node("select");cat.setAttribute("aria-label","Κατηγορία υποχρέωσης");
      const opts=[
        ["test","Εξετάσεις"],["result","Αποτελέσματα"],
        ["document","Έγγραφα"],["follow_up","Επανεξέταση"],
        ["referral","Παραπομπή"],["other","Λοιπές"]
      ];
      const selected=categoryKey(item);
      if(!opts.some(v=>v[0]===selected)){
        const opt=node("option","","Άλλη υπάρχουσα κατηγορία");
        opt.value=item.item_type;cat.append(opt);
      }
      for(const [val,title]of opts){
        const opt=node("option","",title);opt.value=val;cat.append(opt);
      }
      cat.value=opts.some(v=>v[0]===selected)?selected:item.item_type;
      catLabel.append(cat);
      const dueLabel=node("label","","Προθεσμία");
      const due=node("input");due.type="date";due.value=iso(item.review_date)||"";
      due.setAttribute("aria-label","Προθεσμία υποχρέωσης");dueLabel.append(due);
      fields.append(catLabel,dueLabel);editor.append(fields);
      const suggested=!item.review_date&&typeof window.CockpitObligationDateSuggestion==="function"?
        window.CockpitObligationDateSuggestion(item.description,item.source_date):null;
      if(suggested){
        const suggestion=node("div","pending-metadata-suggestion");
        suggestion.append(node("small","",
          (suggested.approximate?"Ενδεικτική ημερομηνία (~15 ημέρες για μισό μήνα)":"Πρόταση από τίτλο")+
          " · από επίσκεψη "+dateText(suggested.sourceDate)));
        makeButton(suggestion,"Χρήση πρότασης · "+dateText(suggested.date),()=>{
          due.value=suggested.date;due.focus();
        },"doctor-obligation-suggestion");
        editor.append(suggestion);
      }
      editor.append(node("p","doctor-obligation-editor-help",
        "Η ημερομηνία δεν ολοκληρώνει την υποχρέωση. Το αρχικό κείμενο παραμένει αμετάβλητο."));
      const saveArea=node("div","pending-metadata-actions");
      makeButton(saveArea,"Αποθήκευση",async ()=>{
        if(state.modalBusy)return;
        const chosen=cat.value===selected?item.item_type:cat.value;
        const review_date=due.value||null;
        if(chosen===item.item_type&&review_date===(item.review_date||null)){
          status.textContent="Δεν υπάρχουν αλλαγές.";return;
        }
        if(!due.validity.valid||due.validity.badInput||
            (review_date&&!iso(review_date))){
          status.textContent="Επίλεξε έγκυρη ημερομηνία.";return;
        }
        state.modalBusy=true;saveArea.querySelectorAll("button").forEach(b=>b.disabled=true);
        status.textContent="Αποθήκευση…";
        const userTurn=state.generation;
        try{
          await postTask(item,"/metadata",{
            item_type:chosen,review_date,expected_revision:item.lifecycle.revision,
            idempotency_key:crypto.randomUUID()
          });
          if(!state.active||userTurn!==state.generation)return;
          closeDialog();
          setFeedback("Η κατηγορία / προθεσμία αποθηκεύτηκε.");
          window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
        }catch(err){
          if(!state.active||userTurn!==state.generation)return;
          state.modalBusy=false;
          status.textContent=writeErrorText(err);
          if(err?.status===422){
            saveArea.querySelectorAll("button").forEach(b=>b.disabled=false);
          }else{
            // A lost response may follow a committed metadata change. The
            // revision guard stops duplicate writes, but do not offer blind
            // resubmission with a new idempotency key.
            makeButton(actions,"Ανανέωση καταγεγραμμένης κατάστασης",()=>{
              closeDialog();load(true);
            },"doctor-obligation-refresh");
          }
        }
      },"doctor-obligation-save");
      makeButton(saveArea,"Χωρίς προθεσμία",()=>{due.value="";due.focus();});
      makeButton(saveArea,"Άκυρο",()=>{
        cat.value=opts.some(v=>v[0]===selected)?selected:item.item_type;
        due.value=iso(item.review_date)||"";
        editor.open=false;status.textContent="";
      });
      editor.append(saveArea);dialog.append(editor);
      const confirm=node("div","doctor-obligation-delete-confirmation");
      confirm.hidden=true;
      confirm.append(node("p","","Να διαγραφεί αυτή η υποχρέωση; Μπορείς να την επαναφέρεις."));
      const confirmActions=node("div","pending-metadata-actions");
      makeButton(confirmActions,"Διαγραφή",async()=>{
        if(state.modalBusy)return;
        state.modalBusy=true;
        confirmActions.querySelectorAll("button").forEach(b=>b.disabled=true);
        status.textContent="Διαγραφή…";
        const userTurn=state.generation;
        try{
          const data=await postTask(item,"/lifecycle",{
            action:"cancel",expected_revision:item.lifecycle.revision,
            idempotency_key:crypto.randomUUID()
          });
          if(!state.active||userTurn!==state.generation)return;
          closeDialog();
          const v=data?.lifecycle?.revision;
          const undo=typeof data?.event_id==="string" && Number.isInteger(v)?
            {patient_id:item.patient_id,pending_id:item.pending_id,
              eventId:data.event_id,revision:v}:null;
          setFeedback("Η υποχρέωση διαγράφηκε.",undo);
          window.dispatchEvent(new Event("cockpit:clinical-updates-changed"));
        }catch(err){
          if(!state.active||userTurn!==state.generation)return;
          state.modalBusy=false;
          status.textContent=writeErrorText(err);
          makeButton(actions,"Ανανέωση καταγεγραμμένης κατάστασης",()=>{
            closeDialog();load(true);
          },"doctor-obligation-refresh");
        }
      },"doctor-obligation-confirm-delete");
      makeButton(confirmActions,"Διατήρηση",()=>{confirm.hidden=true;status.textContent="";});
      confirm.append(confirmActions);
      makeButton(actions,"Διαγραφή",()=>{
        if(state.modalBusy)return;
        confirm.hidden=false;confirm.querySelector("button")?.focus();
      },"doctor-obligation-delete");
      dialog.append(confirm);
    }else{
      dialog.append(node("p","doctor-obligation-readonly",
        "Για αλλαγές απαιτείται ενεργή υποχρέωση και επιβεβαιωμένη πρόσβαση γιατρού."));
    }
    makeButton(actions,"Άνοιγμα στον φάκελο ασθενούς",()=>{
      if(state.modalBusy)return;
      closeDialog();
      state.openPending?.(item.patient_id,item.pending_id);
    },"doctor-obligation-open-chart");
    makeButton(actions,"Κλείσιμο",()=>{if(!state.modalBusy)closeDialog();});
    dialog.append(status,actions);
    dialog.showModal();
    // Keep item identifiers only while modal is visible; closing purges DOM.
    if(expandEditor)dialog.querySelector(".pending-metadata-editor select")?.focus();
    else dialog.querySelector(".doctor-obligation-dialog-close")?.focus();
  }
  dialog.addEventListener("click",e=>{
    if(e.target===dialog&&!state.modalBusy)closeDialog();
  });
  dialog.addEventListener("cancel",e=>{
    // ESC must synchronously purge patient identity and unsaved form values,
    // not leave them in a closed <dialog> subtree until the next navigation.
    e.preventDefault();
    if(!state.modalBusy)closeDialog();
  });

  function resetContents() {
    resetList();topic="";$("deskTaskTypes")?.replaceChildren();
    state.rows=[];state.loadedDay=null;state.pendingAvailable=true;state.assignmentsAvailable=true;
    $("doctorObligationsRows").replaceChildren();
    $("doctorObligationsState").textContent="";
    $("doctorObligationsShown").textContent="";
    for(const id of ["doctorObligationsTotal","doctorObligationsOverdue","doctorObligationsToday"])
      $(id).textContent="—";
  }
  function cancel() {
    state.generation++;
    if(state.controller)state.controller.abort();
    state.controller=null;
  }
  function close() {
    cancel();
    closeDialog();
    resetFeedback();
    state.active=false;
    state.openPending=null;
    state.focusPending=null;
    // Clearing result rows is insufficient: a typed patient name remains in
    // the hidden search field otherwise, including after clinician logout.
    $("doctorObligationsSearch").value="";
    $("doctorObligationsStatusFilter").value="";
    $("doctorObligationsTypeFilter").value="";
    resetContents();
  }
  async function load(preserveRows=false,bucket=null) {
    cancel();
    const ticket=state.generation;
    const controller=new AbortController();
    state.controller=controller;
    if(!preserveRows)resetContents();
    if(buckets.some(([k])=>k===bucket))state.bucket=bucket;
    const history=state.bucket==="done";
    $("doctorObligationsState").textContent="Φόρτωση προστατευμένων υποχρεώσεων…";
    $("doctorObligationsScope").textContent=state.scope==="real"?
      "Προβολή δοκιμαστικού ασθενούς":"Επιστροφή σε πραγματικούς φακέλους";
    try {
      // The existing #161 sandbox has its own strictly synthetic clinical base;
      // normal Cockpit always uses the actual protected /clinical owner.
      const base=window.CockpitSynthetic===true && window.CockpitClinicalBase==="/clinical/synthetic-161"
        ? window.CockpitClinicalBase : "/clinical";
      const read=async suffix=>{
        const response=await fetch(base+"/clinical-updates?scope="+encodeURIComponent(state.scope)+(history?"&resolved_only=true":"&active_only=true")+suffix,{
          credentials:"same-origin",cache:"no-store",signal:controller.signal,headers:{"Accept":"application/json"}});
        if(!response.ok)throw Object.assign(Error("Request failed"),{status:response.status});
        return response.json();
      };
      const includeAssignments=base==="/clinical"&&state.scope==="real"&&window.CockpitSynthetic!==true;
      const [pendingResult,assignmentResult]=await Promise.allSettled([
        base==="/clinical"?collect(read):read(""),
        includeAssignments?window.CockpitAssignments.read(controller.signal):Promise.resolve([])
      ]);
      if(!state.active||ticket!==state.generation||view.hidden)return;
      if(pendingResult.status==="rejected"&&[401,403].includes(pendingResult.reason?.status)){
        window.dispatchEvent(new Event("clinical:unauthenticated"));return;
      }
      state.pendingAvailable=pendingResult.status==="fulfilled";
      state.assignmentsAvailable=assignmentResult.status==="fulfilled";
      const body=state.pendingAvailable?pendingResult.value:{items:[]};
      let active=Array.isArray(body.items)?(base==="/clinical"?body.items:body.items.filter(i=>Object.hasOwn(statuses,i.status))):[];
      if(!Array.isArray(body.items)||active.some(x=>!validItem(x,history))){state.pendingAvailable=false;active=[];}
      const kind={appointment:"appointment",results:"result",referral:"referral",documents:"document",
        surgery:"surgery",message:"message",medication:"medication",other:"other"};
      const chart=state.assignmentsAvailable?assignmentResult.value.filter(a=>history?a.status==="done":a.status==="open").map(a=>({
        source:"chart",assignment_id:a.id,patient_id:a.patient_id,patient_name:a.patient_name,description:a.text,
        status:a.status==="done"?"resolved":"open",item_type:kind[a.task_category]||"unclassified",
        task_category:a.task_category,task_priority:a.task_priority,instructions:a.instructions,
        review_date:a.day,source_date:a.created_at?.slice(0,10)||null
      })):[];
      if(chart.some(x=>!validItem(x,history)))throw Error("Invalid assignment projection");
      const previousScroll=preserveRows?window.scrollY:null;
      state.rows=[...active,...chart];state.saving=false;state.loadedDay=cyprusToday();
      state.slots.clear();state.agendaNote="Έλεγχος προγράμματος…";
      if(!history&&base==="/clinical"&&state.scope==="real")void agenda(ticket,controller.signal);
      $("doctorObligationsState").textContent=!state.pendingAvailable||!state.assignmentsAvailable?
        "Μερική εικόνα · δεν επιβεβαιώθηκαν: "+[!state.pendingAvailable?"κλινικές υποχρεώσεις":"",!state.assignmentsAvailable?"αναθέσεις φακέλου":""].filter(Boolean).join(", ")+".":state.scope==="test"?
        "Δοκιμαστικός φάκελος · χωρίς ανάμειξη με πραγματικές εγγραφές.":
        "Επίλεξε μια υποχρέωση ανοίγοντας τη γραμμή του ασθενούς.";
      summary();render();
      const focusId=state.focusPending;
      state.focusPending=null;
      if(focusId){
        const item=active.find(x=>x.pending_id===focusId);
        if(item&&window.CockpitSynthetic!==true)showTask(item);
        else if(item){
          // #161 retains its existing read-only chart/test authority.
          const matching=[...document.querySelectorAll(".doctor-obligation-row")]
            .find(x=>x.dataset.pendingId===focusId);
          matching?.focus();
        }else $("doctorObligationsState").textContent=
          "Η υποχρέωση δεν περιλαμβάνεται στις ενεργές υποχρεώσεις.";
      }
      if(previousScroll!==null)window.scrollTo({top:previousScroll,behavior:"auto"});
    }catch(err){
      if(!state.active||ticket!==state.generation||view.hidden)return;
      resetFeedback();resetContents();
      $("doctorObligationsState").textContent=
        err.status===401||err.status===403?
          "Απαιτείται έγκυρη κλινική σύνδεση. Δεν εμφανίζονται στοιχεία ασθενών.":
        err.status===503?"Η κλινική πηγή δεν είναι διαθέσιμη.":
          "Οι υποχρεώσεις δεν φορτώθηκαν. Δοκίμασε Ανανέωση.";
    }
  }
  function open(onItem,focusPendingId=null,bucket=null) {
    state.active=true;
    topic="";state.openPending=onItem;
    state.focusPending=typeof focusPendingId==="string"&&focusPendingId.length<=120?focusPendingId:null;
    closeDialog();
    resetFeedback();
    state.scope="real";
    state.grouping="patient";
    $("doctorObligationsSearch").value="";
    $("doctorObligationsStatusFilter").value="";
    $("doctorObligationsTypeFilter").value="";
    document.querySelectorAll("[data-doctor-obligation-group]").forEach(button=>{
      const selected=button.dataset.doctorObligationGroup==="patient";
      button.setAttribute("aria-pressed",String(selected));
      button.classList.toggle("selected",selected);
    });
    load(false,bucket);
  }
  $("doctorObligationsSearch").addEventListener("input",filterChanged);
  $("deskTaskTypes").addEventListener("change",e=>{topic=e.target.value;filterChanged();});
  for(const id of ["wlSort","doctorObligationsStatusFilter","doctorObligationsTypeFilter"])
    $(id).addEventListener("change",filterChanged);
  document.querySelectorAll("[data-doctor-obligation-group]").forEach(button=>{
    button.addEventListener("click",()=>{
      if(!state.active)return;
      state.preparing=null;state.grouping=button.dataset.doctorObligationGroup;
      document.querySelectorAll("[data-doctor-obligation-group]").forEach(other=>{
        const selected=other===button;
        other.classList.toggle("selected",selected);
        other.setAttribute("aria-pressed",String(selected));
      });
      render();
    });
  });
  $("doctorObligationsReload").addEventListener("click",()=>{if(state.active)load(true);});
  $("doctorObligationsScope").addEventListener("click",()=>{
    if(!state.active)return;
    closeDialog();
    resetFeedback(); // no real-patient undo authority in the synthetic scope
    $("doctorObligationsSearch").value="";
    state.scope=state.scope==="real"?"test":"real";load();
  });
  window.addEventListener("clinical:unauthenticated",close);
  window.addEventListener("clinical:authenticated",()=>{
    if(!state.active)return;
    // A successful login can replace the current clinician without a prior
    // logout event. Purge the prior principal's patient dialog and undo
    // authority synchronously, BEFORE any new protected read returns.
    closeDialog();
    resetFeedback();
    // A successful key/account switch must not retain a previous patient name
    // typed in search, even when no dialog is open.
    $("doctorObligationsSearch").value="";
    $("doctorObligationsStatusFilter").value="";
    $("doctorObligationsTypeFilter").value="";
    load();
  });
  window.addEventListener("cockpit:clinical-updates-changed",()=>{
    if(state.active&&!state.modalBusy)load(true);
  });
  window.addEventListener("cockpit:chart-assignments-changed",()=>{
    if(state.active&&!state.modalBusy)load(true);
  });
  function checkDay(){
    if(state.active&&!view.hidden&&!document.hidden&&!dialog.open&&!state.saving&&
       state.loadedDay&&state.loadedDay!==cyprusToday()){
      state.loadedDay=null;load(true);
    }
  }
  document.addEventListener("visibilitychange",checkDay);
  window.addEventListener("focus",checkDay);
  window.setInterval(checkDay,60000);
  window.CockpitObligations={open,close};
})();
