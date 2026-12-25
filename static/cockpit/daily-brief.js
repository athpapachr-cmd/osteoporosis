/* One active appointment editor. No patient data in URLs or browser storage. */
(() => {
  "use strict";
  window.CockpitDailyBrief={mount};
  function mount({home,hero,el,button,link,today,time,full,stamp,week,base,authorized,summary,work,coverage,ready}){
    const sheet=el("section","db-sheet"), main=document.getElementById("doctorMainView");
    const btn=(label,fn,cls="")=>button(label,fn,"db-button "+cls);
    const line=(...children)=>el("div","db-line",...children);
    const hint=text=>el("small","db-muted",text);
    const warning=text=>el("div","db-warn",text);
    const dateTime=x=>time.format(new Date(x));
    const greekDay=d=>new Intl.DateTimeFormat("el-GR",{day:"numeric",month:"short",year:"numeric",timeZone:"Asia/Nicosia"}).format(new Date(d+"T12:00Z"));
    const hour=r=>dateTime(r.booking.start_at);
    const states={unlinked:"Επιλογή φακέλου",todo:"Για προετοιμασία",changed:"Νέα στοιχεία",partial:"Μερική εικόνα",ready:"Έτοιμη προετοιμασία"};
    const changes={booking:"Ραντεβού",tasks:"Εκκρεμότητες",visit:"Υπογεγραμμένη καταγραφή",coverage:"Κάλυψη πηγών"};
    const steps={history:"Ιστορικό και πλάνο",pending:"Εκκρεμότητες",questions:"Ερωτήσεις και υλικό"};
    const ribbon=btn("",()=>open(0),"db-ribbon");
    ribbon.append(el("strong","","✧  Daily Briefing"),el("span","","Προετοιμασία επισκέψεων και νεότερα"),el("span","","Πλήρης ενημέρωση →"));
    sheet.hidden=true;
    hero.after(ribbon,sheet);
    let session,day,target,rows=[],offset,filter,selected,dirty=false,busy=false,updated,extra,linking=false;
    const canLeave=()=>!busy&&(!dirty||confirm("Να φύγεις χωρίς να αποθηκεύσεις τις αλλαγές της προετοιμασίας;"));
    function reset(){
      session?.abort();session=null;dirty=busy=linking=false;rows=[];selected=extra=null;
      sheet.replaceChildren();sheet.hidden=true;home.classList.remove("db-open");
    }
    function check(){
      if(session&&(day!==today()||!authorized()||home.hidden||main.hidden))reset();
      return !!session;
    }
    const observer=new MutationObserver(check);
    for(const node of [main,home])observer.observe(node,{attributes:true,attributeFilter:["hidden"]});
    window.addEventListener("clinical:unauthenticated",reset);
    window.addEventListener("pagehide",reset);
    window.addEventListener("focus",check);
    document.addEventListener("visibilitychange",check);
    window.setInterval(check,10000);
    window.addEventListener("beforeunload",e=>{if(dirty||busy){e.preventDefault();e.returnValue="";}});
    const overlay=document.getElementById("visitBriefOverlay");
    if(overlay)new MutationObserver(()=>{
      if(linking&&overlay.hidden&&check()){linking=false;open(offset);}
    }).observe(overlay,{attributes:true,attributeFilter:["hidden"]});
    function leave(fn){
      if(!canLeave())return;
      reset();ribbon.focus();fn?.();
    }
    async function request(action,data={}){
      const res=await fetch(base+"/calendar/visit-brief/"+action,{
        method:"POST",cache:"no-store",credentials:"same-origin",
        signal:AbortSignal.any([session.signal,AbortSignal.timeout(action==="prepare-tomorrow"?65000:22000)]),
        headers:{"Content-Type":"application/json"},body:JSON.stringify({target_date:target,...data})
      });
      if(!res.ok)throw res.status;
      return res.json();
    }
    function error(e,box){
      if(e===401||e===403){
        reset();window.dispatchEvent(new Event("clinical:request-login"));return;
      }
      box.replaceChildren(warning(e===409?"Η κράτηση, ο φάκελος ή η προετοιμασία άλλαξαν. Έλεγξε ξανά την τρέχουσα έκδοση.":
        "Η ανάγνωση ή η αποθήκευση δεν επιβεβαιώθηκε. Έλεγξε ξανά τις πηγές."),
        btn("Επαναφόρτωση",()=>open(offset)));
    }
    function tab(label,active,fn){
      const b=btn(label,fn);b.setAttribute("aria-pressed",String(active));return b;
    }
    function header(){
      return line(el("h2","","Daily Briefing"),btn("← Ημέρα μου",()=>leave()),
        tab("Σήμερα",!offset,()=>open(0)),tab("Αύριο",!!offset,()=>open(1)),
        btn("Κλείσιμο ημέρας",summary),btn("↻ "+(updated?dateTime(updated):"Ανανέωση"),()=>open(offset)));
    }
    async function open(n){
      if(!canLeave())return;
      reset();
      if(!authorized()){window.dispatchEvent(new Event("clinical:request-login"));return;}
      const active=session=new AbortController();
      day=today();offset=n;filter="all";updated=null;
      target=new Date(Date.parse(day+"T12:00Z")+n*86400000).toISOString().slice(0,10);
      sheet.hidden=false;home.classList.add("db-open");
      const status=el("div","db-panel","Έλεγχος προγράμματος και προετοιμασίας…");
      sheet.replaceChildren(header(),status);
      sheet.scrollIntoView({block:"start"});
      try{
        const data=await request("daily");
        if(active!==session||!check())return;
        if(data.day!==target||!Array.isArray(data.rows))throw 503;
        rows=data.rows;updated=Date.now();render();
      }catch(e){if(active===session&&check())error(e,status);}
    }
    const filters={all:["Όλα",()=>true],left:["Απομένουν",r=>r.state!=="ready"],
      changed:["Με νεότερα",r=>r.changes?.length],todo:["Για προετοιμασία",r=>!r.changes?.length&&r.state!=="ready"],
      ready:["Έτοιμα",r=>r.state==="ready"]};
    function remaining(r){
      if(r.state==="unlinked")return "Επίλεξε τον σωστό φάκελο για να δεις το ιστορικό.";
      const output=[];
      if(r.partial||r.state==="partial")output.push("Ελλιπείς πηγές");
      if(r.changes.length)output.push("Άλλαξαν · "+r.changes.map(k=>changes[k]).join(", "));
      if(r.state==="ready")output.push("Έλεγχος · "+stamp(r.saved_at));
      else output.push(Object.keys(steps).filter(k=>!r.checked.includes(k)).map(k=>steps[k]).join(", ")||"Απομένει επιβεβαίωση");
      if(r.pending_count)output.push("Εκκρεμότητες φακέλου · "+r.pending_count);
      return output.join(" · ");
    }
    function render(){
      const left=rows.filter(filters.left[1]),news=rows.filter(filters.changed[1]);
      const first=news[0]||left[0];
      const intro=el("div","db-intro",el("span","",full.format(new Date(target+"T12:00Z"))),
        el("h3","",offset?"Για αύριο":Number(dateTime(Date.now()).split(":")[0])<12?"Καλημέρα.":"Καλησπέρα."),
        el("div","",rows.length?"Ραντεβού · "+rows.length+"   /   Απομένουν για έλεγχο · "+left.length+"   /   Με αλλαγές · "+news.length:
          "Δεν βρέθηκαν ραντεβού στο διαθέσιμο πρόγραμμα."),
        first?btn("Συνέχεια · "+hour(first)+" "+first.booking.patient_display_name+" →",()=>select(first),"db-outline"):null);
      const tabs=line(...Object.entries(filters).map(([id,[label,test]])=>tab(label+" "+rows.filter(test).length,id===filter,()=>{
        if(canLeave()){filter=id;selected=null;dirty=false;render();}
      })));
      const list=el("section","db-panel",line(el("h3","",offset?"Προετοιμασία αυριανών επισκέψεων":"Πριν από τις επισκέψεις"),
        link("Πλήρες ημερολόγιο →",week,"db-button",true)),tabs);
      const visible=rows.filter(filters[filter][1]);
      if(!visible.length)list.append(hint("Δεν υπάρχουν ραντεβού σε αυτή την επιλογή."));
      for(const row of visible){
        const b=row.booking,active=selected===row;
        const toggle=btn("",()=>select(row),"db-row");
        toggle.setAttribute("aria-expanded",String(active));
        toggle.append(el("time","",hour(row)),el("span","",el("strong","",b.patient_display_name||"Χωρίς όνομα"),
          hint([b.reason,({limassol:"Λεμεσός",evrychou:"Ευρύχου"})[b.clinic]||b.clinic].filter(Boolean).join(" · "))),
          el("span","db-left",remaining(row)),el("span","db-pill db-"+row.state,states[row.state]),el("span","",active?"⌃":"⌄"));
        list.append(toggle);
        if(active)list.append(el("div","db-detail"));
      }
      list.append(hint("Τα νεότερα συγκρίνουν το ραντεβού, την τελευταία υπογεγραμμένη καταγραφή και τις ανοιχτές υποχρεώσεις με τον προηγούμενο έλεγχο. Έλεγξε χωριστά τα μηνύματα και το ΓεΣΥ."));
      extra=el("div","db-extras");
      sheet.replaceChildren(header(),intro,list,extra);
      sync();
    }
    function sync(){
      if(!extra||!check())return;
      const {flags,jobs}=work();
      const group=(title,items,cls)=>el("section","db-panel "+cls,el("h3","",title),
        ...items.slice(0,4).map(r=>btn("",()=>leave(r.action),"db-task")),
        !items.length?hint("Καμία καταχώριση στις διαθέσιμες πηγές."):null,
        items.length>4?btn("Όλες στην Ημέρα μου →",()=>leave()):null);
      const current=jobs.filter(j=>offset?j.status==="tomorrow":j.status==="today");
      const panels=[group("Χρειάζεται την απόφασή σου",flags,"db-peach"),group("Ανοικτές δεσμεύσεις · "+(offset?"αύριο":"σήμερα"),current,"db-sage")];
      panels.forEach((p,i)=>p.querySelectorAll(".db-task").forEach((b,j)=>{
        const item=(i?current:flags)[j];
        b.append(el("span","",item.name+" · "+item.text,hint(item.hint||[item.kind,item.date].filter(Boolean).join(" · ")))," →");
      }));
      extra.replaceChildren(...panels,el("details","",el("summary","",ready()?"Πηγές της ημέρας":"Έλεγχος πηγών σε εκκρεμότητα"),...coverage().map(hint)),
        btn(offset?"← Επιστροφή στο σήμερα":"Μια ματιά στο αύριο →",()=>open(1-offset)));
    }

    async function select(row){
      if(!check()||!canLeave())return;
      dirty=false;
      if(row===selected){selected=null;render();return;}
      if(!filters[filter][1](row))filter="all";
      selected=row;render();
      const box=sheet.querySelector(".db-detail"),active=session,b=row.booking;
      box.previousSibling.scrollIntoView({block:"start"});
      if(!row.context){
        box.append(warning("Δεν υπάρχει επιβεβαιωμένη σύνδεση με φάκελο για αυτή την κράτηση."),
          btn("Έλεγχος και επιλογή φακέλου →",()=>{
            linking=true;
            window.CockpitVisitBrief.open({uid:b.booking_uid,name:b.patient_display_name,date:target,reason:b.reason,
              time:target+" · "+hour(row),freshness:"Γραμματεία"});
          }));
        return;
      }
      box.textContent="Ανάγνωση τελευταίας καταγραφής και εκκρεμοτήτων…";
      try{
        const data=await request("daily-read",{booking_uid:b.booking_uid,context:row.context});
        if(active===session&&box.isConnected&&check())updateRow(row,data);
      }catch(e){if(active===session&&box.isConnected&&check())error(e,box);}
    }
    function updateRow(row,data,message=""){
      Object.assign(row,{state:data.state,checked:data.checked,saved_at:data.saved_at,changes:data.changes,pending_count:data.pending_count});
      if(!filters[filter][1](row))filter="all";
      dirty=busy=false;render();
      const box=sheet.querySelector(".db-detail");
      editor(box,data,message);
    }
    function editor(box,data,message){
      const active=session, review=data.review||{},prev=data.previous;
      const source=(...kinds)=>data.items.filter(item=>kinds.includes(item.kind));
      function fact(f){
        const tags=[f.label,f.source_date?greekDay(f.source_date):null];
        if(f.certainty&&f.certainty!=="certain")tags.push(f.certainty==="conflicting"?"Αντικρουόμενα στοιχεία":"Αβέβαιο");
        if(f.verification&&f.verification!=="clinician_confirmed")tags.push("Αναφορά χωρίς ιατρική επιβεβαίωση");
        return el("div","db-fact",hint(tags.filter(Boolean).join(" · ")),f.text);
      }
      function section(title,...items){
        return el("section","db-block",el("h4","",title),...(items.length?items:[hint("Δεν βρέθηκε αντίστοιχη καταγραφή.")]));
      }
      const fields={},checks={};
      function field(key,title,example,limit=1000){
        const input=fields[key]=el("textarea");
        input.maxLength=limit;input.rows=2;input.placeholder=example;input.value=review[key]||"";
        input.autocomplete="off";input.spellcheck=false;input.setAttribute("aria-label",title);
        input.oninput=()=>{input.style.height="auto";input.style.height=input.scrollHeight+3+"px";};
        return input;
      }
      const left=el("div","",
        section("Τι ειπώθηκε την τελευταία φορά",...source("history","finding","impression").map(fact)),
        section("Τι συμφωνήθηκε",...source("decision","therapy").map(fact)),
        section("Τι εκκρεμεί",...data.tasks.map(t=>{
          const mode=t.lifecycle?.worklist;
          const labels=[({doctor:"Γιατρός",patient:"Ασθενής",clinician:"Γιατρός",secretary:"Γραμματεία"})[t.owner]||t.owner,
            ({awaiting_result:"Αναμονή αποτελέσματος",awaiting_patient:"Αναμονή ασθενούς",open:"Ανοιχτή"})[t.status],
            t.trigger,t.review?"Επανέλεγχος · "+t.review:null,mode?.not_performed?"Καταγράφηκε ότι δεν έγινε":null,
            ({visit:"Στην επίσκεψη",next_visit:"Στην επόμενη επίσκεψη",waiting:"Σε αναμονή",review:"Για έλεγχο"})[mode?.mode]];
          return el("div","db-fact",t.text,hint(labels.filter(Boolean).join(" · ")),btn("Υποχρεώσεις · "+stamp(t.updated)+" →",()=>leave(()=>window.CockpitStoredChart.openPending(data.patient_id,t.id))));
        })));
      const ai=el("div","db-ai",hint("Προτάσεις AI · για δική σου αξιολόγηση"));
      const right=el("div","",
        section(offset?"Τι να προσέξω αύριο":"Τι να προσέξω σήμερα",...source("safety","follow_up").map(fact),
          field("focus","Σημεία προσοχής","Σημεία για σύγκριση με την προηγούμενη επίσκεψη")),
        section("Τι να ζητήσω",...data.tasks.filter(t=>t.owner==="patient"||t.status==="awaiting_patient").map(t=>
          el("div","db-fact",hint("Εκκρεμότητα ασθενούς · προς επιβεβαίωση"),t.text)),field("material","Υλικό","Εξετάσεις, εικόνες ή άλλο υλικό που θέλω να δω")),
        section("Τι να ρωτήσω",ai,field("ask","Ερωτήσεις","Δικές μου ερωτήσεις",3500)),
        section("Πλάνο επίσκεψης",...data.tasks.filter(t=>["visit","next_visit"].includes(t.lifecycle?.worklist?.mode)).map(t=>
          el("div","db-fact",hint("Για την επίσκεψη · από τις Υποχρεώσεις"),t.text)),field("plan","Πλάνο","Τι θέλω να επανεκτιμήσω και τι θα συζητήσουμε",2500)));
      const status=el("div","db-status",message);status.setAttribute("role","status");
      const save=btn("Αποθήκευση προόδου",()=>submit("save"),"db-outline");
      const complete=btn("Ολοκλήρωση προετοιμασίας",()=>submit("complete"),"db-primary");
      const clear=btn("Διαγραφή σημειώσεων",()=>{if(confirm("Να διαγραφούν οι σημειώσεις και οι έλεγχοι αυτής της προετοιμασίας;"))submit("clear");});
      function checkbox(label,value){
        const input=el("input");input.type="checkbox";input.checked=!!value;
        return [input,el("label","",input,label)];
      }
      const [ack,accept]=checkbox("Έλεγξα τα νέα στοιχεία");
      const stepsBox=line(...Object.entries(steps).map(([key,title])=>{
        const [input,label]=checkbox(title,review[key]);checks[key]=input;return label;
      }));
      function validate(){
        complete.disabled=data.partial||!Object.values(checks).every(c=>c.checked)||!!data.changes.length&&!ack.checked;
      }
      function edit(){dirty=true;status.textContent="Μη αποθηκευμένες αλλαγές";validate();}
      box.oninput=edit;
      const form=el("fieldset","db-form",el("div","db-grid",left,right),stepsBox,
        data.changes.length?accept:null,line(complete,save,data.saved_at?clear:null),
        hint("Οι προσωπικές σημειώσεις διατηρούνται έως τα μεσάνυχτα της ημέρας του ραντεβού στην Κύπρο. Η ολοκλήρωση αφορά μόνο την προετοιμασία. Οι υποχρεώσεις παραμένουν ανοικτές."),status);
      box.append(line(el("strong","","Φάκελος · "+data.chart_name+(data.chart_dob?" · Γέννηση "+data.chart_dob:"")),
          hint(data.saved_at?"Αποθήκευση · "+stamp(data.saved_at):"Δεν έχει αποθηκευτεί προετοιμασία"),
          btn("Γραμμική πορεία →",()=>{if(window.CockpitStoredChart.canLeave())leave(()=>window.CockpitStoredChart.open(data.patient_id));})),
        prev?btn("Υπογεγραμμένη επίσκεψη · "+greekDay(prev.date)+" →",()=>leave(()=>window.CockpitStoredChart.openVisit(data.patient_id,prev.source_encounter_id))):warning("Δεν βρέθηκε προηγούμενη υπογεγραμμένη επίσκεψη."));
      if(data.partial)box.append(warning("Η εικόνα είναι μερική. Έλεγξε τον πλήρη φάκελο. Μπορείς να αποθηκεύσεις πρόοδο."));
      if(data.changes.length)box.append(warning("Αλλαγές από την προετοιμασία · "+data.changes.map(k=>changes[k]).join(", ")+". Επανέλεγξε τις προηγούμενες σημειώσεις σου."));
      box.append(form);validate();
      const intent={booking_uid:data.booking.booking_uid,context:data.context};
      function current(){return active===session&&box.isConnected&&check();}
      async function submit(action){
        if(!current()||busy)return;
        busy=form.disabled=true;status.textContent="Αποθήκευση…";
        const values={};
        for(const [k,input] of Object.entries(fields))values[k]=input.value;
        for(const [k,input] of Object.entries(checks))values[k]=input.checked;
        try{
          const next=await request("daily-save",{...intent,review:values,token:data.token,action,acknowledge:ack.checked});
          if(!current())return;
          updateRow(selected,next,action==="clear"?"Η προετοιμασία διαγράφηκε.":"Αποθηκεύτηκε.");
          sheet.querySelector(".db-row[aria-expanded=true]").scrollIntoView({block:"start"});
        }catch(e){if(current()){busy=form.disabled=false;error(e,status);}}
      }
      for(const q of data.questions||[]){
        const refs=q.source_ids.map(id=>data.items.find(f=>f.source_id===id)).filter(Boolean);
        const item=el("div","db-fact",q.text,el("details","",el("summary","","Πηγές"),...refs.map(fact)));
        item.append(btn("Κράτησέ το",()=>{
          const next=[fields.ask.value,q.text].filter(Boolean).join("\n");
          if(next.length>fields.ask.maxLength){status.textContent="Δεν υπάρχει χώρος στις ερωτήσεις.";return;}
          fields.ask.value=next;fields.ask.dispatchEvent(new Event("input",{bubbles:true}));item.remove();
        }),btn("Απόκρυψη",()=>item.remove()));
        ai.append(item);
      }
      if(data.ai_status&&!data.questions?.length)ai.append(hint("Δεν υπάρχουν διαθέσιμες προτάσεις για τις τρέχουσες πηγές."));
      if(!data.partial)ai.append(btn(data.ai_status?"Ανανέωση προτάσεων AI":"Προτάσεις ερωτήσεων με AI",async()=>{
        if(!current()||busy)return;
        if(dirty){status.textContent="Αποθήκευσε πρώτα τις αλλαγές για να συνεχίσεις με AI.";status.scrollIntoView();return;}
        busy=form.disabled=true;ai.append(hint("Προετοιμασία ερωτήσεων…"));
        try{
          await request("prepare-tomorrow",{booking_uid:intent.booking_uid,first_batch:false});
          if(!current())return;
          const next=await request("daily-read",intent);
          if(current())updateRow(selected,next);
        }catch(e){if(current()){busy=form.disabled=false;error(e,ai);}}
      }));
      for(const f of Object.values(fields))if(f.value)f.oninput();
    }
    Object.assign(window.CockpitDailyBrief,{open,reset,sync});
  }
})();
