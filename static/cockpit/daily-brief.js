/* One active appointment editor. No patient data in URLs or browser storage. */
(() => {
  "use strict";
  window.CockpitDailyBrief={mount};
  function mount({home,hero,el,button,link,today,time,full,stamp,week,base,authorized,work,coverage,ready,showJobs,showFlags,unscheduled,obligations,cases}){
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
    ribbon.setAttribute("aria-label","Άνοιγμα Daily Briefing");
    const dayLine=el("strong"),prepLine=el("small");
    ribbon.append(dayLine,prepLine);
    sheet.hidden=true;
    hero.after(sheet);
    const next=btn("",()=>window.CockpitDay.openNext(),"day-next");
    next.hidden=true;
    hero.firstElementChild.after(el("div","day-summary",ribbon,next));
    let closing=false;
    let session,day,target,rows=[],offset,filter,selected,dirty=false,busy=false,updated,extra,linking=false;
    const canLeave=()=>!busy&&(!dirty||confirm("Να φύγεις χωρίς να αποθηκεύσεις τις αλλαγές της προετοιμασίας;"));
    let snapshot=null;
    const localDate=new Intl.DateTimeFormat("en-CA",{timeZone:"Asia/Nicosia",year:"numeric",month:"2-digit",day:"2-digit"});
    const shortDate=new Intl.DateTimeFormat("el-GR",{timeZone:"Asia/Nicosia",weekday:"short",day:"numeric",month:"short"});
    const away=data=>data?.absences?.some(([a,b])=>Date.parse(a)<=Date.now()&&Date.now()<Date.parse(b));
    const holidays=date=>date.slice(5)>="12-24"||date.slice(5)<="01-06";
    const holiday=()=>!offset&&away(snapshot);
    const festive=()=>holiday()&&holidays(day);
    const absenceText=(data,date)=>!away(data)?"":holidays(date)?
      "Το ιατρείο είναι κλειστό για τις γιορτές.":"Το ιατρείο είναι κλειστό λόγω απουσίας.";
    const noVisits="Χωρίς προγραμματισμένες επισκέψεις σήμερα.";
    let dayCount,agendaDate,summary,dayHours,checkedAt=0;
    const validDay=()=>agendaDate===today()&&authorized()&&!home.hidden&&!main.hidden&&!document.hidden&&!session;
    function updateRibbon(){
      const message=validDay()?absenceText(dayHours,agendaDate):"";
      dayLine.textContent=message||dayCount||summary||"Έλεγχος προγράμματος…";
      prepLine.textContent=[message&&dayCount,(message||dayCount)&&summary].filter(Boolean).join(" · ");
      prepLine.hidden=!prepLine.textContent;
    }
    const preview=window.CockpitClinicHours?.create({
      valid:validDay,
      onChange:(_,data)=>{dayHours=data;updateRibbon();},
      denied:()=>window.dispatchEvent(new Event("clinical:unauthenticated"))
    });
    if(preview){
      preview.node.hidden=true;
      sheet.after(preview.node);
    }
    function refreshPreview(){
      if(!validDay()&&checkedAt){
        preview?.reset();
        checkedAt=0;
      }else if(validDay()&&!dayHours&&Date.now()-checkedAt>=60000){
        checkedAt=Date.now();
        preview?.open();
      }
      updateRibbon();
    }
    function welcome(){
      const box=sheet.querySelector(".db-intro");
      if(!box||offset)return;
      box.querySelector(".db-hello").textContent=greeting();
      const slots=box.querySelector(".db-return");
      sheet.classList.toggle("db-on-leave",!!holiday());
      slots.replaceChildren();
      const restart=sheet.querySelector(".db-restart");
      if(restart){restart.hidden=true;restart.replaceChildren();}
      box.querySelector(".db-away").textContent=absenceText(snapshot,day);
      if(!snapshot?.absences){
        slots.append(btn("Έλεγχος ωραρίου",()=>hours?.open()));
        slots.append(hint("Ωράριο και επιστροφή χωρίς επιβεβαίωση"));
        return;
      }
      if(!holiday() && rows.length)return;
      const starts=Object.entries({evrychou:"Ευρύχου",limassol:"Λεμεσός"}).map(([key,name])=>{
        const next=snapshot.clinics[key].ordinary?.find(([,b])=>Date.parse(b)>Date.now());
        return {name,start:next?Date.parse(next[0]):Infinity};
      });
      for(const {name,start} of starts.sort((a,b)=>a.start-b.start)){
        const label=el("span","",name+(holiday()?" · Επιστροφή":" · Τακτικό ωράριο"));
        if(!Number.isFinite(start)){
          slots.append(el("div","",label,hint("Χωρίς επιβεβαίωση")));
          continue;
        }
        const date=new Date(start);
        const a=link("",week.split("?")[0]+"?hours="+localDate.format(date),"",true);
        a.append(label,shortDate.format(date)+" · "+dateTime(start));
        slots.append(a);
        if(restart&&holiday()){
          if(restart.hidden)restart.append(el("summary","","Προετοιμασία επαναλειτουργίας"));
          restart.hidden=false;
          restart.append(link(name+" · Πρόγραμμα "+shortDate.format(date)+" →",a.href,"db-button",true));
        }
      }
    }
    const hours=window.CockpitClinicHours?.create({
      valid:()=>!!session&&authorized()&&day===today()&&!sheet.hidden&&!home.hidden&&!main.hidden,
      onChange:(_,data)=>{snapshot=data||null;welcome();},
      denied:()=>window.dispatchEvent(new Event("clinical:unauthenticated"))
    });
    function reset(){
      hours?.reset();
      session?.abort();session=null;dirty=busy=linking=false;rows=[];selected=extra=null;
      sheet.replaceChildren();sheet.hidden=true;sheet.classList.remove("db-on-leave");home.classList.remove("db-open");
    }
    const greeting=()=>festive()?"Καλές γιορτές, Θάνο.":closing?"Καλησπέρα.":offset?"Για αύριο":Number(dateTime(Date.now()).split(":")[0])<12?"Καλημέρα.":"Καλησπέρα.";
    function check(){
      refreshPreview();
      if(session&&(day!==today()||!authorized()||home.hidden||main.hidden))reset();
      const hello=sheet.querySelector(".db-hello");
      if(hello&&hello.textContent!==greeting())hello.textContent=greeting();
      if(hello&&!offset&&sheet.classList.contains("db-on-leave")!==!!holiday())welcome();
      return !!session;
    }
    const observer=new MutationObserver(check);
    for(const node of [main,home])observer.observe(node,{attributes:true,attributeFilter:["hidden"]});
    window.addEventListener("clinical:unauthenticated",reset);
    window.addEventListener("pagehide",reset);
    window.addEventListener("focus",check);
    document.addEventListener("visibilitychange",()=>{
      if(check()&&!document.hidden&&!offset&&!snapshot)hours?.open();
    });
    window.setInterval(check,10000);
    window.addEventListener("beforeunload",e=>{if(dirty||busy){e.preventDefault();e.returnValue="";}});
    const overlay=document.getElementById("visitBriefOverlay");
    if(overlay)new MutationObserver(()=>{
      if(linking&&overlay.hidden&&check()){linking=false;open(offset,closing);}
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
        btn("Επαναφόρτωση",()=>open(offset,closing)));
    }
    function tab(label,active,fn){
      const b=btn(label,fn);b.setAttribute("aria-pressed",String(active));return b;
    }
    function header(){
      return line(el("h2","","Daily Briefing"),btn("← Ημέρα μου",()=>leave()),
        tab("Σήμερα",!closing&&!offset,()=>open(0)),tab("Αύριο",!closing&&!!offset,()=>open(1)),
        tab("Κλείσιμο ημέρας",closing,()=>open(1,true)),
        btn("↻ "+(updated?dateTime(updated):"Ανανέωση"),()=>open(offset,closing)));
    }
    async function open(n,end=false){
      if(!canLeave())return;
      reset();
      if(!authorized()){window.dispatchEvent(new Event("clinical:request-login"));return;}
      const active=session=new AbortController();
      refreshPreview();
      closing=end;day=today();offset=n;filter="all";updated=null;
      target=new Date(Date.parse(day+"T12:00Z")+n*86400000).toISOString().slice(0,10);
      sheet.hidden=false;home.classList.add("db-open");
      const status=el("div","db-panel","Έλεγχος προγράμματος και προετοιμασίας…");
      extra=el("div","db-extras");
      sheet.replaceChildren(header(),status,extra,link("Πλήρες ημερολόγιο →",week,"db-button",true),...(hours?[hours.node]:[]));
      if(!offset&&!document.hidden)hours?.open();
      sync();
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
      const intro=el("div",closing?"db-intro db-dusk":"db-intro",offset?el("span","",full.format(new Date((closing?day:target)+"T12:00Z"))):null,
        el("h3","db-hello",greeting()),el("div","db-away"),
        el("div","",closing?(rows.length?"Αύριο · "+rows.length+" ραντεβού. Για προετοιμασία · "+left.length:"Αύριο δεν εμφανίζονται ραντεβού στο διαθέσιμο πρόγραμμα."):
          rows.length?"Ραντεβού · "+rows.length+"   /   Απομένουν για έλεγχο · "+left.length+(news.length?"  (με αλλαγές · "+news.length+")":""):
          offset?"Δεν βρέθηκαν ραντεβού στο διαθέσιμο πρόγραμμα.":noVisits),
        !rows.length&&offset?link("Πλήρες ημερολόγιο →",week,"db-button db-outline",true):first?btn("Συνέχεια · "+hour(first)+" "+first.booking.patient_display_name+" →",()=>select(first),"db-outline"):null);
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
      const top=header();
      if(!offset){
        top.append(hint(full.format(new Date(day+"T12:00Z"))));
        intro.append(el("div","db-return"));
      }
      const sources=el("details","db-sources",el("summary","","Πηγές και αναλυτικό ωράριο"),hours?.node);
      sheet.replaceChildren(top,intro,...(!rows.length?[extra]:closing?[extra,list]:[list,extra]),el("details","db-restart"),sources);
      if(offset)sheet.querySelector(".db-restart").hidden=true;
      welcome();
      sync();
    }
    function sync(){
      if(!extra||!check())return;
      const {flags,jobs,deferred,undated}=work();
      const expanded=new Set(Array.from(extra.querySelectorAll("details[open]"),d=>d.dataset.group));
      const section=(key,title,children)=>{
        const d=el("details","",el("summary","",title),...children);
        d.dataset.group=key;d.open=expanded.has(key);return d;
      };
      const entry=r=>{
        const text=r.hint||[r.kind,r.date].filter(Boolean).join(" · ");
        const body=el("span","",el("strong","",r.name||"Άγνωστος καλών")," · ",r.text,
          hint(text),r.confirmedAt?hint("Επιβεβαίωση εδώ · "+stamp(r.confirmedAt)):null);
        const b=btn(body,()=>leave(r.action),"db-task"+(r.urgent?" db-urgent":""));
        b.append(" →");return b;
      };
      const heading=(name,items)=>el("h3","",name,el("span","db-count"," "+items.length));
      const fullList=(label,fn)=>btn(label+" →",()=>leave(fn),"db-more");
      const decisions=el("section","db-panel db-peach",line(heading("Χρειάζονται προσοχή",flags),
        fullList("Όλες",showFlags)));
      // Day puts urgent and non-quiet flags first. Only quiet overflow may fold.
      const limit=Math.max(3,flags.filter(x=>x.urgent||!x.calm).length);
      decisions.append(...flags.slice(0,limit).map(entry));
      if(!flags.length)decisions.append(hint("Δεν εμφανίζονται επισημάνσεις στις διαθέσιμες πηγές."));
      if(flags.length>limit)decisions.append(section("flags","Υπόλοιπες επισημάνσεις · "+(flags.length-limit),flags.slice(limit).map(entry)));
      const requestInfo=section("notes","Στοιχεία αιτημάτων",[hint("Οι επαναλαμβανόμενες κλήσεις ομαδοποιούνται. Η σύνοψη email καλύπτει έως 4 μηνύματα."),
        fullList("Όλα τα email",()=>window.CockpitOpenIcloudMail())]);
      const active=jobs.filter(j=>j.status!=="done").concat(deferred);
      const tasks=el("section","db-panel db-sage",heading("Εκκρεμότητες προς έλεγχο",active.filter(r=>["late","today"].includes(r.status))));
      const rest=active.filter(r=>!["late","today"].includes(r.status));
      const later=section("rest","Υπόλοιπος προγραμματισμός · "+rest.length,[]);
      if(rest.length&&rest.length===active.length)tasks.append(hint("Δεν εμφανίζονται σημερινές ή εκπρόθεσμες εργασίες."));

      for(const [id,title] of [["late","Εκπρόθεσμες προς έλεγχο"],["today","Σήμερα"],["previous","Παλαιότερες κλήσεις"],["tomorrow","Αύριο"],
          ["later","Μετά το αύριο"],["wait","Σε αναμονή"],["visit","Στην επίσκεψη"],["none","Χωρίς προθεσμία"]]){
        const rows=active.filter(r=>r.status===id);
        if(!rows.length)continue;
        const label=title+" · "+rows.length;
        const group=section(id,label,rows.map(entry));
        const sample=rows[0];
        group.firstChild.append(hint([sample.date,sample.name,sample.text].filter(Boolean).join(" · ")));
        if(id==="late")group.className="db-late";
        if(id==="today"||id==="tomorrow"||id==="late"||id==="previous"){
          const jump=fullList("Λίστα ημέρας",()=>showJobs(id));
          jump.setAttribute("aria-label","Εμφάνιση εργασιών · "+label);
          (["tomorrow","previous"].includes(id)?later:tasks).append(el("div","db-bucket",group,jump));
        }else later.append(group);
      }
      if(rest.length)tasks.append(later);
      if(!active.length)tasks.append(hint("Δεν εμφανίζονται ανοιχτές δεσμεύσεις στις διαθέσιμες πηγές."));
      const note=hint("Μετράμε θέματα, όχι ασθενείς. Το «Σήμερα» περιλαμβάνει τις σημερινές κλήσεις και τις επανακλήσεις που έχουν οριστεί για σήμερα. Οι παλιότερες ανοιχτές κλήσεις εμφανίζονται χωριστά. Οι ημερομηνίες RF και εκθέσεων αφορούν την πηγή.");
      if(undated)tasks.append(fullList("Χειρουργεία προς προγραμματισμό · "+undated,unscheduled));
      const pieces=[];
      if(!ready())pieces.push(warning("Μερική ενημέρωση. Οι αριθμοί αφορούν μόνο τα διαθέσιμα στοιχεία. Έλεγξε τις πηγές."));
      window.CockpitLayout?.panel(decisions,"briefDecisions","αποφάσεων",
        flags.some(x=>x.urgent)?"Ένδειξη επείγοντος":"");
      const late=active.filter(r=>r.status==="late").length;
      window.CockpitLayout?.panel(tasks,"briefWork","εκκρεμοτήτων",late?"Εκπρόθεσμες προς έλεγχο · "+late:"");
      pieces.push(decisions,tasks);
      if(closing){
        const done=jobs.filter(j=>j.status==="done");
        const verified=done.filter(j=>j.confirmedAt);
        const history=done.filter(j=>!j.confirmedAt);
        pieces.push(el("section","db-panel db-finished",
          section("confirmed","Επιβεβαιώθηκαν σήμερα σε αυτή τη σελίδα · "+verified.length,
            [hint("Μόνο επιτυχείς διεκπεραιώσεις από το άνοιγμα της σελίδας. Η ανανέωση του προγράμματος περιήγησης μηδενίζει αυτόν τον μετρητή."),...verified.map(entry)]),
          section("history","Διαθέσιμο ιστορικό χωρίς ώρα ολοκλήρωσης · "+history.length,
            [hint("Οι ώρες αφορούν την κλήση ή το ραντεβού."),...history.map(entry)]),
          fullList("Όλα τα ολοκληρωμένα",()=>showJobs("done"))));
      }

      pieces.push(el("div","db-line db-links",fullList("Υποχρεώσεις ασθενών",obligations),
        fullList("Χειρουργεία",cases),link("Πρόγραμμα →",week,"db-button",true)),
        section("coverage","Πηγές και κάλυψη",[requestInfo,note,...coverage().map(hint)]));
      extra.replaceChildren(...pieces);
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
          window.CockpitDay?.refreshStatus?.();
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
    Object.assign(window.CockpitDailyBrief,{open,reset,sync,active:()=>!!session,depart:()=>{if(!canLeave())return false;reset();return true;},
      agenda:(date,count)=>{
        agendaDate=date;
        dayCount=date===today()&&count?count+(count===1?" επίσκεψη σήμερα":" επισκέψεις σήμερα"):"";
        summary=date!==today()?"":count===0?noVisits:"";
        refreshPreview();
      },
      status:text=>{if(text){summary=text;updateRibbon();}},closeDay:()=>open(1,true)});
  }
})();
