(() => {
 "use strict";
 const clinicalURL=path=>(window.CockpitClinicalBase||"/clinical")+path.slice(9);
 // Read-only UI. Existing Calendar/Clinical Data owners retain authority.
 const $=id=>document.getElementById(id);
 const state={selected:null,appointment:null,parts:null,tab:"snapshot",revision:0,timer:null,briefReturnFocus:null};
 const localTime=new Intl.DateTimeFormat("el-CY",{hour:"2-digit",minute:"2-digit",hour12:false,timeZone:"Asia/Nicosia"});
 const localDay=new Intl.DateTimeFormat("el-CY",{day:"2-digit",month:"2-digit",year:"numeric",timeZone:"Asia/Nicosia"});
 const dateTime=value=>{if(!value)return null;const s=String(value);const d=new Date(/(?:Z|[+-]\d{2}:?\d{2})$/.test(s)?s:s+"Z");return Number.isFinite(d.getTime())?d:null;};
 const fold=x=>String(x||"").normalize("NFD").replace(/[\u0300-\u036f]/g,"").toLocaleLowerCase("el");
 function nameOf(p){
   const d=p.demographics||{};
   return String(d.full_name||d.fullName||d.name||d["ονοματεπώνυμο"]||
     [d.first_name||d.firstName||d["όνομα"],d.last_name||d.lastName||d["επώνυμο"]].filter(Boolean).join(" ")||
     "Ασθενής χωρίς καταχωρισμένο όνομα").trim();
 }
 async function get(url){
   const r=await fetch(clinicalURL(url),{credentials:"same-origin",headers:{"Accept":"application/json"}});
   if(!r.ok){
     // A secretary's permitted session must not be treated as logged out
     // merely because an unrelated clinician-only legacy endpoint returns 401.
     if(r.status===401&&window.CockpitStaffRole==="clinician")
       window.dispatchEvent?.(new Event("clinical:unauthenticated"));
     const e=new Error("HTTP "+r.status);e.status=r.status;throw e;
   }
   return r.json();
 }
 function info(target,text){
   target.replaceChildren();const p=document.createElement("p");p.className="clinical-muted";p.textContent=text;target.append(p);
 }
 function addRow(target,title,subtitle,leading,fn){
   const b=document.createElement("button");b.type="button";b.className="clinical-patient-row";
   const lead=document.createElement("span");lead.className="clinical-row-time";lead.textContent=leading;
   const body=document.createElement("span");body.className="clinical-row-copy";
   const strong=document.createElement("strong");strong.textContent=title;
   const small=document.createElement("small");small.textContent=subtitle;
   body.append(strong,small);
   const arrow=document.createElement("span");arrow.className="clinical-row-arrow";arrow.textContent="›";
   b.append(lead,body,arrow);b.addEventListener("click",fn);target.append(b);
 }
 function resetDraft(){
   state.parts=null;state.tab="snapshot";
   $("visitDiaText").value="";$("visitDiaEditText").value="";
   $("visitDiaComposer").hidden=true;$("visitDiaPreview").hidden=true;
   $("visitDiaPreviewText").textContent="";
   $("visitDiaEditPane").hidden=true;$("visitDiaCopyStatus").textContent="";
   $("visitDiaOpen").textContent="Σύνοψη από το Dia";
   $("visitDiaOpen").setAttribute("aria-expanded","false");
   document.querySelectorAll("[data-clinical-tab]").forEach(b=>{
     const active=b.dataset.clinicalTab==="snapshot";b.classList.toggle("selected",active);
     b.setAttribute("aria-selected",String(active));
   });
 }
 function open(row){
   if(window.CockpitStoredChart?.canLeave&&!window.CockpitStoredChart.canLeave())return;
   if(row.kind==='appointment'&&!row.patientId&&window.CockpitPatientEntry&&!window.CockpitSynthetic){
     window.CockpitVisitBrief?.open({uid:row.appointmentId,name:row.name,reason:row.reason,time:row.time,date:row.date||null,freshness:''});return;
   }
   window.CockpitStoredChart?.reset();
   if(window.CockpitStoredChart && row.patientId && !window.CockpitVisitBrief?.bookingVerification()){
     window.CockpitVisitBrief?.invalidate();
     window.CockpitStoredChart?.open(row.patientId);
     return;
   }
   state.revision++;clearTimeout(state.timer);
   resetDraft();
   state.selected=row;
   if(row.kind==="appointment")state.appointment=row;
   $("visitWorkspaceHome").hidden=true;$("visitWorkspacePatient").hidden=false;
   $("visitSelectedName").textContent=row.name;
   $("visitSelectedReason").textContent=[row.time||"",row.reason||""].filter(Boolean).join(" · ");
   $("visitSelectedSource").textContent=row.kind==="appointment"?"ΑΠΟ ΤΟ ΗΜΕΡΟΛΟΓΙΟ":
     row.kind==="recent"?"ΠΡΟΣΦΑΤΗ ΚΛΙΝΙΚΗ ΕΠΙΣΚΕΨΗ":"ΑΠΟ ΤΟ ΜΗΤΡΩΟ";
   $("visitIdentityStatus").textContent=row.patientId?"Υπάρχει κλινικός φάκελος":"Απαιτείται επιλογή φακέλου";
   $("visitIdentityNote").textContent=row.patientId ?
     "Επίλεξες υπάρχουσα προστατευμένη κλινική εγγραφή. Έλεγξε τα στοιχεία πριν από οριστική καταγραφή." :
     "Το όνομα ενός ραντεβού δεν επιβεβαιώνει τον κλινικό φάκελο. Επίλεξε τον σωστό ασθενή από το μητρώο.";
   $("visitChoosePatient").hidden=Boolean(row.patientId);
   $("visitPatientMatches").hidden=true;
   $("visitPatientSearch").setAttribute("aria-expanded","false");
   if(row.kind==="recent")window.CockpitVisitBrief?.invalidate();
   if(row.kind==="registry")window.CockpitVisitBrief?.selectPatient(row);
 }
 function purgeProtectedWorkspace(){
   // Authentication loss or account switch must clear hidden DOM, too.
   state.revision++;clearTimeout(state.timer);
   resetDraft();state.selected=null;state.appointment=null;state.briefReturnFocus=null;
   $("visitWorkspacePatient").hidden=true;$("visitWorkspaceHome").hidden=false;
   for(const id of ["visitSelectedName","visitSelectedReason","visitSelectedSource",
                    "visitIdentityStatus","visitIdentityNote"])$(id).textContent="";
   $("visitPatientSearch").value="";
   $("visitPatientSearch").setAttribute("aria-expanded","false");
   $("visitPatientMatches").replaceChildren();$("visitPatientMatches").hidden=true;
   $("visitRecentRows").replaceChildren();
   window.CockpitVisitBrief?.invalidate();
 }
 function back(){
   if(window.CockpitStoredChart?.canLeave&&!window.CockpitStoredChart.canLeave())return;
   state.revision++;clearTimeout(state.timer);
   resetDraft();state.selected=null;state.appointment=null;
   window.CockpitVisitBrief?.invalidate();
   $("visitWorkspacePatient").hidden=true;$("visitWorkspaceHome").hidden=false;
   $("visitPatientSearch").value="";$("visitPatientMatches").hidden=true;
   $("visitPatientSearch").setAttribute("aria-expanded","false");
 }
 async function recent(){
   const target=$("visitRecentRows");
   // The modern Day never displays the legacy recents rail. Legacy and
   // synthetic workspaces still own their own visible version of it.
   const dayStarting=document.readyState==="interactive" && document.querySelector?.('script[src*="/clinical-day.js"]');
   if(!window.CockpitSynthetic && (window.CockpitDay || dayStarting) &&
      new URLSearchParams(location.search).get("view")!=="patients"){
     target.replaceChildren();
     return;
   }
   if(window.CockpitStaffRole==="secretary"){
     return info(target,"Οι πρόσφατες κλινικές επισκέψεις εμφανίζονται μόνο στον γιατρό.");
   }
   // A late clinician response must not survive logout or account switch.
   const ticket=state.revision;
   try{
     const list=await get("/clinical/recent-encounters?limit=3");
     if(ticket!==state.revision||window.CockpitStaffRole==="secretary")return;
     if(!Array.isArray(list))throw Error("invalid response");
     target.replaceChildren();
     if(!list.length)return info(target,"Δεν υπάρχουν ολοκληρωμένες επισκέψεις στο μητρώο.");
     list.slice(0,3).forEach(r=>{
       const name=r.patient_display_name||"Ασθενής χωρίς καταχωρισμένο όνομα";
       const displayName=r.patient_display_name ? String(name).toLocaleLowerCase("el")
         .replace(/(^|[\s-])(\p{L})/gu,(_m,a,b)=>a+b.toUpperCase()) : name;
       // The protected projection has metadata, not a genuine clinical summary.
       // Render an explicit excerpt only if the server's reviewed read owner
       // supplies it; never relabel a generic visit type as a clinical summary.
       const excerpt=typeof r.summary_excerpt==="string"&&r.summary_excerpt.trim()
         ?r.summary_excerpt.trim():r.visit_type&&r.visit_type!=="Κλινική επίσκεψη"
           ?r.visit_type:"";
       const context=[r.encounter_date,excerpt].filter(Boolean).join(" · ");
       addRow(target,displayName,context,"↶",()=>{
         // Selecting a recent encounter from the collapsed split-width rail
         // should reveal the patient workspace instead of covering it.
         document.body?.classList?.toggle("doctor-rail-open",false);
         const railToggle=$("doctorRailToggle");
         if(railToggle)railToggle.setAttribute("aria-expanded","false");
         open({kind:"recent",name,reason:context,patientId:r.patient_id});
       });
     });
   }catch(e){
     if(ticket===state.revision&&window.CockpitStaffRole!=="secretary")
       info(target,e.status===401?"Συνδέσου για να δεις τις κλινικές επισκέψεις.":"Οι πρόσφατες κλινικές επισκέψεις δεν είναι ακόμη διαθέσιμες.");
   }
 }
 async function loadMatches(term,ticket,offset){
   const box=$("visitPatientMatches");
   try{
      const scope=window.CockpitVisitBrief?.bookingVerification();
      let rows;
      if(scope){
        const response=await fetch(clinicalURL("/clinical/calendar/visit-brief/patient-search"),{
          method:"POST",credentials:"same-origin",cache:"no-store",
          headers:{"Accept":"application/json","Content-Type":"application/json"},
          body:JSON.stringify({...scope,query:term,limit:20,offset})
        });
        if(!response.ok){
          if(response.status===401)
            window.dispatchEvent?.(new Event("clinical:unauthenticated"));
          const error=new Error("HTTP "+response.status);error.status=response.status;throw error;
        }
        rows=await response.json();
      }else{
        rows=await get("/clinical/patients?query="+encodeURIComponent(term)+"&limit=20&offset="+offset);
      }
     if(ticket!==state.revision)return;
     if(!Array.isArray(rows))throw Error("invalid results");
     if(offset===0)box.replaceChildren();
     if(!rows.length&&offset===0){info(box,"Δεν βρέθηκε ασθενής.");
       if(window.CockpitPatientEntry){const create=document.createElement('button');create.type='button';create.className='clinical-secondary';create.textContent='Δημιουργία καρτέλας';create.onclick=()=>window.CockpitPatientEntry.open({name:term});box.append(create);}return;
     }
     rows.forEach(p=>{
       const name=nameOf(p),d=p.demographics||{},birthday=d.date_of_birth||d.birth_date||d.dob||"";
       const meta=birthday?"Γέννηση: "+birthday:"Καταχωρισμένος φάκελος — επιβεβαίωσε τα στοιχεία πριν την επιλογή";
       addRow(box,name,meta,"↗",()=>{
         const prev=state.appointment;
         document.body?.classList?.toggle("doctor-rail-open",false);
         $("doctorRailToggle")?.setAttribute("aria-expanded","false");
         open({kind:"registry",name,reason:prev?prev.reason:meta,time:prev?prev.time:"",patientId:p.patient_id});
       });
     });
     if(rows.length===20){
       const more=document.createElement("button");more.type="button";
       more.className="clinical-more-results";more.textContent="Περισσότερα αποτελέσματα";
       more.addEventListener("click",()=>{more.disabled=true;more.remove();loadMatches(term,ticket,offset+rows.length);});
       box.append(more);
     }
   }catch(e){if(ticket===state.revision)info(box,e.status===401?"Απαιτείται σύνδεση.":"Η αναζήτηση δεν είναι διαθέσιμη.");}
 }
 function search(){
   clearTimeout(state.timer);
   const term=$("visitPatientSearch").value.trim(),ticket=++state.revision,box=$("visitPatientMatches");
   box.hidden=!term;
   $("visitPatientSearch").setAttribute("aria-expanded",String(Boolean(term)));
   if(!term){box.replaceChildren();return;}
   info(box,"Αναζήτηση σε όλο το υπάρχον μητρώο…");
   state.timer=setTimeout(()=>loadMatches(term,ticket,0),250);
 }
 function closeBrief(){
   $("visitBriefOverlay").hidden=true;
   window.CockpitVisitBrief?.closed();
   const opener=state.briefReturnFocus;state.briefReturnFocus=null;
   if(opener)opener.focus();
 }
 function showBrief(prefix){
   const nameNode=$(prefix+"AppointmentPatient");
   if(!nameNode.dataset.appointmentId)return;
   state.briefReturnFocus=$("visitSidebar"+prefix[0].toUpperCase()+prefix.slice(1));
   const view={
     uid:nameNode.dataset.appointmentId,name:nameNode.textContent,date:nameNode.dataset.appointmentDate||null,
     time:$(prefix+"AppointmentTime").textContent,
     reason:$(prefix+"AppointmentType").textContent,
     freshness:$("calendarNote").textContent
   };
   if(window.CockpitVisitBrief){window.CockpitVisitBrief.open(view);return;}
   // Safe booking-only compatibility preview when optional script is not loaded.
   $("visitBriefName").textContent=view.name;
   $("visitBriefWhen").textContent=view.time;
   $("visitBriefReason").textContent=view.reason;
   $("visitBriefFreshness").textContent=view.freshness;
   $("visitBriefIdentity").textContent="Δεν υπάρχει επιβεβαιωμένη κλινική σύνδεση από το ημερολόγιο. Το όνομα δεν αρκεί για πρόσβαση στον φάκελο.";
   $("visitBriefOverlay").hidden=false;
   $("visitBriefClose").focus();
 }
 function selectFromBrief(){
   const context=window.CockpitVisitBrief?.selectionContext();
   if(window.CockpitVisitBrief&&!context)return;
   const name=$("visitBriefName").textContent,reason=$("visitBriefReason").textContent,time=$("visitBriefWhen").textContent;
   closeBrief();back();
   if(context)window.CockpitVisitBrief.activateSelection(context);
   state.appointment={kind:"appointment",name,reason,time,patientId:null};
   // Home's full-registry search is central at every width; keep the rail closed.
   document.body?.classList?.toggle("doctor-rail-open",false);
   $("doctorRailToggle")?.setAttribute("aria-expanded","false");
   $("visitPatientSearch").value=name;$("visitPatientSearch").focus();search();
 }
 function parse(raw){
   const parts={snapshot:"",brief:"",detail:""},keys={"SNAPSHOT":"snapshot","VISIT BRIEF":"brief","ENCOUNTER DETAIL":"detail"};
   let active=null;const preface=[];
   String(raw).replace(/\r\n?/g,"\n").split("\n").forEach(line=>{
     const key=line.trim().replace(/^#{1,6}\s*/,"").replace(/:$/,"").trim().toUpperCase();
     if(Object.prototype.hasOwnProperty.call(keys,key)){active=keys[key];return;}
     if(active)parts[active]+=(parts[active]?"\n":"")+line;
     else preface.push(line);
   });
   if(!Object.values(parts).some(v=>v.trim()))parts.brief=preface.join("\n").trim();
   Object.keys(parts).forEach(k=>parts[k]=parts[k].trim());
   return parts;
 }
 function render(){
   const has=state.parts&&Object.values(state.parts).some(v=>v.trim());
   $("visitDiaPreview").hidden=!has;
   $("visitDiaPreviewText").textContent=has?(state.parts[state.tab]||"Δεν δόθηκε κείμενο για αυτή την ενότητα."):"";
 }
 async function copy(content,status){
   content=typeof content==="string"?content:$("visitDiaPrompt").textContent.trim();
   status=status||$("visitDiaCopyStatus");
   try{
     if(navigator.clipboard?.writeText)await navigator.clipboard.writeText(content);
     else{
       const t=document.createElement("textarea");t.value=content;document.body.append(t);t.select();
       const okay=document.execCommand("copy");t.remove();if(!okay)throw Error("copy refused");
     }
     status.textContent="Αντιγράφηκε. Επικόλλησε την οδηγία στο Dia.";return true;
   }catch(e){status.textContent="Η αντιγραφή δεν επιτράπηκε. Επίλεξε και αντέγραψε την οδηγία από το κείμενο.";return false;}
 }
 ["previous","current","next"].forEach(prefix=>{
   $("visitSidebar"+prefix[0].toUpperCase()+prefix.slice(1)).addEventListener("click",()=>showBrief(prefix));
 });
 $("visitBriefClose").addEventListener("click",closeBrief);
 $("visitBriefChoosePatient").addEventListener("click",selectFromBrief);
 $("visitBriefOverlay").addEventListener("click",e=>{if(e.target===$("visitBriefOverlay"))closeBrief();});
 document.addEventListener("keydown",e=>{
   if($("visitBriefOverlay").hidden)return;
   if(e.key==="Escape"){e.preventDefault();closeBrief();}
   if(e.key==="Tab"){
     // The modal gains two buttons after independent confirmation. Hidden
     // controls must never receive keyboard focus.
     const visible=["visitBriefClose","visitBriefChoosePatient",
       "visitBriefOpenChart","visitBriefUnlink","visitBriefPatientEntry"]
       .map($).filter(el=>el&&!el.hidden&&!el.disabled);
     if(!visible.length)return;
     const first=visible[0],last=visible[visible.length-1];
     if(e.shiftKey&&document.activeElement===first){e.preventDefault();last.focus();}
     else if(!e.shiftKey&&document.activeElement===last){e.preventDefault();first.focus();}
   }
 });
 $("visitBackHome").addEventListener("click",back);
 $("visitChoosePatient").addEventListener("click",()=>{
   $("visitWorkspacePatient").hidden=true;$("visitWorkspaceHome").hidden=false;
   $("visitPatientSearch").value=state.selected?.name||"";$("visitPatientSearch").focus();search();
 });
 $("visitPatientSearch").addEventListener("input",search);
 $("visitPatientSearch").addEventListener("keydown",e=>{if(e.key==="Escape"){$("visitPatientSearch").value="";search();}});
 $("visitDiaOpen").addEventListener("click",()=>{
   if(!state.selected)return;
   const expand=$("visitDiaComposer").hidden;
   $("visitDiaComposer").hidden=!expand;
   $("visitDiaOpen").textContent=expand?"Κλείσιμο εισαγωγής Dia":"Σύνοψη από το Dia";
   $("visitDiaOpen").setAttribute("aria-expanded",String(expand));
   if(expand)$("visitDiaText").focus();
 });
 $("visitDiaClose").addEventListener("click",()=>{
   $("visitDiaComposer").hidden=true;$("visitDiaOpen").textContent="Σύνοψη από το Dia";
   $("visitDiaOpen").setAttribute("aria-expanded","false");
 });
 $("visitDiaCopy").addEventListener("click",copy);
 $("visitDiaText").addEventListener("input",()=>{
   state.parts=$("visitDiaText").value.trim()?parse($("visitDiaText").value):null;render();
 });
 document.querySelectorAll("[data-clinical-tab]").forEach(b=>b.addEventListener("click",()=>{
   state.tab=b.dataset.clinicalTab;
   document.querySelectorAll("[data-clinical-tab]").forEach(t=>{
     const active=t===b;t.classList.toggle("selected",active);t.setAttribute("aria-selected",String(active));
   });
   render();
 }));
 $("visitDiaEdit").addEventListener("click",()=>{
   if(!state.parts)return;$("visitDiaEditPane").hidden=false;
   $("visitDiaEditText").value=state.parts[state.tab]||"";$("visitDiaEditText").focus();
 });
 $("visitDiaApplyEdit").addEventListener("click",()=>{
   if(!state.parts)return;state.parts[state.tab]=$("visitDiaEditText").value.trim();
   $("visitDiaEditPane").hidden=true;render();
 });
 // The top-right day control owns the dated schedule. Do not duplicate it
 // in the main page or perform another calendar request at startup.
 if(typeof window!=="undefined"){
   window.CockpitHome={
     copyDiaPrompt:copy,
     openAppointment(row){
       if(!row||!row.appointmentId)return;
       const home=document.getElementById("doctorMainView");
       const library=document.getElementById("doctorLibraryView");
       if(home&&library){home.hidden=false;library.hidden=true;}
       open({kind:"appointment",name:String(row.name||"Ραντεβού"),reason:String(row.reason||"Ραντεβού"),
         time:String(row.time||""),date:row.date||null,appointmentId:String(row.appointmentId),patientId:null});
     }
   };
 }
 if (typeof window !== "undefined" && typeof window.addEventListener === "function") if(typeof window!=="undefined"&&typeof window.addEventListener==="function"){
   window.addEventListener("clinical:unauthenticated",purgeProtectedWorkspace);
   window.addEventListener("clinical:authenticated",()=>{
     purgeProtectedWorkspace();
     recent();
   });
 }
 recent();
})();
