/* Protected patient workspace. The chart and Pending owners retain their own lifecycle. */
(() => {
  'use strict';
  if (window.CockpitSynthetic) return;
  const $ = id => document.getElementById(id);
  const el = (tag, cls, ...children) => {
    const node = document.createElement(tag);
    node.className = cls;
    node.append(...children.filter(x=>x!=null));
    return node;
  };
  const div = (cls,...nodes) => el('div',cls,...nodes);
  const heading=(cls,...labels)=>div(cls+' pv-label',...labels.map(text=>el('span','',text)));
  const hint = text => el('small','pv-hint',text);
  const strong = text => el('strong','',text);
  function button(text, fn, cls='pv-btn'){
    const b=el('button',cls,text);
    b.type='button'; b.onclick=fn;
    return b;
  }
  const action=(text,fn)=>button(text,fn,'pv-primary');
  function select(label, options, value){
    const s=el('select','');
    s.setAttribute('aria-label',label);
    for(const [key,text] of options)s.add(new Option(text,key,false,key===value));
    return s;
  }
  const tz='Asia/Nicosia';
  const iso=d=>new Intl.DateTimeFormat('en-CA',{timeZone:tz,year:'numeric',month:'2-digit',day:'2-digit'}).format(d);
  const day=()=>iso(new Date());
  const fmt=d=>d && Number.isFinite(Date.parse(d))?new Intl.DateTimeFormat('el-GR',{dateStyle:'medium',timeZone:tz}).format(new Date(d)):'';
  const norm=s=>String(s||'').normalize('NFD').replace(/\p{M}/gu,'').toLowerCase().replace(/ς/g,'σ').trim();
  const labels={open:'Ανοιχτή',awaiting_patient:'Από ασθενή',awaiting_result:'Αναμονή αποτελέσματος',resolved:'Ολοκληρώθηκε',cancelled:'Ακυρώθηκε'};
  const active=x=>['open','awaiting_patient','awaiting_result'].includes(x.status);
  const card=(title,...body)=>el('section','pv-card',el('h3','',title),...body);
  const pair=(a,b)=>div('pv-pair',strong(a),div('',b||'Δεν καταγράφηκε'));
  const tel=n=>n?' · •••• '+n:'';
  let epoch=0, controller=new AbortController(), liveChart, registry, busy=false;
  async function api(path,body){
    const signal=controller.signal;
    const r=await fetch('/clinical'+path,{credentials:'same-origin',cache:'no-store',signal,
      ...(body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})});
    if(!signal.aborted && [401,403].includes(r.status))window.dispatchEvent(new Event('clinical:unauthenticated'));
    if(!r.ok)throw Error(String(r.status));
    return r.json();
  }
  const area=new URLSearchParams(location.search).get("view");
  if(["calls","notion"].includes(area)){
    const shell=$("doctorPopover"),kind=area==="calls"?"doctorCallsButton":"doctorNotionButton";
    shell.setAttribute("role","region");
    const openArea=()=>{
      if(shell.hidden)$(kind).click();
      if(area==="calls" && !$("pvRequestLink")){
        const a=el("a","pv-link","Όλα τα αιτήματα και ενέργειες →");
        a.href="/static/cockpit/patient-requests/";a.id="pvRequestLink";
        $("doctorPopoverTitle").after(a);
      }
    };
    document.body.classList.add("pv-"+area);
    window.addEventListener("clinical:authenticated",openArea);
    openArea();
    $("doctorPopoverClose").addEventListener("click",()=>location.assign("/static/cockpit/?view=day"));
  }
  const isRegistry=new URLSearchParams(location.search).get('view')==='patients';
  let scope='all', order='priority', term='', topic='', visible=40, load=0;
  if(isRegistry){
    registry=el('section','pv pv-reg');
    registry.id='patientRegistry';
    $('visitWorkspaceHome').prepend(registry);
    $('visitBackHome').textContent='← Μητρώο ασθενών';
  }
  async function refresh(){
    if(!registry)return;
    if(window.CockpitStaffRole==='secretary'){registry.replaceChildren(hint('Το κλινικό μητρώο διατίθεται μόνο στον γιατρό.'));return;}
    const ticket=++load;
    registry.replaceChildren(hint('Φόρτωση μητρώου…'));
    const [list,...dates]=await Promise.allSettled([api('/patients-v2'),api('/patients-v2/agenda'),
      api('/patients-v2/agenda?tomorrow=true')]);
    if(ticket!==load)return;
    const again=button('Ανανέωση',refresh);
    if(!Array.isArray(list.value)){
      registry.replaceChildren(hint('Το μητρώο δεν είναι διαθέσιμο.'),again);return;
    }
    const rows=list.value;
    const index=new Map(rows.map(p=>[p.id,p]));
    const orphan=[],errors=[];
    rows.forEach(p=>{p.slots=[];p.tasks.sort((a,b)=>(a.due||'9999').localeCompare(b.due||'9999'));});
    dates.forEach(({value},i)=>{
      if(!Array.isArray(value?.slots)){errors.push(i?'αύριο':'σήμερα');return;}
      for(const slot of value.slots){
        slot.scope=i?'tomorrow':'today';
        if(slot.patient && index.has(slot.patient))index.get(slot.patient).slots.push(slot);
        else orphan.push(slot);
      }
    });
    const waiting=t=>t.status==='awaiting_result'||t.status==='awaiting_patient';
    const conflict=p=>p.slots.some(s=>p.slots.filter(t=>s.date===t.date).length>1);
    const late=t=>t.due&&t.due<day();
    const priority=p=>conflict(p)||p.tasks.some(late)?0:p.tasks.some(t=>!waiting(t))?1:p.tasks.length?2:3;
    const matches={
      all:p=>true,today:p=>p.slots.some(s=>s.scope==='today'),tomorrow:p=>p.slots.some(s=>s.scope==='tomorrow'),
      attention:p=>priority(p)===0,
      review:p=>p.slots.some(s=>s.review)||p.next_day||p.tasks.some(t=>/επανελεγχ|follow.?up|review/.test(norm(t.kind))),
      waiting:p=>p.tasks.some(waiting),open:p=>p.tasks.length>0
    };
    const filters={all:'Όλοι',today:'Σήμερα',tomorrow:'Αύριο',attention:'Προσοχή',review:'Για επανέλεγχο',waiting:'Αναμονή',open:'Εκκρεμότητες'};
    const help={attention:'Πολλαπλές κρατήσεις την ίδια ημέρα ή παρέλευση προθεσμίας. Χρειάζεται έλεγχος πριν από οποιαδήποτε ενέργεια.',
      review:'Ραντεβού με σήμανση επανεξέτασης, ημερομηνία επόμενης επαφής στο πλάνο ή ανοιχτή εργασία επανελέγχου. Το πλάνο δεν επιβεβαιώνει κράτηση.',
      waiting:'Αναμένεται απάντηση ή αποτέλεσμα. Η ημερομηνία αφορά τον έλεγχο της εκκρεμότητας.',
      today:'Σημερινά ραντεβού με επιβεβαιωμένο φάκελο.',tomorrow:'Αυριανά ραντεβού με επιβεβαιωμένο φάκελο.'};
    const search=el('input','');search.type='search';search.autocomplete='off';search.value=term;
    search.placeholder='Όνομα, γέννηση, 4 τελευταία ψηφία…';search.setAttribute('aria-label','Αναζήτηση στο μητρώο');
    const kinds=new Map(Object.entries({test:'Εξέταση',result:'Αποτέλεσμα',document:'Έγγραφο',follow_up:'Επανέλεγχος',referral:'Παραπεμπτικό',other:'Λοιπά'}));
    const choices=[...new Set(rows.flatMap(p=>p.tasks.map(t=>t.kind||'Προσωπική εργασία')))];
    if(!choices.includes(topic))topic='';
    const types=select('Θέμα εργασίας',[['','Όλα τα θέματα εργασιών'],...choices.map(x=>[x,kinds.get(x)||x])],topic);
    const sort=select('Ταξινόμηση',[['priority','Προτεραιότητα'],['name','Επώνυμο Α–Ω'],['last','Τελευταία επίσκεψη'],['time','Ώρα ραντεβού'],['due','Προθεσμία εργασίας']],order);
    const chips=div('pv-inline'), content=div(''), unresolved=el('details','pv-unlinked');
    const open=(p,tab)=>{if(!busy){desired=tab;desiredAssignment=null;window.CockpitStoredChart.open(p.id);}};
    const recent=[...rows].filter(p=>p.last).sort((a,b)=>b.last.localeCompare(a.last)).slice(0,3);
    const recents=div('pv-inline',hint('Πρόσφατοι'),...recent.map(p=>button(p.name+(p.dob?' · '+fmt(p.dob):tel(p.phone)),()=>open(p),'pv-link')));
    registry.replaceChildren(div('pv-between',el('h1','','Ασθενείς'),div('pv-inline',search,again,
      action('＋ Νέος ασθενής',()=>window.CockpitPatientEntry.open({name:search.value})))),
      div('pv-between',recent.length?recents:null,unresolved),
      ...(errors.length?[div('pv-warn','Μη διαθέσιμο πρόγραμμα για '+errors.join(' και ')+'. Η εικόνα είναι μερική.')]:[]),
      div('pv-card pv-list',div('pv-between',chips,div('pv-inline',types,sort)),content));
    function paint(){
      const inDay=s=>!['today','tomorrow'].includes(scope)||s.scope===scope;
      const slots=p=>p.slots.filter(inDay);
      const time=p=>slots(p).map(s=>s.date+s.time)[0]||'9999';
      const tasks=p=>p.tasks.filter(t=>(scope!=='waiting'||waiting(t))&&(!topic||(t.kind||'Προσωπική εργασία')===topic));
      const due=p=>tasks(p)[0]?.due||'9999';
      const surname=p=>p.name.trim().split(/\s+/).at(-1);
      const byName=(a,b)=>surname(a).localeCompare(surname(b),'el')||a.name.localeCompare(b.name,'el');
      const compare={name:byName,time:(a,b)=>time(a).localeCompare(time(b)),last:(a,b)=>(b.last||'').localeCompare(a.last||''),
        due:(a,b)=>due(a).localeCompare(due(b)),priority:(a,b)=>priority(a)-priority(b)||due(a).localeCompare(due(b))};
      const found=rows.filter(p=>(!topic||tasks(p).length)&&norm(term).split(/\s+/).every(w=>
        norm([p.name,p.dob,p.dob?.split('-').reverse().join('/'),p.phone,p.reason,...p.tasks.map(t=>t.text)].join(' ')).includes(w)));
      const filtered=found.filter(matches[scope]).sort((a,b)=>compare[order](a,b)||byName(a,b));
      const missing=orphan.filter(inDay);
      unresolved.hidden=!missing.length;
      unresolved.replaceChildren(el('summary','','Προς ταυτοποίηση · '+missing.length),
        ...missing.map(s=>div('pv-between',s.name+' · '+fmt(s.date)+' '+s.time,
          s.ambiguous?hint('Ασαφής κράτηση · έλεγχος στο ημερολόγιο'):button('Έλεγχος σύνδεσης',()=>window.CockpitVisitBrief.open(s)))));
      chips.replaceChildren(...Object.entries(filters).map(([k,t])=>{
        const count=dates[k==='today'?0:1]?.value?.slots||!['today','tomorrow'].includes(k)?found.filter(matches[k]).length:'—';
        const b=button(t+' '+count,()=>{scope=k;visible=40;sort.value=order=['today','tomorrow'].includes(k)?'time':k==='waiting'?'due':'priority';paint();},'pv-pill');
        b.setAttribute('aria-pressed',String(k===scope));return b;
      }));
      content.replaceChildren(hint(help[scope]||(order==='priority'?'Πρώτα όσα χρειάζονται προσοχή, μετά οι ενεργές εργασίες, οι αναμονές και οι υπόλοιποι φάκελοι.':'Φάκελοι · '+filtered.length)),
        heading('pv-row','Ασθενής · Γέννηση','Κλινικό θέμα · Επίσκεψη','Επόμενη ενέργεια','Ραντεβού'));
      for(const p of filtered.slice(0,visible)){
        const task=tasks(p)[0], clash=conflict(p)&&scope!=='waiting', entries=slots(p);
        const reason=p.reason|| (p.last?'Χωρίς δομημένη σύνοψη':'Χωρίς καταγεγραμμένη επίσκεψη');
        const b=button(div('pv-ident',el('span','pv-avatar',p.name.split(/\s+/).slice(0,2).map(s=>s[0]).join('')),
          div('',strong(p.name),hint((fmt(p.dob)||'Χωρίς ημερομηνία γέννησης')+tel(p.phone)))),()=>open(p),'pv-name');
        const job=clash?'Έλεγχος κρατήσεων':task?.text||'Προετοιμασία';
        const assignment=task?.personal&&task.owner==='Γραμματεία'?task:!task?.personal&&task?.responsible_role==='secretary'?task.assignment||{}:null;
        const next=button(div('',strong(job),hint(clash?p.slots.map(s=>fmt(s.date)+' '+s.time).join(' · '):
          [task?.owner||labels[task?.status],fmt(task?.due),tasks(p).length>1?'+'+(tasks(p).length-1)+' ακόμη':''].filter(Boolean).join(' · ')),
          assignment?hint(task.assignment_storage_ready===false?'Στοιχεία ανάθεσης μη διαθέσιμα':window.CockpitAssignments.metadata(assignment)):null,
          assignment?.instructions?hint('Οδηγίες · '+assignment.instructions):null),
          ()=>clash?window.CockpitVisitBrief.open(p.slots.find(s=>p.slots.filter(t=>s.date===t.date).length>1)):open(p,task?'todo':'review'),'pv-link');
        content.append(div('pv-row'+(clash||task&&late(task)?' pv-hot':''),b,div('',reason,hint(fmt(p.last)),
          scope==='review'&&p.next_day?hint('Πλάνο · '+fmt(p.next_day)):null),next,
          entries.length?div('pv-slots',...entries.map(s=>button((s.scope==='today'?'Σήμερα':'Αύριο')+' · '+s.time,()=>window.CockpitVisitBrief.open(s),'pv-link'))):hint(errors.length?'Μερική ενημέρωση':'—')));
      }
      if(!filtered.length)content.append(div('pv-empty','Δεν βρέθηκαν φάκελοι με αυτά τα κριτήρια.'));
      content.append(div('pv-between',hint(Math.min(visible,filtered.length)+' από '+filtered.length),
        visible<filtered.length?button('Περισσότεροι',()=>{visible+=40;paint();}):null,
        button('Καθαρισμός',()=>{search.value=term=types.value=topic='';scope='all';sort.value=order='priority';visible=40;paint();},'pv-link')));
    }
    search.oninput=()=>{term=search.value;visible=40;paint();};
    sort.onchange=()=>{order=sort.value;paint();};
    types.onchange=()=>{topic=types.value;visible=40;paint();};
    paint();
  }
  let desired, desiredAssignment;
  window.CockpitDeskTasks=(id,taskId)=>{
    if(!id||busy||window.CockpitStaffRole==='secretary'||window.CockpitStoredChart?.canLeave?.()===false)return;
    desired='todo';desiredAssignment=taskId||null;window.CockpitStoredChart.open(id);
  };
  function clear(){
    epoch++;load++;controller.abort();controller=new AbortController();
    liveChart=null;busy=false;
    $('cxAvatar')?.remove();
    $('pvReminders')?.remove();
    document.querySelectorAll('dialog.pv').forEach(d=>d.remove());
  }
  if(isRegistry)refresh();
  function purge(){
    clear();desired=null;desiredAssignment=null;scope='all';term=topic='';order='priority';visible=40;
    registry?.replaceChildren(button('Σύνδεση για πρόσβαση στο μητρώο',()=>window.dispatchEvent(new Event('clinical:request-login'))));
  }
  window.addEventListener('clinical:unauthenticated',purge);
  window.addEventListener('clinical:authenticated',()=>{purge();refresh();});
  $('visitBackHome').addEventListener('click',()=>{if(!$('visitWorkspaceHome').hidden)refresh();});
  window.addEventListener('focus',()=>{if(registry&&!$('visitWorkspaceHome').hidden&&!registry.contains(document.activeElement)&&!document.querySelector('dialog[open]'))refresh();});


  const facts=(v,...keys)=>keys.flatMap(k=>(v?.[k]||[]).map(x=>x.text)).filter(Boolean).join('\n');
  const plan=v=>[facts(v,'decisions','recommendations','follow_up'),v?.next_contact?.purpose,fmt(v?.next_contact?.when)].filter(Boolean).join('\n');
  const title=v=>v?.clinical&&!v.clinical.reason_is_unspecified?v.clinical.reason_for_visit?.text||'':'Μη διαθέσιμος λόγος επίσκεψης';
  const names={ca:'Ασβέστιο',phosphate:'Φώσφορος',vitamin_d:'25-OH Vit D',pth:'PTH',creatinine:'Κρεατινίνη',egfr:'eGFR',
    urea:'Ουρία',total_alp:'ALP',magnesium:'Μαγνήσιο',ctx:'CTX',p1np:'P1NP',bone_alp:'Οστική ALP',osteocalcin:'Οστεοκαλσίνη',
    glucose:'Γλυκόζη',hba1c:'HbA1c',tsh:'TSH',ft4:'FT4',esr:'ΤΚΕ',crp:'CRP',testosterone:'Τεστοστερόνη',fsh:'FSH',
    estradiol:'Οιστραδιόλη',cortisol:'Πρωινή κορτιζόλη',urine_ca_24h:'Ασβέστιο ούρων 24ώρου'};
  const number=x=>x.toLocaleString('el-GR',{maximumFractionDigits:6});
  function series(state){
    const map=new Map();
    function add(label,unit,date,raw,origin,id){
      if(raw==null||raw===''||typeof raw==='object')return;
      const key=JSON.stringify([label,unit]);
      if(!map.has(key))map.set(key,{label,unit,key,values:[]});
      const str=String(raw).trim().replace(',','.');
      const value=/^-?\d+(\.\d+)?$/.test(str)&&Number.isFinite(Number(str))?Number(str):null;
      map.get(key).values.push({date,value,raw:String(raw),origin,id});
    }
    for(const lab of state.labs)for(const [k,v] of Object.entries(lab.values)){
      if(k==='btm_context'||k.endsWith('_unit')||!v&&v!==0)continue;
      const unit=String(v?.unit||lab.values[k+'_unit']||'').trim();
      add(Object.hasOwn(names,k)?names[k]:k.replaceAll('_',' '),unit,lab.date,v?.value??v,'Εργαστηριακή καταγραφή',lab.stamp);
    }
    for(const m of state.entries.filter(x=>x.kind==='measurement'))add(m.text,m.unit,m.day,m.value,m.origin,m.id);
    for(const r of map.values()){
      r.values.sort((a,b)=>a.date.localeCompare(b.date));
      r.last=r.values.at(-1);r.prev=r.values.at(-2);
      r.ok=!!r.unit&&r.values.length>=2&&r.values.every((v,i)=>v.value!=null&&fmt(v.date)&&(!i||r.values[i-1].date!==v.date));
      if(r.ok)r.delta=Number((r.last.value-r.prev.value).toFixed(6));
    }
    return [...map.values()];
  }
  function graph(r){
    const vals=r.values;
    if(!r.ok)return hint(!r.unit?'Δεν αναφέρεται μονάδα. Δεν γίνεται αριθμητική σύγκριση.':
      vals.length<2?'Μία μέτρηση · δεν προκύπτει μεταβολή.':'Υπάρχουν μη αριθμητικές τιμές ή πολλαπλές τιμές την ίδια ημέρα. Έλεγξε τις πηγές.');
    const area=div('pv-scroll');
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    const width=Math.max(450,vals.length*106);
    svg.setAttribute('viewBox','0 0 '+width+' 185');svg.style.minWidth=width+'px';
    svg.setAttribute('role','img');svg.setAttribute('aria-label',r.label+' · '+r.unit);
    const ys=vals.map(x=>x.value),lo=Math.min(...ys),hi=Math.max(...ys);
    const point=(v,i)=>[58+(width-116)*i/(vals.length-1),140-98*(v.value-lo)/(hi-lo||1)];
    const draw=(name,attrs,text)=>{
      const x=document.createElementNS(svg.namespaceURI,name);
      for(const [k,v] of Object.entries(attrs))x.setAttribute(k,v);
      if(text)x.textContent=text;svg.append(x);
    };
    for(let i=0;i<4;i++)draw('path',{d:'M16 '+(39+i*34)+' H'+(width-16),stroke:'#d7e5e3','stroke-dasharray':'4 4'});
    draw('polyline',{points:vals.map(point).join(' '),fill:'none',stroke:'#0b796d','stroke-width':3});
    vals.forEach((v,i)=>{
      const [x,y]=point(v,i);
      draw('circle',{cx:x,cy:y,r:5,stroke:'#087568',fill:'white','stroke-width':3});
      draw('text',{x,y:y-14},number(v.value));draw('text',{x,y:174},fmt(v.date));
    });
    area.append(svg);requestAnimationFrame(()=>area.scrollLeft=area.scrollWidth);
    return area;
  }
  function mount(data,ui){
    const id=data.patient_id,ticket=epoch,latest=data.visits[0],v=latest?.clinical;
    const valid=()=>ticket===epoch&&ui.overview.isConnected;
    const base='/patient/'+encodeURIComponent(id);
    const path=base+'/workspace';
    const tabs=div('pv pv-tabs'),body=div('pv'),status=div('pv pv-status');
    status.setAttribute('role','status');
    let tab=desired||'overview',selected=0,key,state=null,aiBusy=false;
    const requestedAssignment=desiredAssignment;desired=null;desiredAssignment=null;
    const top=ui.overview;
    const old=[...top.children].filter(x=>!x.classList.contains('patient-chart-heading'));
    top.querySelector('.patient-chart-heading').after(tabs,status,body);
    top.classList.add('pv-ready');
    const events=kind=>(state?.entries||[]).filter(r=>r.kind===kind);
    const current=(r,visit=latest)=>r.visit===(visit?.encounter_id||'')&&r.revision===(visit?.revision||0);
    const questionKey=text=>String(text||'').normalize('NFC').toLowerCase().trim().replace(/\s+/gu,' ').replace(/[?;]+$/u,'').trim();
    function questions(){
      const originals=new Map(),values=new Map(),seen=new Set();
      for(const q of saved)originals.set(questionKey(q.text),q);
      for(const e of state.entries){
        if(!current(e))continue;
        if(e.kind==='ai_review'){
          for(const q of e.suggestions){
            const key=questionKey(q.text);
            if(!originals.has(key)&&matchesSource(q))originals.set(key,q);
          }
        }
        if(!['keep','dismiss','restore'].includes(e.kind))continue;
        const source=e.source||e.id;
        const original=values.get(source)?.original||e.proposal||e.text;
        values.set(source,{...e,source,original,advice:originals.get(questionKey(original))});
      }
      const rows=[...values.values()];
      // Only a root decision and its current wording can cover a pending question.
      for(const row of rows){
        seen.add(questionKey(row.original));
        if(row.kind!=='dismiss')seen.add(questionKey(row.text));
      }
      for(const [key,advice] of originals)if(!seen.has(key))rows.push({kind:'pending',text:advice.text,advice});
      return rows;
    }
    function kept(){
      const unique=new Map();
      for(const x of questions())if(x.kind==='keep')unique.set(questionKey(x.text),x);
      return [...unique.values()];
    }
    const show=(k)=>{tab=k;paint();tabs.scrollIntoView({block:'nearest'});};
    const compatible=s=>s.patient_id===id&&s.visit===(latest?.encounter_id||'')&&s.revision===(latest?.revision||0);
    const reload=()=>{desired=tab;window.CockpitStoredChart.open(id);};
    function stale(){
      state=null;paint();
      status.replaceChildren('Η ενημέρωση δεν επιβεβαιώθηκε. Έλεγξε ξανά τον φάκελο πριν από νέα καταχώριση. ',button('Ανανέωση φακέλου',reload));
    }
    async function save(change){
      if(!valid()||!state||busy)return;
      if(change.kind==='keep'&&kept().some(x=>x.source!==change.source&&questionKey(x.text)===questionKey(change.text))){
        status.textContent='Αυτό το σημείο είναι ήδη επιλεγμένο. Δεν έγινε δεύτερη καταχώριση.';
        return;
      }
      busy=true;paint();
      try{
        const result=await api(path,{request_id:crypto.randomUUID(),version:state.version,visit:state.visit,revision:state.revision,...change});
        if(!valid())return;
        if(!compatible(result)){stale();return;}
        if(change.kind==='problem_rename'&&confirmedOnly&&problemFor(filter)?.id===change.problem_id)filter=change.text.trim();
        state=result;status.textContent='Αποθηκεύτηκε στον φάκελο.';
        if(['task','task_update','done'].includes(change.kind))window.dispatchEvent(new Event('cockpit:chart-assignments-changed'));
      }catch{if(valid())stale();}
      finally{if(valid()){busy=false;if(state)paint();}}
    }
    function edit(kind,label,init={},source=''){
      if(!state||!valid()||busy)return;
      const form=el('form','pv-form',el('h3','',label),hint([data.demographics.full_name,fmt(data.demographics.dob)].filter(Boolean).join(' · ')));
      const dialog=el('dialog','pv pv-modal',form);
      function field(key,title,value='',type='textarea',required=true){
        const x=Array.isArray(type)?select(title,type.map(k=>[k,k||'Δική μου ενέργεια']),value):el(type==='textarea'?'textarea':'input','');
        if(x.tagName==='INPUT')x.type=type;
        x.name=key;x.required=required;x.value=value;x.autocomplete='off';
        if(x.tagName==='TEXTAREA')x.maxLength=2000;
        form.append(el('label','',title,x));return x;
      }
      const m=kind==='measurement';
      if(m){
        field('text','Παράμετρος και ανατομική θέση',init.label,'text').maxLength=100;
        field('unit','Μονάδα',init.unit,'text').maxLength=32;
        const val=field('value','Τιμή','','text');val.inputMode='decimal';val.pattern='-?[0-9]{1,8}([.,][0-9]{1,6})?';
        field('day','Ημερομηνία',day(),'date').max=day();
        field('origin','Πηγή','Ιατρείο',['Ιατρείο','Αναφορά ασθενούς','Εργαστήριο','Πόρισμα']);
      }else if(kind==='problem_rename'){
        field('text','Ονομασία προβλήματος',init.name,'text').maxLength=100;
      }else if(kind==='problem_link'){
        form.append(hint('Επίσκεψη · '+fmt(init.date)));
        const input=field('text','Πρόβλημα','','text');
        input.maxLength=100;
        const choices=el('datalist','');
        choices.id='pv-problem-choices';
        for(const text of init.topics)choices.append(new Option(text,text));
        input.setAttribute('list',choices.id);form.append(choices);
        const module=field('module_id','Εξειδικευμένο module','','text',false);
        const options=select('Εξειδικευμένο module',[['','Χωρίς module'],['osteoporosis','Οστεοπόρωση · Module 01']],'');
        options.name=module.name;
        module.replaceWith(options);
        input.oninput=()=>{
          const known=problems().find(p=>topicKey(p.name)===topicKey(input.value));
          options.disabled=!!known;
          options.value=known?.module_id||'';
        };
      }else{
        const prefix=kind==='assessment'?init.text:'';
        if(prefix)form.append(hint(prefix));
        field('text',kind==='review'?'Τι πήγε καλά και τι θα άλλαζα':label,prefix?'':init.text||'').maxLength=2000-prefix.length;
        if(kind==='task'){
          field('day','Ημερομηνία ελέγχου',day(),'date',false);
          const waiting=field('waiting','Αναμονή από',init.waiting||'',['','Ασθενής','Κέντρο','Γραμματεία','Συνάδελφος'],false);
          const fields=assignmentFields(form,{});
          const sync=()=>{fields.hidden=waiting.value!=='Γραμματεία';fields.querySelectorAll('select,textarea').forEach(x=>x.disabled=fields.hidden);};
          waiting.onchange=sync;sync();
        }
      }
      const submit=el('button','pv-primary','Αποθήκευση');submit.type='submit';
      form.append(div('pv-inline',submit,button('Ακύρωση',()=>dialog.close())));
      dialog.onclose=()=>dialog.remove();
      form.onsubmit=e=>{
        e.preventDefault();
        const values=Object.fromEntries(new FormData(form));
        if(!values.text.trim())return;
        if(kind==='task'){
          values.day=values.day||null;
          if(values.waiting==='Γραμματεία'){
            values.task_category=values.task_category||null;values.task_priority=values.task_priority||null;
          }
        }
        if(kind==='problem_link'){
          const key=topicKey(values.text);
          if(init.linked.some(name=>topicKey(name)===key)){
            form.elements.text.setCustomValidity('Το πρόβλημα συνδέεται ήδη με την επίσκεψη.');
            form.elements.text.reportValidity();
            form.elements.text.oninput=()=>form.elements.text.setCustomValidity('');
            return;
          }
          values.text=init.topics.find(name=>topicKey(name)===key)||values.text.trim().replace(/\s+/gu,' ');
        }
        if(kind==='problem_link'){
          const existing=problems().find(p=>topicKey(p.name)===topicKey(values.text));
          if(existing){values.problem_id=existing.id;delete values.module_id;}
        }
        if(kind==='problem_rename')values.problem_id=init.id;
        if(kind==='assessment')values.text=init.text+values.text.trim();
        if(kind==='keep'&&init.proposal)values.proposal=init.proposal;
        if(m)values.value=values.value.replace(',','.');
        dialog.close();save({kind,source,...values});
      };
      document.body.append(dialog);dialog.showModal();
    }
    function assignmentFields(form,item){
      const area=el('fieldset','pv-assignment-fields');
      area.append(el('legend','','Στοιχεία ανάθεσης'));
      const values=window.CockpitAssignments;
      function choice(name,label,options,value){
        const input=select(label,[['','Δεν έχει οριστεί'],...Object.entries(options)],value||'');input.name=name;
        area.append(el('label','',label,input));
      }
      choice('task_category','Κατηγορία',values?.categories||{},item.task_category);
      choice('task_priority','Προτεραιότητα',values?.priorities||{},item.task_priority);
      const note=el('textarea','');note.name='instructions';note.maxLength=2000;note.value=item.instructions||'';
      area.append(el('label','','Οδηγίες',note),hint('Τοπική ανάθεση · δεν αποστέλλεται στην τηλεφωνική υπηρεσία.'));
      form.append(area);return area;
    }
    function editAssignment(item){
      if(!state||!valid()||busy||item.status!=='open')return;
      const form=el('form','pv-form',el('h3','','Στοιχεία ανάθεσης'),strong(item.text));
      const dialog=el('dialog','pv pv-modal',form);assignmentFields(form,item);
      const submit=el('button','pv-primary','Αποθήκευση');submit.type='submit';
      form.append(div('pv-inline',submit,button('Ακύρωση',()=>dialog.close())));
      form.onsubmit=e=>{
        e.preventDefault();const values=Object.fromEntries(new FormData(form));
        values.task_category=values.task_category||null;values.task_priority=values.task_priority||null;
        dialog.close();save({kind:'task_update',source:item.id,...values});
      };
      dialog.onclose=()=>dialog.remove();document.body.append(dialog);dialog.showModal();
    }
    function results(){
      const rows=series(state),r=rows.find(x=>x.key===key)||rows[0];
      const add=button('＋ Νέα μέτρηση',()=>edit('measurement','Νέα μέτρηση'));
      const tracking=exams().length?card('Πορεία εξετάσεων',...exams().map(examRow)):null;
      if(!r)return div('pv-stack',tracking,card('Εξετάσεις',hint('Δεν βρέθηκαν αναγνώσιμες μετρήσεις.'),add));
      const table=card('Αποτελέσματα',add,heading('pv-values','Παράμετρος','Προηγούμενη','Τελευταία','Διαφορά'));
      for(const t of rows){
        const val=x=>x?div('',x.raw,hint(fmt(x.date))):div('','—');
        const b=button(strong(t.label+' '+t.unit),()=>{key=t.key;paint();},'pv-values');
        b.append(val(t.prev),val(t.last),strong(t.ok?(t.delta>0?'+':'')+number(t.delta):'—'));
        b.setAttribute('aria-pressed',String(t===r));table.append(b);
      }
      const log=el('details','',el('summary','','Όλες οι καταγραφές · '+r.values.length));
      for(const x of [...r.values].reverse())log.append(pair(fmt(x.date),x.raw+' '+r.unit+' · '+x.origin));
      const info=r.label+' · '+r.last.raw+' '+r.unit+' · '+fmt(r.last.date);
      const assessments=events('assessment').filter(e=>r.values.some(x=>x.id===e.source)&&e.text.startsWith(r.label+' · '));
      const trend=r.ok?(r.delta>0?'Αύξηση':r.delta<0?'Μείωση':'Αμετάβλητη τιμή')+' από '+r.prev.raw+' σε '+r.last.raw+' '+r.unit+
        '. Έλεγξε τη συγκρισιμότητα των μετρήσεων και τη σημασία της μεταβολής.':'';
      return div('pv-stack',tracking,div('pv-grid',table,card(r.label+' · '+(r.unit||'Μονάδα άγνωστη'),graph(r),hint(r.last.origin+' · '+fmt(r.last.date)),
        trend?div('pv-note',trend):null,log,
        div('pv-inline',button('Νέα τιμή',()=>edit('measurement','Νέα τιμή',r)),
          button('Ιατρική εκτίμηση',()=>edit('assessment','Ιατρική εκτίμηση',{text:info+'\n'},r.last.id)),
          button('Προσθήκη στον επανέλεγχο',()=>edit('keep','Τι να ελέγξω',{text:info+' — '}))),
        ...assessments.reverse().map(x=>pair(fmt(x.at),x.text)))));
    }
    const outstanding=()=>events('task').filter(t=>!events('done').some(x=>x.source===t.id));
    function tasks(){
      return card('Εκκρεμότητες',state?button('＋ Προσωπική εργασία',()=>edit('task','Εργασία φακέλου')):null,
        state?button('Κλήση για ραντεβού',()=>edit('task','Αναμονή από Γραμματεία · Χωρίς αυτόματη κλήση',
          {waiting:'Γραμματεία',text:'Τηλεφωνική επικοινωνία για ραντεβού επανεξέτασης'})):null,
        ...data.pending.filter(active).sort((a,b)=>{
          const visit=t=>Number(['visit','next_visit'].includes(t.lifecycle?.worklist?.mode));
          return visit(b)-visit(a);
        }).map(t=>{
          const note=window.CockpitWorklist?.routeLabel?.(t.lifecycle?.worklist)||'';
          const assignment=t.responsible_role==='secretary'?t.lifecycle?.assignment||{}:null;
          return div('pv-line',button(t.description,()=>ui.pending(t),'pv-link'),
            hint([note,labels[t.status],t.review_date?'Προθεσμία '+fmt(t.review_date):''].filter(Boolean).join(' · ')),
            assignment?hint(t.checkpoint_storage_ready===false?'Στοιχεία ανάθεσης μη διαθέσιμα':window.CockpitAssignments.metadata(assignment)):null,
            assignment?.instructions?hint('Οδηγίες · '+assignment.instructions):null,
            assignment?button('Στοιχεία ανάθεσης',()=>{if(window.CockpitStoredChart.canLeave())window.CockpitHomeAttentionNavigation.obligations(t.pending_id);}):null);
        }),
        ...outstanding().map(x=>{
          const assignment=state.assignments?.find(a=>a.id===x.id);
          const row=div('pv-line',strong(x.text),hint((x.waiting||'Δική μου ενέργεια')+' · '+fmt(x.day)),
            assignment?hint(window.CockpitAssignments.metadata(assignment)):null,
            assignment?.instructions?hint('Οδηγίες · '+assignment.instructions):null,
            assignment?button('Στοιχεία ανάθεσης',()=>editAssignment(assignment)):null,
            button('Ολοκλήρωση',()=>save({kind:'done',source:x.id})));
          if(assignment){row.dataset.assignmentId=x.id;if(x.id===requestedAssignment)row.classList.add('pv-assignment-selected');}
          return row;
        }),
        !outstanding().length&&!data.pending.some(active)?hint(state?'Καμία ενεργή εργασία.':'Φόρτωση συμπληρωματικών εργασιών…'):null);
    }
    const visits=data.visits;
    const obligations=top.querySelector('.patient-chart-obligations');
    if(obligations && visits.length>1){
      const extra=el('details','cx-obligations',el('summary','pv-link','Υποχρεώσεις και ενέργειες ανά επίσκεψη'));
      extra.open=ui.obligationsOpen||!!obligations.querySelector('details[open]');
      obligations.before(extra);
      extra.append(obligations);
    }
    const name=$('visitSelectedName');
    $('cxAvatar')?.remove();
    const avatar=div('cx-avatar',name.textContent.trim().split(/\s+/).slice(0,2).map(w=>w[0]).join('').toUpperCase());
    avatar.id='cxAvatar';avatar.setAttribute('aria-hidden','true');
    name.closest('.clinical-visit-identity').prepend(avatar);
    const prep=div('cx-prep');
    const prepRecords=[];
    function renderPreparation(){
      for(const {detail,section,target_date} of prepRecords){
        const binding=events('booking_problem').reverse().find(x=>x.source===detail.context);
        const problem=problems().find(p=>p.id===binding?.problem_id);
        const relevant=problem?visits.find(x=>problem.visits.includes(x.encounter_id)&&x.date<target_date):null;
        const eligible=problems().filter(p=>p.visits.some(id=>visits.some(x=>x.encounter_id===id&&x.date<target_date)));
        const selector=select('Πρόβλημα ραντεβού',[['','Επιλογή προβλήματος'],...eligible.map(p=>[p.id,p.name])],problem?.id||'');
        selector.disabled=busy||!state;
        const bind=button('Σύνδεση με ραντεβού',()=>{
          const choice=eligible.find(p=>p.id===selector.value);
          if(choice&&valid())save({kind:'booking_problem',source:detail.context,text:choice.name,problem_id:choice.id});
        });
        bind.disabled=!selector.value||selector.value===problem?.id||busy;
        selector.onchange=()=>{bind.disabled=!selector.value||selector.value===problem?.id||busy;};
        const previous=relevant?button('Τελευταία σχετική επίσκεψη · '+fmt(relevant.date),()=>ui.visit(relevant),'pv-link'):
          hint(problem?'Δεν υπάρχει συνδεδεμένη προηγούμενη επίσκεψη.':'Δεν έχει επιλεγεί πρόβλημα για το ραντεβού.');
        const baseline=relevant||(!binding&&detail.previous?visits.find(x=>x.encounter_id===detail.previous.source_encounter_id&&x.date<target_date):null);
        const since=baseline?.date;
        const results=state?series(state).flatMap(r=>r.values.filter(x=>since&&x.date>since&&x.date<=day()).map(x=>r.label+' · '+x.raw+' '+r.unit+' · '+fmt(x.date))):[];
        const calls=events('call').filter(x=>since&&iso(new Date(x.at))>since).map(x=>fmt(x.at)+' · '+x.text);
        const relevantToBooking=t=>!problem||problem.visits.includes(t.source_encounter_id);
        const arrivals=exams().filter(t=>{
          const received=t.checkpoints?.steps.find(x=>x.key==='received'&&x.state==='confirmed');
          return received&&relevantToBooking(t)&&(!since||iso(new Date(received.recorded_at))>=since);
        });
        const obligations=data.pending.filter(t=>active(t)&&relevantToBooking(t)&&!arrivals.includes(t));
        const focus=baseline?.clinical?.next_contact?.assess||[];
        const measurements=results.length?div('',hint('Νεότερες μετρήσεις · φάκελος'),...results.map(x=>div('',x))):null;
        const news=calls.length?div('',hint('Επικοινωνία · φάκελος'),...calls.map(x=>div('',x))):null;
        const personal=outstanding().length?div('',hint('Προσωπικές εργασίες · φάκελος'),...outstanding().map(x=>div('',x.text))):null;
        const saved=detail.review;
        const picked=state&&baseline===latest?kept():[];
        const proposals=state&&baseline===latest?questions().filter(q=>q.kind==='pending'||q.kind==='restore'):[];
        const cells=div('cx-fields',
          div('',strong('Να προσέξω'),...focus.map(x=>div('',x)),saved?.focus||null,
            ...picked.map(x=>div('',x.text,x.advice||x.proposal?hint('Επιλεγμένη πρόταση AI'):hint('Δικό μου σημείο'))),
            baseline===latest&&state?button('Διαχείριση σημείων',()=>show('review'),'pv-link'):null),
          div('',strong('Αποτελέσματα και εκκρεμότητες'),measurements,saved?.material||null,
            ...arrivals.map(t=>{
              const steps=t.checkpoints.steps;
              const received=steps.find(x=>x.key==='received');
              const reviewed=steps.find(x=>x.key==='reviewed'||x.key==='images_reviewed');
              const status=reviewed?.state==='confirmed'?'Αξιολογήθηκε':reviewed?'Προς αξιολόγηση':'Χωρίς επιβεβαιωμένη αξιολόγηση';
              return div('cx-arrival',button(t.description,()=>ui.pending(t),'pv-link'),
                hint('Επιβεβαίωση παραλαβής · '+fmt(received.recorded_at)+' · '+status));
            }),
            ...obligations.map(x=>button(x.description,()=>ui.pending(x),'pv-link'))),
          div('',strong('Να ρωτήσω'),saved?.ask||null,news),
          div('',strong('Πλάνο επίσκεψης'),saved?.plan||null,personal));
        for(const cell of [...cells.children]){
          if(cell.childNodes.length===1)cell.remove();
        }
        const advice=detail.questions?.length?el('details','',el('summary','pv-link','Προτάσεις AI προς κρίση · '+detail.questions.length),
          ...detail.questions.map(q=>div('',q.text||q.question))):null;
        section.replaceChildren(...[section.firstElementChild,
          eligible.length?div('pv-inline',selector,bind):null,previous,
          baseline&&!problem?hint('Τελευταία συνολική επίσκεψη · '+fmt(baseline.date)):null,
          detail.partial||detail.state==='partial'?strong('Μερική ενημέρωση · έλεγξε τις πηγές'):null,
          detail.changes?.length||detail.state==='changed'?strong('Νέα στοιχεία · χρειάζεται επανέλεγχος'):null,
          !saved?hint('Δεν υπάρχει αποθηκευμένη προετοιμασία.'):null,
          problem?hint('Οι σημειώσεις του Briefing αφορούν το ραντεβού. Οι συνδεδεμένες υποχρεώσεις αφορούν τις επισκέψεις του προβλήματος.'):null,
          cells,proposals.length?button('Προτάσεις προς κρίση · '+proposals.length,()=>show('review'),'pv-link'):null,advice].filter(Boolean));
      }
    }
    const prepLinks=div('pv-inline cx-prep-links');
    top.querySelector('.patient-chart-heading').prepend(prepLinks);
    prep.hidden=true;
    async function appointments(){
      const signal=controller.signal, today=day();
      const current=()=>!signal.aborted&&valid()&&day()===today;
      function expire(){
        if(!current()){clearInterval(timer);prepLinks.replaceChildren();prep.replaceChildren();prepRecords.length=0;prep.hidden=true;if(valid())paint();}
      }
      const timer=setInterval(expire,10000);
      signal.addEventListener('abort',expire,{once:true});
      document.addEventListener('visibilitychange',expire,{signal});
      window.addEventListener('focus',expire,{signal});
      const prefix='/calendar/visit-brief/daily-';
      for(const offset of [0,1]){
        if(!current())return;
        const target_date=new Date(Date.parse(today+'T12:00Z')+offset*86400000).toISOString().slice(0,10);
        const label=offset?'Αύριο':'Σήμερα';
        const link=el('a','pv-link','Daily Briefing →');
        link.href='/static/cockpit/?view=day#'+(offset?'tomorrow':'brief');
        link.onclick=e=>{if(!window.CockpitStoredChart.canLeave())e.preventDefault();};
        try{
          const index=await api(prefix+'chart',{patient_id:id,target_date});
          if(!current())return;
          if(index.day!==target_date||!Array.isArray(index.rows))throw Error();
          for(const row of index.rows){
            if(!current())return;
            const b=row.booking,when=new Date(b.start_at);
            if(!row.context||!b.booking_uid||iso(when)!==target_date)throw Error();
            const time=when.toLocaleTimeString('el-GR',{hour:'2-digit',minute:'2-digit',hourCycle:'h23',timeZone:tz});
            const open=el('a','pv-link','Πλήρης προετοιμασία →');
            open.href=link.href;open.onclick=link.onclick;
            const section=div('cx-brief',div('pv-between',el('h3','',label+' · '+time+' · '+(b.reason||'Ραντεβού')),open));
            prep.hidden=false;
            prep.append(section);
            const shortcut=button((offset?'Αύριο · ':'')+time+' · Προετοιμασία',()=>{
              if(!window.CockpitStoredChart.canLeave())return;
              if(!current())return;
              if(tab!=='overview')show('overview');
              section.scrollIntoView({block:'start'});
              open.focus({preventScroll:true});
            },'pv-btn cx-prep-shortcut');
            shortcut.setAttribute('aria-label',(offset?'':'Σήμερα · ')+shortcut.textContent+' · '+(b.reason||'Ραντεβού'));
            prepLinks.append(shortcut);
            try{
              const detail=await api(prefix+'read',{booking_uid:b.booking_uid,context:row.context,target_date});
              if(!current())return;
              if(detail.patient_id!==id||detail.context!==row.context||detail.booking?.booking_uid!==b.booking_uid||
                detail.booking.start_at!==b.start_at)throw Error();
              prepRecords.push({detail,section,target_date});
              body.querySelector('.cx-focus')?.remove();
              renderPreparation();
            }catch{if(current())section.append(hint('Η προετοιμασία δεν επιβεβαιώθηκε. Έλεγξε το Briefing.'));}
          }
        }catch{
          if(!current())return;
          prep.hidden=false;
          prep.append(div('pv-between',hint(label+' · Δεν επιβεβαιώθηκαν τα συνδεδεμένα ραντεβού.'),link));
        }
      }
    }
    // Literal words in the recorded reason or impression. No inferred diagnosis or laterality.
    const groups=new Map([['Όλα',visits.map((_,i)=>i)]]);
    visits.forEach((v,i)=>{
      const labels=new Set();
      for(const text of [v.clinical?.reason_is_unspecified?'':title(v),facts(v.clinical,'clinical_impression')]){
        const terms=/(?<!\p{L})(?:(δεξι|αριστερ)(?:ο|οσ|ου|α|η|ησ)?\s+)?(γονατ(?:ο|οσ|ου|α|ων)|ωμ(?:ο|οσ|ου|οι|ων)|οσφυ(?:σ|αλγια|αλγιασ|οσ)?|οστεοπορωσ(?:η|ησ)|ισχι(?:ο|ου|α|ων)|αυχεν(?:ασ|α|ικο|ικη|ικησ|αλγια)|καρπ(?:οσ|ο|ου)|ποδοκνημικ(?:η|ησ))(?!\p{L})/gu;
        for(const [,side,term] of norm(text).matchAll(terms)){
          const names={γονατ:'Γόνατο',ωμ:'Ώμος',οσφυ:'Οσφύς',οστεοπορωσ:'Οστεοπόρωση',ισχι:'Ισχίο',αυχεν:'Αυχένας',καρπ:'Καρπός',ποδοκνημ:'Ποδοκνημική'};
          const noun=names[Object.keys(names).find(key=>term.startsWith(key))];
          const ending=({'Ώμος':'ός','Καρπός':'ός','Ποδοκνημική':'ή','Ισχίο':'ό','Γόνατο':'ό'})[noun];
          const adjective=side==='δεξι'?({'ό':'Δεξί','ή':'Δεξιά','ός':'Δεξιός'})[ending]:'Αριστερ'+ending;
          labels.add(side&&ending?adjective+' '+noun.toLowerCase():noun);
        }
      }
      if(!labels.size&&v.clinical&&!v.clinical.reason_is_unspecified&&title(v))labels.add(title(v));
      for(const label of labels){
        if(label==='Όλα')continue;
        if(!groups.has(label))groups.set(label,[]);
        groups.get(label).push(i);
      }
    });
    const topicKey=text=>text.normalize('NFC').trim().toLowerCase().replace(/ς/g,'σ').replace(/\s+/gu,' ');
    let filter='Όλα',confirmedOnly=false;
    const problems=()=>state?.problems||[];
    const problemFor=name=>problems().find(p=>p.name===name);
    const exams=()=>data.pending.filter(t=>['test','investigation','result'].includes(t.item_type)&&t.status!=='cancelled');
    const examRow=t=>{
      const steps=t.checkpoints?.steps||[];
      const status=steps.length?steps.map(x=>{
        const target=visits.find(v=>v.encounter_id===x.encounter_id&&v.clinical&&v.date>=t.source_date);
        return div('cx-stage',x.meaning,hint(x.state==='confirmed'?'✓ Επιβεβαίωση · '+fmt(x.recorded_at):x.state==='not_yet'?'Όχι ακόμη':'Χωρίς επιβεβαίωση'),
          x.encounter_id?(target?button('Επίσκεψη · '+fmt(target.date),()=>ui.visit(target),'pv-link'):hint('Η σύνδεση χρειάζεται επανέλεγχο.')):null);
      }):[hint(labels[t.status]||'')];
      return div('pv-line cx-exam pv-step',button(t.description,()=>ui.pending(t),'pv-link'),
        hint('Πηγή · '+fmt(t.source_date)),...status);
    };
    const origin=v=>data.pending.filter(t=>v?.encounter_id&&t.source_encounter_id===v?.encounter_id&&t.status!=='cancelled');
    function journey(){
      if(!visits.length)return card('Πορεία ασθενούς',hint('Η πρώτη επίσκεψη θα εμφανιστεί εδώ μετά την αποθήκευση.'));
      const rail=div('pv-rail'),visit=visits[selected],c=visit.clinical;
      const label=t=>active(t)?window.CockpitWorklist?.routeLabel(t.lifecycle?.worklist)||labels[t.status]:labels[t.status]||t.status;
      function choose(index){
        if(!valid()||index<0||index>=visits.length)return;
        selected=index;paint();
        body.querySelector('.pv-stop[aria-pressed=true]')?.focus({preventScroll:true});
      }
      const confirmed=new Map();
      for(const problem of problems()){
        const members=new Set();
        visits.forEach((v,i)=>{if(problem.visits.includes(v.encounter_id))members.add(i);});
        confirmed.set(problem.name,members);
      }
      if(confirmedOnly&&!confirmed.get(filter)?.size){confirmedOnly=false;filter='Όλα';}
      const indices=confirmedOnly?[...confirmed.get(filter)].sort((a,b)=>a-b):groups.get(filter);
      const pos=indices.indexOf(selected);
      const filters=div('cx-filters');
      function filterButton(name,list,isConfirmed){
        const module=isConfirmed&&problemFor(name)?.module_id;
        const b=button(name+' '+list.length+(module?' · Module 01':''),()=>{
          filter=name;confirmedOnly=isConfirmed;
          choose(list.includes(selected)?selected:list[0]);
        },'pv-tab');
        b.setAttribute('aria-pressed',String(filter===name&&confirmedOnly===isConfirmed));
        return b;
      }
      filters.append(filterButton('Όλα',groups.get('Όλα'),false));
      if([...confirmed.values()].some(members=>members.size))filters.append(hint('Συνδεδεμένα προβλήματα'));
      for(const [name,members] of confirmed){
        if(members.size)filters.append(filterButton(name,[...members],true));
      }
      const references=div('cx-filters',hint('Αναφορές στο κείμενο'));
      for(const [name,list] of groups){
        if(name!=='Όλα')references.append(filterButton(name,list,false));
      }
      const management=div('pv-inline');
      if(!state)management.append(hint('Οι συνδέσεις προβλημάτων δεν έχουν επιβεβαιωθεί.'));
      if(state&&visit.clinical){
        const topics=new Set([...confirmed.keys(),...groups.keys()]);
        topics.delete('Όλα');
        const available=[...topics].filter(name=>name.length<=100&&!confirmed.get(name)?.has(selected));
        const add=button('Σύνδεση με πρόβλημα',()=>edit('problem_link','Σύνδεση επίσκεψης με πρόβλημα',{date:visit.date,topics:available,linked:[...confirmed.keys()].filter(name=>confirmed.get(name).has(selected))},visit.encounter_id));
        add.disabled=busy;management.append(add);
        for(const [name,members] of confirmed){
          if(!members.has(selected))continue;
          const remove=button('Αποσύνδεση · '+name,()=>{
            if(window.confirm('Αποσύνδεση της επίσκεψης '+fmt(visit.date)+' από το πρόβλημα «'+name+'»;')){
              filter='Όλα';confirmedOnly=false;
              save({kind:'problem_unlink',source:visit.encounter_id,text:name,problem_id:problemFor(name).id});
            }
          },'pv-link');
          remove.disabled=busy;management.append(remove);
          const rename=button('Μετονομασία · '+name,()=>edit('problem_rename','Μετονομασία προβλήματος',problemFor(name)),'pv-link');
          rename.disabled=busy;management.append(rename);
        }
      }
      const controls=div('pv-inline',button('Όλες οι επισκέψεις →',()=>show('vis'),'pv-link'));
      const single=indices.length===1;
      rail.classList.toggle('cx-few',indices.length<=4);
      rail.classList.toggle('cx-single',single);
      if(!single)for(const [delta,text,name] of [[1,'←','Παλαιότερη επίσκεψη'],[-1,'→','Νεότερη επίσκεψη']]){
        const b=button(text,()=>choose(indices[pos+delta]));
        b.setAttribute('aria-label',name);
        b.disabled=indices[pos+delta]==null;
        controls.append(b);
        if(delta===1)controls.append(hint((indices.length-pos)+' / '+indices.length));
      }
      visits.forEach((x,i)=>{
        if(!indices.includes(i))return;
        const tasks=origin(x),open=tasks.filter(active);
        const first=open[0]||tasks[0];
        const action=first?.description||facts(x.clinical,'completed_actions')||plan(x.clinical)||facts(x.clinical,'clinical_impression','findings');
        const stateText=open.length>1?open.length+' εκκρεμότητες':first?label(first):'';
        const b=button(hint(fmt(x.date)),()=>choose(i),'pv-stop');
        if(single)b.prepend(el('span','cx-point'));
        b.append(strong(title(x)||'Δεν καταγράφηκε λόγος'));
        if(!single)b.append(el('i',''),el('span','pv-action',action||''));
        b.append(el('span','pv-route'+(open.length?' pv-open':''),stateText));
        b.title=[title(x),action,stateText].filter(Boolean).join(' · ');
        b.dataset.encounterId=x.encounter_id;
        b.setAttribute('aria-pressed',String(i===selected));rail.prepend(b);
        if(i===selected)requestAnimationFrame(()=>{
          if(!rail.isConnected)return;
          const current=b.getBoundingClientRect();
          const viewport=rail.getBoundingClientRect();
          rail.scrollLeft+=current.left-viewport.left+(current.width-viewport.width)/2;
        });
      });
      const steps=origin(visit);
      const investigations=steps.filter(t=>exams().includes(t));
      const actions=steps.filter(t=>!investigations.includes(t));
      const examList=div('cx-test-list',strong('Εξετάσεις και αποτελέσματα'));
      const linkedStages=exams().filter(t=>t.source_encounter_id!==visit.encounter_id&&visit.clinical&&visit.date>=t.source_date&&
        t.checkpoints?.steps.some(x=>x.encounter_id===visit.encounter_id&&x.state==='confirmed'));
      if(linkedStages.length)examList.append(hint('Πραγματοποίηση ή αξιολόγηση σε αυτή την επίσκεψη'),...linkedStages.map(examRow));
      const linkedOrders=investigations.filter(t=>t.item_type!=='result');
      const linkedResults=investigations.filter(t=>t.item_type==='result');
      if(linkedOrders.length){
        examList.append(hint('Παρακολούθηση εξετάσεων από την επίσκεψη'),...linkedOrders.slice(0,2).map(examRow));
        if(linkedOrders.length>2)examList.append(el('details','cx-more-steps',el('summary','pv-link','Άλλες '+(linkedOrders.length-2)+' εξετάσεις'),...linkedOrders.slice(2).map(examRow)));
      }
      if(linkedResults.length)examList.append(hint('Υποχρεώσεις αποτελεσμάτων'),...linkedResults.map(examRow));
      if(!investigations.length&&!linkedStages.length)examList.append(hint('Δεν υπάρχει συνδεδεμένη εξέταση.'));
      const follow=div('cx-follow',strong('Εξέλιξη μετά την επίσκεψη'));
      const completed=facts(c,'completed_actions');
      if(completed)follow.append(excerpt('Καταγράφηκαν ως ολοκληρωμένα',completed));
      const step=t=>div('pv-between pv-step',
        button(t.description,()=>ui.pending(t),'pv-link'),
        hint([label(t),t.review_date?'Προθεσμία '+fmt(t.review_date):''].filter(Boolean).join(' · ')));
      const ordered=[...actions.filter(active),...actions.filter(t=>!active(t))];
      follow.append(...ordered.slice(0,2).map(step));
      if(ordered.length>2){
        const more=el('details','cx-more-steps',el('summary','pv-link',ordered.length===3?'Άλλη 1 ενέργεια':'Άλλες '+(ordered.length-2)+' ενέργειες'));
        more.append(...ordered.slice(2).map(step));
        follow.append(more);
      }
      if(!actions.length&&!completed)follow.hidden=true;
      function excerpt(name,value){
        if(!value||value.length<=175&&value.split('\n').length<=3)return pair(name,value);
        const box=pair(name,value),copy=box.lastElementChild;
        copy.classList.add('cx-excerpt');
        const more=button('Περισσότερα',()=>{
          const folded=copy.classList.toggle('cx-excerpt');
          more.textContent=folded?'Περισσότερα':'Λιγότερα';
          more.setAttribute('aria-expanded',String(!folded));
        },'pv-link');
        more.setAttribute('aria-expanded','false');
        box.append(more);
        return box;
      }
      const linked=problems().filter(p=>p.visits.includes(visit.encounter_id));
      const decisions=c?.decisions||[];
      const therapies=decisions.filter(x=>['therapy','medication'].includes(x.type)).map(x=>x.text);
      const medication=(c?.medications||[]).map(m=>[m.name,({prescribed:'Έναρξη',continued:'Συνέχιση',stopped:'Διακοπή'})[m.action],m.dose,m.frequency,m.route,m.duration&&m.duration.value+' '+m.duration.unit].filter(Boolean).join(' · '));
      const care=[...decisions.filter(x=>!['therapy','medication'].includes(x.type)).map(x=>x.text),facts(c,'recommendations','follow_up'),c?.next_contact?.purpose,fmt(c?.next_contact?.when)].filter(Boolean);
      const column=(heading,...fields)=>div('cx-column',el('h3','',heading),...fields);
      const content=div('pv-encounter');
      if(c)ui.summary(content,c);
      else content.append(hint('Δεν υπάρχει δομημένη σύνοψη για αυτή την επίσκεψη.'));
      const notes=[...events('review').filter(e=>current(e,visit)).map(x=>pair('Δική μου κρίση',x.text)),
        ...events('call').filter(e=>current(e,visit)).map(e=>pair('Επικοινωνία · '+fmt(e.at),e.text))];
      return div('pv-stack pv-history',
        div('pv-card pv-course',div('pv-between',el('h3','','Πορεία ασθενούς ',el('span','cx-count',String(visits.length))),controls),filters,references,rail,management),
        div('pv-card pv-detail',
          div('pv-between',div('',hint(fmt(visit.date)+(c?' · Ολοκληρωμένη καταγραφή':'')),el('h3','',title(visit)||'Δεν καταγράφηκε λόγος επίσκεψης'),
            div('pv-inline',...linked.map(p=>el('span','cx-tag',p.name)))),button('Πλήρης καταγραφή →',()=>ui.visit(visit),'pv-link')),
          div('cx-fields cx-summary',
            column('Κλινική κατάσταση',excerpt('Ιστορικό και συμπτώματα',facts(c,'history')),
              facts(c,'what_changed')?excerpt('Μεταβολή',facts(c,'what_changed')):null,
              excerpt('Κλινική εξέταση και ευρήματα',facts(c,'findings'))),
            column('Διερεύνηση και εκτίμηση',
              excerpt('Κλινική εκτίμηση',facts(c,'clinical_impression')),
              examList),
            column('Αντιμετώπιση και πλάνο',
              excerpt('Θεραπεία και αγωγή',[...new Set([...therapies,...medication])].join('\n')),
              excerpt('Πλάνο παρακολούθησης',[...new Set(care)].join('\n')))),
          facts(c,'safety_net')?div('cx-safety',strong('Σημείο προσοχής · καταγεγραμμένο'),div('',facts(c,'safety_net'))):null,
          follow.hidden?null:div('cx-evolution',follow),
          el('details','cx-detail',el('summary','pv-link','Αναλυτικά στοιχεία επίσκεψης'),content),
          ...notes));
    }

    const eligible=v&&ui.heidi(v)&&v.source_identity_state==='consistent'&&!v.reason_is_unspecified;
    const matchesSource=x=>x.purpose===v?.reason_for_visit?.text&&x.source_excerpts?.length&&ui.grounded(v,x);
    const saved=(v?.next_visit_focus||[]).filter(x=>!ui.heidi(v)||matchesSource(x));
    async function checkAI(){
      if(busy||!state||!valid()||!eligible||!ui.available())return;
      busy=aiBusy=true;paint();status.textContent='Έλεγχος της αποθηκευμένης επίσκεψης με AI…';
      const endpoint=base+'/visit/'+encodeURIComponent(latest.encounter_id);
      const same=x=>x.patient_id===id&&x.encounter_id===latest.encounter_id;
      try{
        const edit=await api(endpoint+'/edit');
        if(!valid()||!ui.available())return;
        if(!same(edit)||edit.revision!==state.revision||!edit.expected_token){stale();return;}
        const chart={request_id:crypto.randomUUID(),version:state.version,revision:state.revision};
        const response=await api(endpoint+'/review',{expected_token:edit.expected_token,chart});
        if(!valid())return;
        if(!same(response)||response.expected_token!==edit.expected_token||!response.workspace||
           !compatible(response.workspace)){stale();return;}
        state=response.workspace;
        status.textContent=response.added?'Νέες προτάσεις προς κρίση · '+response.added+'. Αποθηκεύτηκαν χωριστά από την επίσκεψη.':
          response.status==='insufficient_evidence'?'Δεν βρέθηκαν αρκετά σαφή κλινικά στοιχεία.':
          ['unavailable','input_limit'].includes(response.status)?'Ο έλεγχος AI δεν ολοκληρώθηκε. Οι υπάρχουσες προτάσεις διατηρήθηκαν.':
          'Δεν προέκυψαν νέες προτάσεις. Οι υπάρχουσες διατηρήθηκαν.';
      }catch{if(valid())stale();}
      finally{if(valid()){busy=aiBusy=false;if(state)paint();}}
    }
    function topic(q){
      const kinds=(q.source_anchors||[]).map(x=>x.kind);
      if(kinds.includes('uncertainty')||/διευκρίν|εννοείται|ασάφει/iu.test(q.text))return 'Διευκρίνιση';
      if(q.impact==='safety'||kinds.includes('safety'))return 'Ασφάλεια';
      if(/ανταπόκρι|έχει αλλάξει|βελτίω/iu.test(q.text))return 'Ανταπόκριση';
      return kinds.some(k=>['decision','recommendation','follow_up','option'].includes(k))?'Πλάνο':'Επανεκτίμηση';
    }
    function counts(rows){
      const n=kind=>rows.filter(r=>r.kind===kind).length;
      return 'Προς κρίση '+(rows.length-n('keep')-n('dismiss'))+' · Επιλεγμένα '+n('keep')+' · Αφαιρεμένα '+n('dismiss');
    }
    function questionCard(rows){
      const left=card('Για την επόμενη επίσκεψη',div('pv-counts',counts(rows)));
      const run=button(aiBusy?'Έλεγχος…':'Έλεγχος επίσκεψης με AI',checkAI);
      left.append(div('pv-inline',eligible?run:null,button('＋ Δικό μου σημείο',()=>edit('keep','Τι να ελέγξω'))),
        hint(eligible?'Ο έλεγχος μέσω OpenAI αποθηκεύει ξεχωριστά τις νέες προτάσεις για την τελευταία επίσκεψη Heidi.':
         'Ο νέος έλεγχος AI απαιτεί αποθηκευμένη σύνοψη Heidi με σαφή σκοπό.'),
        hint('Στη νέα επίσκεψη υπενθυμίζονται μόνο τα επιλεγμένα σημεία.'));
      const hidden=el('details','pv-removed',el('summary','','Αφαιρεμένα σημεία'));
      for(const x of rows){
        const q=x.advice,selected=x.kind==='keep',removed=x.kind==='dismiss';
        const change=kind=>save({kind,text:x.text,source:x.source||''});
        const label=removed?'Αφαιρεμένο':selected?'Επιλεγμένο · υπενθύμιση':'Προς κρίση';
        const evidence=q?el('details','',el('summary','','Πηγή · '+fmt(latest.date)),
          q.text!==x.text?div('','Αρχική πρόταση AI · '+q.text):null,
          div('','Σκοπός · '+q.purpose),...(q.source_excerpts||[]).map(t=>el('blockquote','',t))):null;
        const actions=removed?button('Επαναφορά',()=>change('restore')):
          div('pv-inline',selected?null:action('Κράτησέ το',()=>change('keep')),
            button(selected?'Επεξεργασία':'Επεξεργασία και επιλογή',()=>edit('keep','Τι να ελέγξω',
              {text:x.text,proposal:q?.text||x.proposal},x.source)),
            button('Αφαίρεση',()=>change('dismiss'),'pv-link'));
        const row=div('pv-line pv-question',div('pv-inline',strong(label),q?hint('AI · '+topic(q)):null),
          strong(x.text),q?div('pv-reason',(x.text===q.text?'':'Αρχικό σκεπτικό AI · ')+q.rationale):null,evidence,actions);
        (removed?hidden:left).append(row);
      }
      if(hidden.children.length>1)left.append(hidden);
      if(!rows.length)left.append(hint('Δεν υπάρχουν ακόμη σημεία για την επόμενη επίσκεψη.'));
      if(busy)left.querySelectorAll('button').forEach(b=>b.disabled=true);
      return left;
    }
    function visitFocus(){
      if(!latest)return null;
      const recorded=[...(v?.next_contact?.assess||[]),facts(v,'uncertainties')].filter(Boolean);
      const chosen=state?kept().map(row=>row.text):[];
      const box=card('Να προσέξω στην επόμενη επίσκεψη',
        recorded.length?pair('Από την καταγραφή · '+fmt(latest.date),recorded.join('\n')):null,
        chosen.length?pair('Επιλεγμένα σημεία',div('',...kept().map(x=>div('',x.text,x.advice||x.proposal?hint('Επιλεγμένη πρόταση AI'):null)))):null,
        !state?hint('Τα επιλεγμένα σημεία δεν έχουν επιβεβαιωθεί.'):null,
        state&&!recorded.length&&!chosen.length?hint('Δεν έχουν καταγραφεί σημεία επανελέγχου.'):null,
        button('Διαχείριση σημείων',()=>show('review'),'pv-link'));
      box.classList.add('cx-focus');
      return box;
    }
    function review(){
      const rows=questions(),left=questionCard(rows);
      if(!latest)return div('pv-grid',left,tasks());
      const recorded=(label,text)=>text?pair(label,text):null;
      const evidence=facts(v,'clinical_impression','findings','history').split('\n').filter(Boolean);
      const progress=facts(v,'what_changed','completed_actions');
      const follow=[facts(v,'uncertainties','safety_net'),...(v?.next_contact?.assess||[])].filter(Boolean).join('\n');
      const topics=[...new Set(rows.filter(r=>r.advice&&['pending','restore'].includes(r.kind)).map(r=>topic(r.advice)))];
      return div('pv-grid',left,div('pv-stack',card('Ανασκόπηση · '+fmt(latest.date),
        recorded('Σκοπός',v?.reason_for_visit?.text),
        evidence.length?pair('Τι καταγράφηκε',div('',evidence[0],evidence.length>1?
          el('details','',el('summary','','Περισσότερα στοιχεία · '+(evidence.length-1)),...evidence.slice(1).map(t=>el('p','',t))):null)):null,
        recorded('Πλάνο',plan(v)),recorded('Προτιμήσεις',facts(v,'patient_preferences')),
        recorded('Μεταβολές και ενέργειες',progress),recorded('Προς έλεγχο στην καταγραφή',follow),
        ...origin(latest).filter(t=>t.status==='resolved').map(t=>pair('Κλειστή υποχρέωση',t.description)),
        ...events('call').filter(e=>current(e)).map(e=>pair('Επικοινωνία',e.text)),
        topics.length?div('pv-note',strong('Ερωτήματα AI προς κρίση'),div('',topics.join(' · '))):null,
        ...events('review').filter(e=>current(e)).map(x=>pair('Δική μου κρίση · '+fmt(x.at),x.text)),
        div('pv-inline',button('Δική μου κρίση',()=>edit('review','Αξιολόγηση προηγούμενης επίσκεψης')),
          button('Αποτελέσματα',()=>show('files'),'pv-link'),button('Πλήρης επίσκεψη',()=>ui.visit(latest),'pv-link'))),tasks()));
    }
    function communication(){
      const phone=String(data.demographics.phone||'').trim();
      const dial=el('a','pv-btn','Κλήση · '+phone);
      if(/^\+?[0-9 ()-]{6,24}$/.test(phone))dial.href='tel:'+phone.replace(/[ ()-]/g,'');
      return card('Επικοινωνία',div('pv-inline',dial.href?dial:hint('Δεν υπάρχει έγκυρο τηλέφωνο στον φάκελο.'),
        button('Καταγραφή κλήσης',()=>edit('call','Τι ζήτησε και τι συμφωνήθηκε')),
        Object.assign(el('a','pv-link','Αιτήματα ασθενών ↗'),{href:'/static/cockpit/patient-requests/'})),
        hint('Μόνο καταγραφές στον συγκεκριμένο φάκελο. Δεν γίνεται αντιστοίχιση με βάση το όνομα ή το τηλέφωνο.'),
        ...events('call').reverse().map(x=>pair(new Date(x.at).toLocaleString('el-GR',{timeZone:tz}),x.text)));
    }
    function treatments(){
      return card('Θεραπείες',...visits.map(visit=>{
        const c=visit.clinical;
        const therapies=(c?.decisions||[]).filter(d=>['therapy','medication'].includes(d.type)).map(d=>d.text);
        const medicines=(c?.medications||[]).map(m=>[m.name,m.dose,m.frequency,m.route].filter(Boolean).join(' · '));
        if(!therapies.length&&!medicines.length)return null;
        return div('pv-line',button(fmt(visit.date)+' · '+title(visit),()=>ui.visit(visit),'pv-link'),...therapies,...medicines);
      }),visits.some(x=>x.clinical?.medications?.length||x.clinical?.decisions?.some(d=>['therapy','medication'].includes(d.type)))?null:hint('Δεν υπάρχει δομημένη καταγραφή θεραπείας.'));
    }
    function paint(){
      if(!valid())return;
      if(tab==='timeline')tab='overview';
      const options={overview:'Επισκόπηση',files:'Εξετάσεις',therapy:'Θεραπείες',com:'Επικοινωνία',todo:'Εκκρεμότητες',vis:'Επισκέψεις',review:'Επόμενη επίσκεψη'};
      tabs.replaceChildren(...Object.entries(options).map(([k,name])=>{
        const b=button(name,()=>show(k),'pv-tab');
        if(k==='todo'&&state){
          const count=el('span','cx-count',String(data.pending.filter(active).length+outstanding().length));
          count.setAttribute('aria-hidden','true');
          b.setAttribute('aria-description',count.textContent+' ενεργές');
          b.append(count);
        }
        b.setAttribute('aria-pressed',String(tab===k));return b;
      }));
      for(const section of old)section.hidden=tab!=='overview';
      ui.showRemaining(new Set(tab==='overview'&&visits[selected]?origin(visits[selected]):[]));
      const rows=state&&tab==='overview'?questions():[];
      ui.planning.hidden=!rows.length;
      ui.planning.parentElement.classList.toggle('has-stored-focus',!!rows.length);
      ui.planning.replaceChildren(...(rows.length?[questionCard(rows)]:[]));
      renderPreparation();
      const views={
        overview:()=>div('pv-stack cx-overview',journey(),prep,prepRecords.length?null:visitFocus(),div('pv-note pv-between cx-next',
          div('',strong('Επόμενη επίσκεψη'+(latest?' · τελευταία καταγραφή '+fmt(latest.date):'')),
            state?(outstanding().length?hint(outstanding().length+' προσωπικές εργασίες'):null):hint('Δεν έχουν επιβεβαιωθεί τα συμπληρωματικά στοιχεία.')),
          div('pv-inline',button('Προετοιμασία',()=>show('review')),
            button('Εκκρεμότητες'+(state?' · '+(data.pending.filter(active).length+outstanding().length):''),()=>show('todo'),'pv-link')))),
        vis:()=>card('Ιστορικό επισκέψεων',...visits.map(x=>div('pv-line',button(fmt(x.date)+' · '+title(x),()=>ui.visit(x),'pv-link'),plan(x.clinical))),visits.length?null:hint('Δεν έχει καταγραφεί επίσκεψη.')),
        files:results,therapy:treatments,review,com:communication,todo:()=>div('pv-stack',tasks(),card('Ιστορικό εργασιών',
          ...data.pending.filter(t=>!active(t)).map(t=>pair(labels[t.status]||'Ιστορικό',t.description)),
          ...events('task').filter(t=>!outstanding().includes(t)).map(t=>{
            const assignment=state.assignments?.find(a=>a.id===t.id);
            const row=div('pv-line',pair('Ολοκληρώθηκε',t.text),assignment?hint(window.CockpitAssignments.metadata(assignment)):null,
              assignment?.instructions?hint('Οδηγίες · '+assignment.instructions):null);
            if(assignment){row.dataset.assignmentId=t.id;if(t.id===requestedAssignment)row.classList.add('pv-assignment-selected');}
            return row;
          })))
      };
      body.replaceChildren(state||['overview','vis'].includes(tab)?views[tab]():hint('Τα συμπληρωματικά στοιχεία δεν έχουν φορτωθεί.'));
    }
    liveChart={id,show,remind(){
      $('pvReminders')?.remove();
      const box=div('pv pv-note');box.id='pvReminders';
      $('captureComposer').prepend(box);
      if(state&&kept().length)box.append(strong('Σημεία για έλεγχο · δεν αποτελούν ευρήματα'),...kept().map(x=>div('', '• '+x.text)));
      else if(!state)box.append(hint('Οι υπενθυμίσεις δεν έχουν επιβεβαιωθεί.'));
      else box.remove();
    }};
    paint();
    appointments();
    api(path).then(result=>{
      if(!valid())return;
      if(!compatible(result)){stale();return;}
      state=result;paint();
      if(requestedAssignment&&!state.assignments?.some(a=>a.id===requestedAssignment))
        status.textContent='Η ανάθεση δεν βρέθηκε στον συγκεκριμένο φάκελο. Ανανέωσε τη λίστα.';
      else if(requestedAssignment){
        const selected=body.querySelector('.pv-assignment-selected');
        if(selected)selected.scrollIntoView({block:'nearest'});
      }
      if($('pvReminders'))liveChart.remind();
    }).catch(()=>{if(valid())stale();});
  }
  window.CockpitPatients={mount,clear,busy:()=>busy,remind:id=>{if(id===liveChart?.id)liveChart.remind();},
    quick:tab=>{if(liveChart&&window.CockpitStoredChart.canLeave())liveChart.show(tab);}};
})();
