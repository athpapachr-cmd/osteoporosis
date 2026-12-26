(() => {
  "use strict";
  const fmt = opts => new Intl.DateTimeFormat("el-GR",{timeZone:"Asia/Nicosia",...opts});
  const date = fmt({day:"numeric",month:"short",year:"numeric"});
  const clock = fmt({hour:"2-digit",minute:"2-digit",hourCycle:"h23"});
  const day = new Intl.DateTimeFormat("en-CA",{timeZone:"Asia/Nicosia",year:"numeric",month:"2-digit",day:"2-digit"});
  const today = () => day.format(Date.now());
  const text = (tag,label,cls="") => {
    const node=document.createElement(tag);
    node.className=cls; node.textContent=label; return node;
  };
  const time = stamp => clock.format(new Date(stamp));
  const when = stamp => date.format(new Date(stamp))+" · "+time(stamp);
  function period([a,b]) {
    const start=new Date(a), end=new Date(b);
    if(time(a)==="00:00" && time(b)==="00:00" && !start.getSeconds() && !end.getSeconds()){
      const last=date.format(end.getTime()-1);
      return date.format(start)===last ? last : date.format(start)+" – "+last;
    }
    return when(a)+" – "+when(b);
  }
  function show(box,data,anchor) {
    const away=data.absences;
    if(!away){
      box.append(text("strong","Ανεπιβεβαίωτη επιστροφή · Χωρίς ενημέρωση απουσιών από το Cal.com"));
    }else if(!away.length){
      box.append(text("strong","Δεν υπάρχει δηλωμένη απουσία στο Cal.com για το διάστημα ελέγχου."));
    }
    (away||[]).forEach((span,i)=>{
      box.append(text("strong","Απουσία · "+period(span),"ch-title"));
      const cards=text("div","","ch-cards");
      for(const [key,name] of [["limassol","Λεμεσός"],["evrychou","Ευρύχου"]]){
        const source=data.clinics[key], next=source.returns?.[i];
        const card=text("div","","ch-card");
        card.append(text("b",name+" · Τακτική επιστροφή"));
        if(next){
          const link=text("a",when(next)+" ↗");
          link.href="/static/clinical-calendar/?hours="+day.format(new Date(next));
          link.target="_blank";link.rel="noopener noreferrer";
          card.append(link);
        }else card.append(text("span",source.returns?"Χωρίς επιβεβαιωμένη επιστροφή στο διάστημα ελέγχου":"Ανεπιβεβαίωτη επιστροφή · Ελλιπές ωράριο"));
        if(!source.urgent)card.append(text("small","Χωρίς ενημέρωση για επείγοντα"));
        else for(const [a,b] of source.urgent){
          if(a>=span[1] && (!next||a<next))card.append(text("small","Επείγοντα · "+when(a)+"–"+time(b)));
        }
        cards.append(card);
      }
      box.append(cards);
    });
    if(away){
      const schedule=document.createElement("details");
      schedule.append(text("summary","Ωράριο ανά ιατρείο · 28 ημέρες"));
      const cards=text("div","","ch-cards");
      for(const [key,name] of [["limassol","Λεμεσός"],["evrychou","Ευρύχου"]]){
        const card=text("div","","ch-card");
        card.append(text("b",name));
        for(const [label,windows] of [["Τακτικό",data.clinics[key].ordinary],["Επείγοντα",data.clinics[key].urgent]]){
          card.append(text("strong",label));
          if(!windows?.length)card.append(text("small",windows?"Χωρίς δηλωμένο ωράριο":"Χωρίς ενημέρωση"));
          for(const [a,b] of windows||[])card.append(text("small",when(a)+"–"+time(b)));
        }
        cards.append(card);
      }
      schedule.append(cards);
      box.append(schedule);
    }
    const details=document.createElement("details");
    details.append(text("summary","Πηγές · Ώρα Κύπρου · Έλεγχος "+time(data.observed_at)));
    details.append(text("p","Cal.com · Out of office και τακτικό ωράριο ανά ιατρείο. Το ωράριο δεν εγγυάται ελεύθερο ραντεβού."));
    details.append(text("p","Διάστημα ελέγχου · "+date.format(Date.parse(anchor+"T12:00Z"))+" – "+date.format(Date.parse(data.until+"T12:00Z")-86400000)));
    const info=data.google_info;
    details.append(text("p","Google Calendar · Μόνο για ενημέρωση · "+(!info?"Χωρίς ενημέρωση":info.length?info.map(period).join(", "):"Καμία ένδειξη απουσίας")));
    box.append(details);
  }

  function create({getAnchor=today,onChange=()=>{},denied,valid,summary=false}){
    const node=text("div","","ch-panel");
    const toggle=text("button","Ωράριο και απουσίες ▾","ch-toggle");
    const body=text("div","","ch-content");
    body.setAttribute("aria-live","polite");toggle.type="button";node.append(toggle,body);
    let request,expiry,opened;
    function reset(){
      request?.abort();request=null;clearTimeout(expiry);
      if(opened)onChange(null);
      opened=false;body.hidden=true;body.replaceChildren();
      toggle.setAttribute("aria-expanded","false");toggle.textContent="Ωράριο και απουσίες ▾";
    }
    function expand(value){
      body.hidden=!value;
      toggle.setAttribute("aria-expanded",String(value));
      toggle.textContent="Ωράριο και απουσίες "+(value?"▴":"▾");
    }
    async function open(expanded=true){
      if(!valid())return;
      reset();
      const session=request=new AbortController(),anchor=getAnchor(),initialDay=today();
      opened=true;expand(expanded);body.textContent="Έλεγχος Cal.com…";
      const active=()=>session===request&&valid()&&node.isConnected&&initialDay===today()&&anchor===getAnchor();
      try{
        const res=await fetch("/clinical/calendar/clinic-hours?anchor="+encodeURIComponent(anchor),{
          credentials:"same-origin",cache:"no-store",signal:AbortSignal.any([session.signal,AbortSignal.timeout(12000)])});
        if(!active())return;
        if([401,403].includes(res.status)){reset();denied();return;}
        if(!res.ok)throw Error();
        const data=await res.json();
        if(!active())return;
        if(data.anchor!==anchor)throw Error();
        body.replaceChildren();show(body,data,anchor);
        onChange(data.absences,data);
        const now=new Date();
        const localClock=new Intl.DateTimeFormat("en-GB",{timeZone:"Asia/Nicosia",hourCycle:"h23",hour:"2-digit",minute:"2-digit",second:"2-digit"}).format(now);
        const [h,m,s]=localClock.split(":").map(Number);
        expiry=setTimeout(()=>{
          if(summary&&active()&&!document.hidden)open(!body.hidden);
          else reset();
        },Math.min(300000,(86400-h*3600-m*60-s)*1000-now.getMilliseconds()));
      }catch{
        if(active()){
          body.textContent="Το ωράριο δεν είναι διαθέσιμο. Η επιστροφή παραμένει ανεπιβεβαίωτη.";
          if(summary)opened=false;
        }
      }finally{if(session===request&&!active())reset();}
    }
    toggle.onclick=()=>{
      if(summary&&opened)expand(body.hidden);
      else if(opened)reset();
      else open();
    };
    window.addEventListener("pagehide",reset);
    window.addEventListener("clinical:unauthenticated",reset);
    document.addEventListener("visibilitychange",()=>{if(document.hidden)reset();});
    reset();
    return {node,reset,open};
  }
  window.CockpitClinicHours={create};
})();
