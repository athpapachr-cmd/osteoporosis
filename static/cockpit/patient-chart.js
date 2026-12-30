/* Normal Cockpit: existing chart/atomic VisitCapture owners, transient drafts. */
(() => {
  'use strict';
  if(window.CockpitSynthetic)return;
  const $=id=>document.getElementById(id);
  // The protected chart can return before later deferred workspace scripts load.
  const workspaceScriptsReady=new Promise(resolve=>{
    if(document.readyState==='complete')return resolve();
    document.addEventListener('DOMContentLoaded',resolve,{once:true});
    window.addEventListener('load',resolve,{once:true});
  });
  let draftGeneration=0,journeyObserver=null,pendingBusy=false,chartPending=[],chartVisits=[],amendment=null,pendingBindings=new Map();
  let generation=0,patientId=null,contextId=null,candidate=null,source='',busy=false,chartScroll=0,chartReturnPoint=null;
  let audioRecorder=null,audioStream=null,audioChunks=[],audioTimer=null,audioAbort=null,audioBlob=null;
  let audioStarted=0,audioDiscard=false,audioDraft=false,audioReady=false,audioReviewUnits=[],audioSuggestions=[],audioSuggestionDraft='',audioConsiderations=[],audioConsiderationsStatus='complete',audioToken=0,audioPreviewed=null,audioContextExpiresAt='';
  let audioTranscript='',audioRecoveryBinding='',audioProcessingFailure=null,audioView='closed';
  let captureMode='direct',directTimer=null,directCollapse=false;
  let heidiRequest=null;
  let heidiFocusStatus=null;
  let editorField=null;
  let saveAttempt=null;
  let reviewedTaskEffects='';
  let taskEffectsKey='';
  const MAX_AUDIO_BYTES=23*1024*1024;
  const session=crypto.randomUUID();
  const el=(parent,tag,value,cls)=>{const n=document.createElement(tag);if(value)n.textContent=value;if(cls)n.className=cls;parent.append(n);return n;};
  const button=(parent,label,fn)=>{const b=el(parent,'button',label,'clinical-secondary');b.type='button';b.onclick=fn;return b;};
  const date=v=>v?new Intl.DateTimeFormat('el-CY',{dateStyle:'medium',timeZone:'Asia/Nicosia'}).format(new Date(v.includes('T')?v:v.slice(0,10)+'T12:00:00Z')):'';
  const statuses={open:'Ανοικτή',awaiting_patient:'Αναμένεται από τον ασθενή',awaiting_result:'Αναμένεται αποτέλεσμα',resolved:'Ολοκληρώθηκε',cancelled:'Ακυρώθηκε',not_yet_indicated:'Δεν έχει ακόμη ένδειξη'};
  const roles={patient:'Ασθενής',clinician:'Γιατρός',secretary:'Γραμματεία',unspecified:'Δεν προσδιορίστηκε'};
  const chart=el($('visitWorkspacePatient'),'section','','patient-chart');chart.id='patientChart';
  const composer=el($('visitWorkspacePatient'),'section','','clinical-dia-composer');composer.id='captureComposer';composer.hidden=true;
  const composerTitle=el(composer,'h3','Νέα επίσκεψη');
  const captureIdentity=el(composer,'section','','capture-identity-review');
  captureIdentity.hidden=true;
  captureIdentity.setAttribute('role','alert');
  const amendmentNote=el(composer,'p','','clinical-muted');amendmentNote.hidden=true;
  const promptText=$('visitDiaNaturalPrompt').content.textContent.trim();
  const promptTools=el(composer,'section','','capture-dia-prompt');
  const promptCopy=button(promptTools,'Αντιγραφή οδηγίας για το Dia',async()=>{if(!await window.CockpitHome.copyDiaPrompt(promptText,promptStatus))promptDetails.open=true;});promptCopy.id='captureCopyDiaPrompt';
  const promptDetails=el(promptTools,'details');el(promptDetails,'summary','Δες την οδηγία για το Dia');
  const promptDisplay=el(promptDetails,'pre',promptText);promptDisplay.id='captureDiaPromptText';promptDisplay.tabIndex=0;
  const promptStatus=el(promptTools,'p','','clinical-muted');promptStatus.id='captureDiaPromptStatus';promptStatus.setAttribute('role','status');
  const readyPrompt=$('visitPreparedNotePrompt').content.textContent.trim();
  const readyPromptTools=el(composer,'section','','capture-dia-prompt');
  const readyPromptCopy=button(readyPromptTools,'Αντιγραφή prompt για το ChatGPT',async()=>{if(!await window.CockpitHome.copyDiaPrompt(readyPrompt,readyPromptStatus))readyPromptDetails.open=true;else readyPromptStatus.textContent='Αντιγράφηκε. Επικόλλησε το prompt στο ChatGPT.';});readyPromptCopy.id='captureCopyChatGPTPrompt';
  const readyPromptDetails=el(readyPromptTools,'details');el(readyPromptDetails,'summary','Δες το prompt για το ChatGPT');
  el(readyPromptDetails,'pre',readyPrompt).id='captureChatGPTPromptText';
  const readyPromptStatus=el(readyPromptTools,'p','','clinical-muted');readyPromptStatus.id='captureChatGPTPromptStatus';
  const modeTools=el(composer,'div','','capture-input-modes');modeTools.setAttribute('role','group');modeTools.setAttribute('aria-label','Τρόπος εισαγωγής');
  const directModeButton=button(modeTools,'Έτοιμο κείμενο · χωρίς AI',()=>setCaptureMode('direct'));directModeButton.id='captureModeDirect';
  const heidiModeButton=button(modeTools,'Σύνοψη Heidi με AI',()=>setCaptureMode('heidi'));heidiModeButton.id='captureModeHeidi';
  const aiModeButton=button(modeTools,'Ηχογράφηση / επεξεργασία AI',()=>setCaptureMode('ai'));aiModeButton.id='captureModeAI';
  const modeHelp=el(composer,'p','','clinical-muted capture-input-help');

  const dateLabel=el(composer,'label','Ημερομηνία επίσκεψης','capture-input-date');
  const visitDate=el(dateLabel,'input');visitDate.type='date';visitDate.id='captureDate';
  const audioPanel=el(composer,'section','','capture-web-audio');audioPanel.id='captureWebAudio';
  el(audioPanel,'h4','Καταγραφή επίσκεψης με μικρόφωνο');
  el(audioPanel,'p','Μετά τη Λήξη, ο ήχος αποστέλλεται στην OpenAI για μεταγραφή. Η μεταγραφή και, όταν υπάρχουν, το όνομα και η ημερομηνία γέννησης της επιλεγμένης καρτέλας αποστέλλονται στην OpenAI για το προσχέδιο.','clinical-muted');
  el(audioPanel,'p','Η OpenAI μπορεί να διατηρεί τη μεταγραφή και τα στοιχεία της καρτέλας σε αρχεία ελέγχου έως 30 ημέρες ή περισσότερο στις εξαιρέσεις της πολιτικής της. Έλεγξε το κλινικό κείμενο πριν την Αποθήκευση.','clinical-muted');
  const informedLabel=el(audioPanel,'label','');
  const informed=el(informedLabel,'input');informed.type='checkbox';informed.id='capturePatientInformed';
  informedLabel.append(document.createTextNode(' Ο ασθενής ενημερώθηκε για την ηχογράφηση, την επεξεργασία από OpenAI και τη διατήρηση που περιγράφεται παραπάνω, και συμφώνησε'));
  const audioStart=button(audioPanel,'Έναρξη',startAudio);audioStart.id='captureAudioStart';audioStart.disabled=true;
  const audioStop=button(audioPanel,'Λήξη',stopAudio);audioStop.id='captureAudioStop';audioStop.disabled=true;
  const audioStatus=el(audioPanel,'p','Έλεγχος διαθεσιμότητας…');audioStatus.id='captureAudioStatus';audioStatus.setAttribute('role','status');
  const audioRescue=el(audioPanel,'div','','capture-audio-rescue');audioRescue.hidden=true;
  const audioRetryUpload=button(audioRescue,'Επανάληψη αποστολής ήχου',retryAudioUpload);audioRetryUpload.id='captureAudioRetryUpload';
  const audioRetryProcess=button(audioRescue,'Επανάληψη επεξεργασίας',retryAudioProcessing);audioRetryProcess.id='captureAudioRetryProcess';
  const audioDownload=button(audioRescue,'Αποθήκευση ήχου στο Mac',downloadAudio);audioDownload.id='captureAudioDownload';
  const audioDiscardButton=button(audioRescue,'Απόρριψη προσωρινών δεδομένων',discardFailedAudio);audioDiscardButton.id='captureAudioDiscard';
  const audioRescueNote=el(audioRescue,'p','Ο ήχος και η μεταγραφή διατηρούνται μόνο σε αυτή την ανοιχτή σελίδα. Αν την κλείσεις ή την ανανεώσεις, χάνονται.','clinical-muted');
  const audioReview=el(composer,'section','','capture-audio-review');audioReview.hidden=true;
  el(audioReview,'h4','Έλεγχος ηχογράφησης και κλινικού κειμένου');
  const audioPatient=el(audioReview,'strong','');
  const audioTabs=el(audioReview,'div','','capture-audio-tabs');
  const audioTranscriptTab=button(audioTabs,'Μη επαληθευμένη μεταγραφή',()=>toggleAudioView('transcript'));audioTranscriptTab.id='captureAudioTranscriptTab';audioTranscriptTab.setAttribute('aria-pressed','false');
  const audioProcessedTab=button(audioTabs,'Επεξεργασμένο κλινικό κείμενο',()=>toggleAudioView('processed'));audioProcessedTab.id='captureAudioProcessedTab';audioProcessedTab.setAttribute('aria-pressed','false');
  const audioTranscriptPanel=el(audioReview,'section','','capture-audio-transcript');audioTranscriptPanel.id='captureAudioTranscriptPanel';audioTranscriptPanel.hidden=true;
  el(audioTranscriptPanel,'p','Η αυτόματη μεταγραφή μπορεί να περιέχει λάθη. Δεν αποθηκεύεται αυτόματα στον φάκελο.','clinical-muted');
  const audioTranscriptText=el(audioTranscriptPanel,'pre','');audioTranscriptText.id='captureAudioTranscriptText';audioTranscriptText.tabIndex=0;
  const audioProcessedUnavailable=el(audioReview,'p','Το επεξεργασμένο κλινικό κείμενο δεν είναι διαθέσιμο. Η μεταγραφή παραμένει ασφαλής σε αυτή την ανοιχτή σελίδα.','clinical-muted');audioProcessedUnavailable.id='captureAudioProcessedUnavailable';audioProcessedUnavailable.hidden=true;
  const audioSummary=el(composer,'section','','capture-audio-summary');audioSummary.id='captureAudioSummary';audioSummary.hidden=true;
  const resultHeading=el(audioSummary,'h4','Σύνοψη επίσκεψης');
  const audioSummaryText=el(audioSummary,'div','','patient-chart-grid');audioSummaryText.id='captureAudioSummaryText';
  const editSummary=button(audioSummary,'Επεξεργασία',()=>{if(candidate?.prepared_note){focusPreparedSource();return;}inputLabel.hidden=false;extractButton.hidden=captureMode==='direct';if(audioDraft)showAudioView('processed');});
  const sourceToggle=button(audioSummary,'Κείμενο εισόδου και ημερομηνία',toggleStructuredSource);
  sourceToggle.hidden=true;
  sourceToggle.setAttribute('aria-expanded','false');
  const audioFocused=el(audioReview,'div','','capture-audio-focused');
  const inputLabel=el(composer,'label','Σύνοψη επίσκεψης','capture-source-input');
  const input=el(inputLabel,'textarea');input.id='captureText';input.rows=7;
  input.placeholder='Επικόλλησε το φυσικό κείμενο της σύνοψης. Δεν χρειάζονται ειδικές επικεφαλίδες.';
  const extractButton=button(composer,'Προετοιμασία καταγραφής',extract);
  const review=el(composer,'div');review.id='captureReview';
  const previews=el(composer,'div');
  const captureActions=el(composer,'div','','capture-actions');
  const taskEffects=el(captureActions,'details','','capture-amendment-effects');
  taskEffects.hidden=true;
  const taskEffectsLabel=el(taskEffects,'summary','Αλλαγές στις υποχρεώσεις');
  const taskEffectsList=el(taskEffects,'ul');
  taskEffects.ontoggle=()=>{
    if(!taskEffects.open||taskEffects.hidden||!taskEffectsKey)return;
    reviewedTaskEffects=taskEffectsKey;
    if(!busy)saveButton.disabled=false;
  };
  const feedback=el(captureActions,'p');feedback.id='captureStatus';feedback.setAttribute('role','status');
  const saveButton=button(captureActions,'Αποθήκευση επίσκεψης και υποχρεώσεων',save);saveButton.id='captureSave';saveButton.hidden=true;
  const recoverSave=button(captureActions,'Έλεγχος αποθηκευμένης καρτέλας',()=>open(patientId));recoverSave.hidden=true;
  const closeComposer=button(captureActions,'Κλείσιμο',()=>{const previous=amendment;resetDraft();composer.hidden=true;chart.hidden=false;if(previous)showVisit(patientId,previous.encounter_id);});
  function updateCaptureMode(){
    resetStructuredDisplay();
    const direct=captureMode==='direct';
    const heidi=captureMode==='heidi';
    directModeButton.setAttribute('aria-pressed',String(direct));
    heidiModeButton.setAttribute('aria-pressed',String(heidi));
    aiModeButton.setAttribute('aria-pressed',String(captureMode==='ai'));
    readyPromptTools.hidden=!direct;promptTools.hidden=captureMode!=='ai';audioPanel.hidden=captureMode!=='ai'||Boolean(amendment);
    extractButton.hidden=direct;
    extractButton.textContent=heidi?'Επεξεργασία σύνοψης Heidi':'Προετοιμασία καταγραφής';
    modeHelp.textContent=direct?'Επικόλλησε ολόκληρη τη σημείωση. Εμφανίζεται αυτόματα χωρίς AI και αποθηκεύεται μόνο με την τελική Αποθήκευση.':'Η ηχογράφηση ή η προετοιμασία κειμένου χρησιμοποιεί AI. Η Αποθήκευση παραμένει δική σου ενέργεια.';
    input.placeholder=direct?'Επικόλλησε το έτοιμο κλινικό κείμενο με επικεφαλίδες. Διατηρούνται όλες οι ενότητες και το πλήρες κείμενο.':'Επικόλλησε το φυσικό κείμενο της σύνοψης για επεξεργασία από AI.';
    if(heidi){
      input.placeholder='Επικόλλησε τη σύνοψη από το Heidi.';
      modeHelp.textContent='Η επεξεργασία στέλνει τη σύνοψη και, αν υπάρχουν, το όνομα και την ημερομηνία γέννησης της επιλεγμένης καρτέλας στην OpenAI. Θα εμφανιστούν η καταγραφή και οι προτάσεις για την επόμενη επίσκεψη.';
    }
  }
  function setCaptureMode(mode){
    if(busy||audioRecorder||mode===captureMode)return;
    captureMode=mode;clearTimeout(directTimer);draftGeneration++;audioToken++;audioAbort?.abort();
    captureIdentity.hidden=true;captureIdentity.replaceChildren();heidiFocusStatus=null;
    // Keep recovery data and a previous audio candidate until a replacement succeeds.
    audioPreviewed=null;saveButton.hidden=true;previews.replaceChildren();audioSummary.hidden=true;review.hidden=true;inputLabel.hidden=false;
    updateCaptureMode();
    if(mode==='direct'&&input.value.trim())scheduleDirectImport();
    else {
      if(candidate?.prepared_note){candidate=null;contextId=null;}
      if(mode==='ai')loadAudioCapability();
      feedback.textContent=mode==='heidi'?'':'Επίλεξε ηχογράφηση ή πάτησε «Προετοιμασία καταγραφής» για επεξεργασία από AI.';
    }
  }
  const testButton=button($('visitPatientSearch').parentElement,'Δοκιμαστικός ασθενής',async()=>{
    try{const data=await request('/visit-capture/test-patient',{});await open(data.patient_id);}catch(e){testButton.textContent=e.message;}
  });testButton.id='captureTestPatient';
  async function request(path,body,signal){
    const r=await fetch('/clinical'+path,{method:body===undefined?'GET':'POST',credentials:'same-origin',cache:'no-store',
      signal,headers:{'Content-Type':'application/json'},...(body===undefined?{}:{body:JSON.stringify(body)})});
    if(!r.ok){
      if(path==='/visit-capture/import'&&(r.status===422||r.status===413)){
        const error=await r.json().catch(()=>null);throw Error(typeof error?.detail==='string'?error.detail:'Το κείμενο δεν εισήχθη. Διατηρείται ολόκληρο για διόρθωση.');
      }
      if(r.status===503){
        const error=await r.json().catch(()=>null);
        if(error?.detail?.code==='provider_budget_exhausted')throw Error('Το διαθέσιμο υπόλοιπο επεξεργασίας έχει εξαντληθεί. Το κείμενό σου διατηρήθηκε· χρειάζεται ανανέωση του υπολοίπου του παρόχου.');
      }
      if(r.status===401)window.dispatchEvent(new Event('clinical:request-login'));
      const failure=Error(r.status===401?'Συνδέσου από την Πρόσβαση.':r.status===409?'Ο φάκελος άλλαξε. Άνοιξέ τον ξανά πριν συνεχίσεις.':
        r.status===502||r.status===503?'Η μετατροπή δεν είναι διαθέσιμη αυτή τη στιγμή. Το κείμενο διατηρήθηκε.':'Η ενέργεια δεν ολοκληρώθηκε. Δοκίμασε ξανά.');failure.status=r.status;throw failure;
    }return r.json();
  }
  // A title's relative interval is only a suggested date. The clinician
  // explicitly adopts it and saves; no NLP or silent deadline mutation.
  function dateSuggestion(description, sourceDate){
    if(typeof sourceDate!=='string'||! /^\d{4}-\d{2}-\d{2}$/.test(sourceDate))return null;
    const [year,month,day]=sourceDate.split('-').map(Number);
    const valid=new Date(Date.UTC(year,month-1,day,12));
    if(valid.getUTCFullYear()!==year||valid.getUTCMonth()!==month-1||valid.getUTCDate()!==day)return null;
    const words=String(description||'').normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLocaleLowerCase('el');
    const match=words.match(/(?:^|\s)(?:σε|μετα\s+απο)\s+(\d+(?:[,.]\d+)?)\s+(μηνα|μηνες|χρονο|χρονια|ετος|ετη)(?=$|[^\p{L}])/u);
    if(!match)return null;
    const quantity=Number(match[1].replace(',','.')),unit=match[2];
    if(!Number.isFinite(quantity)||quantity<=0)return null;
    const years=/^(χρονο|χρονια|ετος|ετη)$/.test(unit);
    if(quantity>(years?10:120))return null;
    const totalMonths=years?quantity*12:quantity;
    let whole=Math.floor(totalMonths),fraction=totalMonths-whole;
    // A half-month has no exact calendar definition; suggest ~15 days.
    if(!(Math.abs(fraction)<1e-9||Math.abs(fraction-0.5)<1e-9))return null;
    const first=new Date(Date.UTC(year,month-1+whole,1,12));
    const y=first.getUTCFullYear(),m=first.getUTCMonth();
    const last=new Date(Date.UTC(y,m+1,0,12)).getUTCDate();
    const result=new Date(Date.UTC(y,m,Math.min(day,last)+(fraction>0.25?15:0),12));
    return {date:result.toISOString().slice(0,10),
      approximate:fraction>0.25, sourceDate};
  }
  // Shared *non-authoritative* suggestion helper for chart and Obligations UI.
  window.CockpitObligationDateSuggestion=dateSuggestion;
  function pendingControls(disabled){for(const b of chart.querySelectorAll('.pending-checkpoint-actions button,.pending-checkpoint-actions select,.pending-stage button,.pending-open,.pending-metadata-editor input,.pending-metadata-editor select,.pending-metadata-editor button'))b.disabled=disabled;}
  function resetDraft(){$("pvReminders")?.remove();heidiRequest?.abort();heidiRequest=null;heidiFocusStatus=null;captureIdentity.hidden=true;captureIdentity.replaceChildren();saveAttempt=null;for(const c of composer.querySelectorAll('button,input,textarea,select'))c.disabled=false;clearTimeout(directTimer);captureMode='direct';directCollapse=false;discardAudio();amendment=null;pendingBindings=new Map();composerTitle.textContent='Νέα επίσκεψη';amendmentNote.hidden=true;saveButton.textContent='Αποθήκευση επίσκεψης και υποχρεώσεων';closeComposer.disabled=false;chart.hidden=false;promptStatus.textContent='';readyPromptStatus.textContent='';pendingControls(false);draftGeneration++;contextId=null;candidate=null;source='';busy=false;input.value='';inputLabel.hidden=false;extractButton.hidden=false;review.replaceChildren();review.hidden=false;previews.replaceChildren();feedback.textContent='';saveButton.hidden=true;extractButton.disabled=false;input.disabled=false;visitDate.disabled=false;audioPanel.hidden=false;audioReview.hidden=true;audioFocused.replaceChildren();audioFocused.hidden=false;audioDraft=false;audioReviewUnits=[];audioSuggestions=[];audioSuggestionDraft='';audioConsiderations=[];audioConsiderationsStatus='complete';audioPreviewed=null;audioContextExpiresAt='';audioReady=false;audioStart.disabled=true;audioStop.disabled=true;informed.checked=false;audioStatus.textContent='Έλεγχος διαθεσιμότητας…';updateCaptureMode();}
  function reset(){window.CockpitPatients?.clear();for(const dialog of chart.querySelectorAll('dialog[open]'))dialog.close();pendingBusy=false;chartPending=[];chartVisits=[];chartScroll=0;chartReturnPoint=null;journeyObserver?.disconnect();journeyObserver=null;generation++;patientId=null;chart.replaceChildren();resetDraft();composer.hidden=true;}
  function factList(parent,items){const list=el(parent,'ul');for(const item of items)el(list,'li',typeof item==='string'?item:item.text);}
  function facts(parent,title,items){if(!items?.length)return;el(parent,'h4',title);factList(parent,items);}
  function compactFacts(parent,title,items,limit,edit,key,foldLong=true){
    if(!items.length&&!edit)return;
    const section=el(parent,'section','','capture-result-section');
    const header=el(section,'div','','capture-result-heading');
    el(header,'h4',title);
    if(edit){
      const control=button(header,'Διόρθωση',edit);
      control.setAttribute('aria-label','Διόρθωση · '+title);
      control.dataset.editField=key;
    }
    if(!items.length)return section;
    // Keep complete statements together, including qualifications and negation.
    const canShow=(item,index)=>index<limit&&(!foldLong||(typeof item==='string'?item:item.text)?.length<=320);
    const first=items.filter(canShow);
    if(first.length)factList(section,first);
    if(first.length<items.length){
      const details=el(section,'details');
      const remaining=items.filter((item,index)=>!canShow(item,index));
      el(details,'summary',(key==='pending'?'Προβολή υποχρεώσεων':'Περισσότερα στοιχεία')+' ('+remaining.length+')');
      factList(details,remaining);
    }
    return section;
  }
  function clinicalFull(parent,v){
    if(v.prepared_note){
      preparedNoteDisplay(parent,v.prepared_note.text);
      return;
    }
    for(const [key,title] of [['reason_for_visit','Λόγος παρακολούθησης'],['history','Ιστορικό'],['what_changed','Μεταβολές'],['findings','Συμπτώματα / ευρήματα'],['clinical_impression','Εκτίμηση'],['options_discussed','Επιλογές που συζητήθηκαν'],['recommendations','Θεραπεία / συστάσεις'],['decisions','Αποφάσεις / πλάνο'],['completed_actions','Ενέργειες που ολοκληρώθηκαν'],['patient_preferences','Προτιμήσεις ασθενούς'],['follow_up','Παρακολούθηση / επόμενα βήματα'],['safety_net','Οδηγίες επανεπικοινωνίας'],['administrative_notes','Διοικητικές σημειώσεις'],['uncertainties','Αβεβαιότητες']]){
      const items=key==='reason_for_visit'?(v[key]?[v[key]]:[]):v[key];facts(parent,title,items);
    }
    facts(parent,'Αγωγή',(v.medications||[]).map(m=>[({prescribed:'Έναρξη',continued:'Συνέχιση',stopped:'Διακοπή'})[m.action],m.name,m.dose,m.frequency,m.route,m.duration?m.duration.value+' '+m.duration.unit:null].filter(Boolean).join(' · ')));
    if(v.next_contact)facts(parent,'Επόμενη επαφή',[[v.next_contact.when,v.next_contact.time,v.next_contact.purpose,...(v.next_contact.assess||[])].filter(Boolean).join(' · ')]);
    if(v.coding?.gesy_coded?.length||v.coding?.coding_complete){
      facts(parent,'Κωδικοποίηση',(v.coding.gesy_coded||[]).map(item=>[item.system,item.code,item.title].filter(Boolean).join(' · ')));
      el(parent,'p',v.coding.coding_complete?'Κωδικοποίηση: πλήρης.':'Κωδικοποίηση: δεν έχει δηλωθεί πλήρης.','clinical-muted');
    }
  }
  const noteKey=s=>String(s).normalize('NFD').replace(/[\u0300-\u036f]/g,'').trim().replace(/:$/,'').toLocaleLowerCase('el');
  function preparedSections(text){
    const result=[];let title='',lines=[],start=0;
    const flush=()=>{if(title||lines.length)result.push({title,key:noteKey(title),text:lines.join('\n').trim(),start});};
    for(const match of text.matchAll(/[^\r\n]*(?:\r\n|\r|\n|$)/g)){
      if(!match[0])continue;
      const line=match[0].replace(/[\r\n]+$/,'');
      const h=line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/)||line.match(/^\s*(?:\*\*|__)(.+?)(?:\*\*|__)\s*:?[ \t]*(.*)$/)||(!/^\s*[-*•\d]/.test(line)&&line.match(/^\s*([^:]{1,160}):[ \t]*(.*)$/));
      if(h){flush();start=match.index;title=h[1].replace(/:$/,'');lines=h[2]?[h[2]]:[];}else lines.push(line);
    }flush();return result;
  }
  const contactSections=new Set(['επομενη επαφη','επομενη επισκεψη','παρακολουθηση και επομενη επισκεψη','ημερομηνια επομενης επαφης','ημερομηνια επομενης επισκεψης']);
  const greekMonths='ιανουαριου φεβρουαριου μαρτιου απριλιου μαιου ιουνιου ιουλιου αυγουστου σεπτεμβριου οκτωβριου νοεμβριου δεκεμβριου'.split(' ');
  const greekDate=new RegExp('(?<![\\d/])([0-3]?\\d)\\s+('+greekMonths.join('|')+')\\s+(20\\d{2})(?!\\d)','gu');
  function explicitDates(text){
    const dates=new Set();
    const add=(year,month,day)=>{
      const iso=[year,String(month).padStart(2,'0'),String(day).padStart(2,'0')].join('-');
      const dt=new Date(iso+'T12:00:00Z');
      if(Number.isFinite(dt.getTime())&&dt.toISOString().slice(0,10)===iso)dates.add(iso);
    };
    for(const [,year,month,day] of text.matchAll(/(?<![\d/-])(20\d{2})-(\d{2})-(\d{2})(?![\d/-])/g))add(year,month,day);
    for(const [,day,month,year] of text.matchAll(/(?<![\d/-])(\d{1,2})[/.-](\d{1,2})[/.-](20\d{2})(?![\d/-])/g))add(year,month,day);
    for(const [,day,month,year] of noteKey(text).matchAll(greekDate))add(year,greekMonths.indexOf(month)+1,day);
    return [...dates];
  }
  function appointmentDate(line,allowBare=false){
    const text=noteKey(line).replace(/^[-*•]\s+/,'');
    const labelled=text.match(/^(?:(?:ημερομηνια )?επομεν(?:ο ραντεβου|η επαφη|η επισκεψη|ης επαφης|ης επισκεψης)\s*:|(?:επομεν(?:ο ραντεβου|η επαφη|η επισκεψη)|ραντεβου)\s+(?:στις|την))\s*(.*)$/u);
    const dateText=labelled?.[1]??(allowBare?text:'');
    const exact=dateText.match(/^((?:20\d{2}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]20\d{2}|\d{1,2}\s+\p{L}+\s+20\d{2}))\s*\.?$/u);
    return {labelled:Boolean(labelled),date:exact?explicitDates(exact[1])[0]??null:null};
  }
  function focusPreparedSource(section){
    if(busy||!candidate?.prepared_note)return;
    composer.classList.add('capture-show-source');
    inputLabel.hidden=false;
    input.focus();
    if(section)input.setSelectionRange(section.start,section.start);
  }
  function renderDraftChecks(parent,{taskChecks=true}={}){
    const draft=candidate;
    const checks=[];
    const note=draft.prepared_note?.text;
    const sections=note?preparedSections(note.replace(/\r\n?/g,'\n')):[];
    const open=(key,section)=>()=>{
      if(note)focusPreparedSource(section);
      else if(audioDraft){
        showAudioView('processed');
        review.querySelector('[data-field="'+key+'"] :is(input,textarea,select)')?.focus();
      }else openSectionEditor(key);
    };
    const contact=draft.next_contact;
    if(note){
      const contacts=sections.filter(s=>contactSections.has(s.key)&&s.text);
      const dated=contacts.flatMap(section=>section.text.split('\n').map(line=>({
        section,date:appointmentDate(line,section.key!=='παρακολουθηση και επομενη επισκεψη').date,
      }))).filter(item=>item.date);
      const dates=[...new Set(dated.map(item=>item.date))];
      if(dates.length>1)checks.push({text:'Επόμενη επαφή · αναφέρονται διαφορετικές ημερομηνίες ('+dates.map(date).join(' / ')+'). Επιβεβαίωσε τη σωστή.',edit:open('next_contact',dated[0].section)});
      const entry=contacts.find(s=>s.key!=='παρακολουθηση και επομενη επισκεψη'&&
        /^(?:τον\s+)?(?:ιανουαριο|φεβρουαριο|μαρτιο|απριλιο|μαιο|ιουνιο|ιουλιο|αυγουστο|σεπτεμβριο|οκτωβριο|νοεμβριο|δεκεμβριο)ς?\s+20\d{2}\.?$/u.test(noteKey(s.text)));
      if(entry)checks.push({text:'Επόμενη επαφή · έλεγξε την ακριβή ημέρα εφόσον έχει οριστεί.',edit:open('next_contact',entry)});
      const hasDose=text=>/\d\s*(?:mg|mcg|μg|g|ml|iu|μονάδ|δισκ|κάψουλ|σταγόν)/iu.test(text);
      for(const meds of sections.filter(s=>['νεα αγωγη','φαρμακευτικη αγωγη','αγωγη','φαρμακα'].includes(s.key)&&s.text)){
        const bullets=meds.text.split(/^\s*[-*•]\s+/m).slice(1).map(text=>text.trim()).filter(Boolean);
        const missing=bullets.filter(text=>!hasDose(text)&&!/^(?:καμια|κανενα|χωρις|δεν|διακοπη)(?:\s|$)/u.test(noteKey(text)));
        for(const text of missing)checks.push({text:'Αγωγή · έλεγξε αν αναγράφεται η συμφωνημένη δόση για «'+text.split('\n')[0]+'».',edit:open('medications',meds)});
        if(!bullets.length&&!hasDose(meds.text)&&!/^(?:καμια|κανενα|χωρις|δεν|διακοπη)(?:\s|$)/u.test(noteKey(meds.text))){
          checks.push({text:'Αγωγή · έλεγξε αν η συμφωνημένη δόση αναγράφεται καθαρά.',edit:open('medications',meds)});
        }
      }
    }else if(contact){
      const stated=appointmentDate(contact.purpose);
      if(stated.date&&stated.date!==contact.when){
        checks.push({text:'Επόμενη επαφή · το κείμενο αναφέρει '+date(stated.date)+'.',edit:open('next_contact'),
          action:'Χρήση '+date(stated.date),apply:()=>{
            if(busy||candidate!==draft)return;
            contact.when=stated.date;edited(contact);showDraftSummary();
          }});
      }else if((stated.labelled&&!stated.date)||!contact.when){
        checks.push({text:'Επόμενη επαφή · επιβεβαίωσε την ημερομηνία, εφόσον έχει οριστεί.',edit:open('next_contact')});
      }
    }
    for(const med of draft.medications||[]){
      if(!['prescribed','continued'].includes(med.action)||!med.name?.trim()||med.dose?.trim())continue;
      checks.push({text:med.name+' · λείπει η δόση από την καταγραφή.',edit:open('medications')});
    }
    const taskSection=sections.find(s=>s.key==='υποχρεωσεις');
    let unassignedReadyTasks=0;
    for(const item of taskChecks?(draft.pending||[]):[]){
      const binding=pendingBindings.get(item);
      const unchanged=binding&&amendment?.originals.get(binding)===JSON.stringify(item);
      const current=unchanged?chartPending.find(p=>p.pending_id===binding):item;
      if(!current||!['open','awaiting_patient','awaiting_result'].includes(current.status)||!item.description?.trim())continue;
      const text=noteKey(item.description);
      const noOwner=!current.responsible_role||current.responsible_role==='unspecified';
      const ownerInText=note&&/υπευθυν(?:ος|η)\s*:\s*\p{L}/u.test(text);
      const noTiming=!current.review_date&&!item.trigger&&!/(?:προθεσμια|ημερομηνια|χρονος)\s*:/u.test(text)&&
        !explicitDates(item.description).length&&!dateSuggestion(item.description,draft.encounter_date);
      const missing=[noOwner&&!ownerInText?'ποιος την αναλαμβάνει':null,noTiming?'πότε χρειάζεται':null].filter(Boolean);
      if(missing.length)checks.push({text:item.description.split('\n')[0]+' · '+missing.join(' και ')+';',edit:open('pending',taskSection)});
      if(noOwner&&note)unassignedReadyTasks++;
    }
    if(unassignedReadyTasks)checks.push({text:unassignedReadyTasks+' χωρίς ανάθεση · το έτοιμο κείμενο διατηρεί τον υπεύθυνο ως σημείωση.'});
    if(!checks.length)return;
    const section=el(parent,'section','','capture-draft-checks');
    el(section,'h4','Σημεία προς έλεγχο');
    const render=(root,items)=>{
      const list=el(root,'ul');
      for(const check of items){
        const line=el(list,'li');el(line,'span',check.text);
        if(check.edit)button(line,'Διόρθωση',check.edit).setAttribute('aria-label','Διόρθωση · '+check.text);
        if(check.apply)button(line,check.action,check.apply);
      }
    };
    render(section,checks.slice(0,3));
    if(checks.length>3){
      const more=el(section,'details');
      el(more,'summary','Άλλα σημεία ('+(checks.length-3)+')');
      render(more,checks.slice(3));
    }
  }
  function compactSource(text,limit=2,whole=false){
    // A complete source paragraph, never a cut sentence or a rewritten fact.
    const paragraphs=String(text||'').trim().split(/\n\s*\n/);
    let first=whole?paragraphs.join('\n\n'):paragraphs[0];
    if(!whole&&paragraphs[1]&&/^(?:όμως|ωστόσο|μόνο|εφόσον|αφού|εκτός|υπό|προηγείται|πρώτα|δεν)/i.test(paragraphs[1]))first+='\n\n'+paragraphs[1];
    if(!whole&&/^(?:\d+[.)]|[-*•])\s/.test(first))first=first.split(/\n(?=(?:\d+[.)]|[-*•])\s)/).slice(0,limit).join('\n');
    return first&&first.length<=1500?first:null;
  }
  function isHeidiVisit(visit){
    return visit.source_bindings?.some(binding=>binding.role==='heidi_today');
  }
  function heidiAdviceGrounded(visit,item){
    const groups={finding:'findings',impression:'clinical_impression',decision:'decisions',
      follow_up:'follow_up',history:'history',uncertainty:'uncertainties',safety:'safety_net',
      recommendation:'recommendations',option:'options_discussed'};
    const anchors=item.source_anchors||[];
    const legacy=!anchors.length;
    if(!legacy&&anchors.length!==item.source_excerpts.length)return false;
    const facts=Object.entries(groups).flatMap(([kind,key])=>
      (visit[key]||[]).map(f=>({kind,certainty:f.certainty,text:f.text})));
    const textKey=text=>String(text||'').normalize('NFC').trim().replace(/\s+/gu,' ').replace(/\.$/u,'');
    return item.source_excerpts.every((excerpt,index)=>{
      if(!excerpt?.trim())return false;
      const matches=facts.filter(f=>f.text===excerpt);
      if(legacy)return matches.some(f=>f.certainty==='certain'&&!['recommendation','option'].includes(f.kind));
      const distinct=new Set(facts.filter(f=>textKey(f.text)===textKey(excerpt)).map(f=>f.kind+'|'+f.certainty));
      return distinct.size===1&&matches.some(f=>f.kind===anchors[index].kind&&f.certainty===anchors[index].certainty&&
        (f.certainty==='certain'||f.kind==='uncertainty'));
    });
  }
  function clinicalSummary(parent,v,edit,{showFocus=true,showEmptyFocus=false,detailParent=parent}={}){
    const compact=el(parent,'div','','clinical-compact-overview');
    if(showFocus)renderNextFocus(compact,v,{showEmpty:showEmptyFocus});
    if(v.prepared_note){
      const sections=preparedSections(v.prepared_note.text),shown=new Set();
      const show=(label,keys,limit=2,whole=false)=>{const item=sections.find(s=>keys.includes(s.key)&&s.text);if(!item||shown.has(item))return;const text=compactSource(item.text,limit,whole);if(text){el(compact,'h4',label);el(compact,'p',text,'compact-note-text');shown.add(item);}else{el(compact,'p',label+': διαθέσιμο στην πλήρη καταγραφή.','clinical-muted');}};
      const dedicated=sections.some(s=>s.key==='κλινικη εικονα'&&s.text);
      if(dedicated)show('Κλινική εικόνα',['κλινικη εικονα']);
      else{
        el(compact,'p','Επιλεγμένα αποσπάσματα της υπάρχουσας καταγραφής · όλα τα στοιχεία παρακάτω.','clinical-muted');
        show('Σκοπός',['λογος επισκεψης','λογος παρακολουθησης']);
        show('Κλινική κατάσταση',['παρουσα νοσος και συμπτωματα','κλινικη κατασταση','συμπτωματα']);
        show('Εκτίμηση',['εκτιμηση και διαγνωσεις','κλινικη εκτιμηση','εκτιμηση'],1);
      }
      show('Πλάνο / παρακολούθηση',['πλανο και παρακολουθηση','θεραπευτικο πλανο και οδηγιες','θεραπευτικο πλανο','πλανο'],4,true);
      show('Επόμενη επίσκεψη',[...contactSections,'παρακολουθηση'],3);
      show('Προτάσεις για την επόμενη επίσκεψη · προς κρίση',['προτασεις για την επομενη επισκεψη','προτασεις ai για την επομενη επισκεψη','προτεινομενα σημεια επομενης επισκεψης'],3);
      for(const s of sections)if(['ποτε χρειαζεται νωριτερη επικοινωνια','οδηγιες επανεπικοινωνιας','safety-net'].includes(s.key)&&s.text){el(compact,'h4','Οδηγίες επανεπικοινωνίας');el(compact,'p',s.text,'compact-note-text');}
    }else{
      const show=(key,title,items,limit=1)=>compactFacts(compact,title,items,limit,edit&&(items.length||key==='reason_for_visit')?()=>edit(key):null,key);
      show('reason_for_visit','Σκοπός',!v.reason_is_unspecified&&v.reason_for_visit?[v.reason_for_visit]:[]);
      for(const [key,title] of [['clinical_impression','Εκτίμηση'],['decisions','Αποφάσεις'],['recommendations','Θεραπεία / οδηγίες'],['findings','Ευρήματα'],['follow_up','Παρακολούθηση']]){
        show(key,title,v[key]||[]);
      }
      show('medications','Αγωγή',(v.medications||[]).map(m=>[m.name,enums.action[m.action],m.dose,m.frequency,m.route,m.duration?m.duration.value+' '+m.duration.unit:null].filter(Boolean).join(' · ')),2);
      if(v.next_contact){
        const {when,time,purpose,assess}=v.next_contact;
        show('next_contact','Επόμενη επαφή',[[when,time].filter(Boolean).join(' · '),purpose,...(assess||[])].filter(Boolean),2);
      }
      const safety=v.safety_net||[];
      compactFacts(compact,'Οδηγίες επανεπικοινωνίας',safety,safety.length,edit&&safety.length?()=>edit('safety_net'):null,'safety_net',false);
      show('uncertainties','Αβεβαιότητες',v.uncertainties||[]);
    }
    if(!compact.textContent.trim())el(compact,'p','Η πλήρης σημείωση είναι διαθέσιμη παρακάτω.');
    const full=el(detailParent,'details','','clinical-full-record');el(full,'summary','Πλήρης κλινική καταγραφή');
    if(detailParent!==parent)full.classList.add('patient-chart-card');
    el(full,'p','Όλα τα στοιχεία διατηρούνται εδώ. Η κύρια προβολή δείχνει επιλεγμένα σημεία για γρήγορη ανάγνωση.','clinical-muted');
    if(v.reason_is_unspecified)el(full,'p','Ο σκοπός δεν ταξινομήθηκε αυτόματα. Ο τίτλος «Κλινική καταγραφή» είναι ουδέτερη ένδειξη.','clinical-muted');
    clinicalFull(full,v);
  }
  function renderNextFocus(parent,v,{showEmpty=false,status=null}={}){
    const heidi=isHeidiVisit(v);
    if(!v.next_visit_focus?.length&&!(heidi&&showEmpty))return;
    const section=el(parent,'section','','next-visit-focus');
    el(section,'h4',heidi?'Για την επόμενη επίσκεψη':'Προτεινόμενα σημεία επόμενης επίσκεψης');
    const draft=v===candidate&&!composer.hidden;
    if(!v.next_visit_focus?.length){
      const message=status==='unavailable'||status==='input_limit'
        ?'Οι προτάσεις AI δεν ήταν διαθέσιμες.'
        :status==='insufficient_evidence'
          ?'Η σύνοψη δεν έδωσε αρκετά σαφή κλινικά στοιχεία για πρόταση.'
          :draft?'Δεν υπάρχουν προτάσεις AI για επανέλεγχο σε αυτή την καταγραφή.'
            :'Δεν αποθηκεύτηκαν προτάσεις AI για αυτή την επίσκεψη.';
      el(section,'p',message,'clinical-muted');return section;
    }
    el(section,'p',heidi?'Κλινικές προτάσεις AI · προς κρίση'
      :'Προτάσεις AI με βάση τον σκοπό της επίσκεψης. Δεν είναι αποφάσεις ή υποχρεώσεις. Διατηρούνται με την τελική Αποθήκευση.','clinical-muted');
    for(const item of [...v.next_visit_focus]){
      const article=el(section,'article');el(article,'strong',item.text);
      el(article,'p',item.rationale);
      const why=el(article,'details');el(why,'summary','Σύνδεση με τον σκοπό');el(why,'p','Σκοπός: '+item.purpose,'clinical-muted');
      if(item.evidence_basis==='saved_visit')el(why,'p','Από την αποθηκευμένη επίσκεψη','clinical-muted');
      if(item.provenance?.includes('heidi_today')){
        for(const [index,excerpt] of (item.source_excerpts||[]).entries()){
          if(item.source_anchors?.[index]?.kind==='uncertainty')el(why,'small','Καταγεγραμμένη αβεβαιότητα');
          el(why,'blockquote',excerpt,'clinical-preview-text');
        }
      }
      if(draft)button(article,'Αφαίρεση πρότασης',()=>{v.next_visit_focus.splice(v.next_visit_focus.indexOf(item),1);edited();showDraftSummary();});
    }
    return section;
  }
  function preparedNoteDisplay(parent,text){
    // Display exact original using textContent. Headings are styled without rewriting.
    const body=el(parent,'div','','prepared-clinical-note');
    const lines=text.split(/\r?\n/);let paragraph=[];
    const flush=()=>{if(paragraph.length){el(body,'p',paragraph.join('\n'),'clinical-preview-text');paragraph=[];}};
    for(const line of lines){
      const match=line.match(/^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$/)||line.match(/^\s*(?:\*\*|__)(.+?)(?:\*\*|__)\s*:?[ \t]*(.*)$/)||(!/^\s*[-*•\d]/.test(line)&&line.match(/^\s*([^:]{1,160}):[ \t]*(.*)$/));
      if(match){flush();const title=match[1].replace(/:$/,'');el(body,'h4',title);if(/προτ[αά]σεις\s+ai/i.test(title))el(body,'p','Προτάσεις AI — δεν αποτελούν αποφάσεις ή συμφωνημένες υποχρεώσεις.','clinical-muted');if(match[2])paragraph.push(match[2]);}
      else paragraph.push(line);
    }flush();
    button(body,'Αντιγραφή πλήρους σημείωσης',async()=>{const status=el(body,'p','','clinical-muted');if(await window.CockpitHome.copyDiaPrompt(text,status))status.textContent='Αντιγράφηκε η πλήρης σημείωση.';});
  }
  function showDraftSummary(){
    if(!candidate||candidate.source_identity_state!=='consistent')return;
    if(isStructuredDraft()){showStructuredDraft();return;}
    audioSummaryText.replaceChildren();
    if(candidate.prepared_note){
      composer.classList.add('capture-result-ready');
      amendmentNote.hidden=true;
      if(amendment)resultHeading.hidden=true;
    }
    renderDraftChecks(audioSummaryText);
    const clinical=el(audioSummaryText,'section','','patient-chart-card');clinicalSummary(clinical,candidate);
    const pending=el(audioSummaryText,'section','','patient-chart-card');el(pending,'h3','Προτεινόμενες υποχρεώσεις');
    facts(pending,'Από τη σύνοψη',(candidate.pending||[]).map(p=>p.description));
    if(!candidate.pending?.length)el(pending,'p','Δεν καταγράφηκαν νέες υποχρεώσεις.');
    if(!audioSummary.querySelector('.draft-summary-note'))el(audioSummary,'p','Προσχέδιο για τον εμφανιζόμενο ασθενή — αποθηκεύεται μόνο με «Αποθήκευση».','clinical-muted').classList.add('draft-summary-note');
    audioSummary.hidden=false;chart.hidden=true;audioPanel.hidden=true;
    if(!candidate.prepared_note||((directCollapse||amendment)&&!composer.classList.contains('capture-show-source')))inputLabel.hidden=true;
    extractButton.hidden=true;
    showAmendmentEffects();
  }
  function isStructuredDraft(){
    return candidate && !candidate.prepared_note && !audioDraft && candidate.source_identity_state==='consistent';
  }
  function resetStructuredDisplay(){
    editorField=null;
    composer.classList.remove('capture-result-ready','capture-show-source');
    resultHeading.textContent='Σύνοψη επίσκεψης';
    resultHeading.hidden=false;
    audioSummaryText.hidden=false;
    editSummary.hidden=false;
    sourceToggle.hidden=true;
    sourceToggle.setAttribute('aria-expanded','false');
    recoverSave.hidden=true;
    taskEffects.hidden=true;
    taskEffects.open=false;
    taskEffectsList.replaceChildren();
    taskEffectsKey='';
    reviewedTaskEffects='';
  }
  function toggleStructuredSource(){
    if(busy||!isStructuredDraft())return;
    const visible=composer.classList.toggle('capture-show-source');
    sourceToggle.setAttribute('aria-expanded',String(visible));
    inputLabel.hidden=!visible;
    extractButton.hidden=!visible;
    if(visible)input.focus();
  }
  function openSectionEditor(key){
    if(busy)return;
    editorField=key;
    audioSummary.hidden=true;
    drawReview();
    review.querySelector('h4')?.focus();
  }
  function closeSectionEditor(){
    if(busy)return;
    const key=editorField;
    editorField=null;
    showStructuredDraft();
    const primary=audioSummaryText.querySelector('[data-edit-field="'+key+'"]');
    (primary?.getClientRects().length?primary:audioSummaryText.querySelector('.capture-more-fields > summary'))?.focus();
  }
  function showStructuredDraft(){
    if(editorField)return;
    composer.classList.add('capture-result-ready');
    resultHeading.textContent='Καταγραφή · '+date(candidate.encounter_date);
    resultHeading.hidden=Boolean(amendment);
    if(amendment){
      composerTitle.textContent='Επεξεργασία επίσκεψης · '+date(candidate.encounter_date);
      amendmentNote.hidden=!amendment.omitted_visit_focus;
      if(amendment.omitted_visit_focus)amendmentNote.textContent='Οι παλιότερες προτάσεις AI που χρειάζονται νέο έλεγχο της πηγής δεν περιλαμβάνονται στην προς αποθήκευση διόρθωση.';
    }
    audioSummaryText.replaceChildren();
    const heidi=isHeidiVisit(candidate);
    const overview=el(audioSummaryText,'div','','capture-result-overview');
    const clinical=el(overview,'section','','capture-result-clinical');
    el(clinical,'h4','Κλινική εικόνα');
    clinicalSummary(clinical,candidate,openSectionEditor,{showFocus:false});
    const focus=renderNextFocus(overview,candidate,{showEmpty:true,status:heidiFocusStatus});
    if(heidi&&amendment&&!candidate.reason_is_unspecified){
      el(focus,'p','Ο έλεγχος στέλνει τα κλινικά στοιχεία της αποθηκευμένης επίσκεψης στο AI.','clinical-muted');
      const reviewButton=button(focus,'Έλεγχος επίσκεψης με AI',reviewSavedVisit);
      reviewButton.title='Χρησιμοποιεί τα κλινικά στοιχεία της αποθηκευμένης επίσκεψης για προτάσεις επανελέγχου.';
    }
    if(heidi||candidate.next_visit_focus?.length)overview.classList.add('has-visit-focus');
    renderDraftChecks(audioSummaryText,{taskChecks:!heidi});
    const obligations=(candidate.pending||[]).map(p=>[p.description,p.trigger,p.review_date,roles[p.responsible_role]].filter(Boolean).join(' · '));
    if(!heidi||obligations.length){
      const tasks=compactFacts(audioSummaryText,'Υποχρεώσεις',obligations,heidi?0:2,()=>openSectionEditor('pending'),'pending');
      if(!obligations.length)el(tasks,'p','Καμία νέα υποχρέωση.','clinical-muted');
    }
    if(!amendment)saveButton.textContent=heidi&&!obligations.length?'Αποθήκευση επίσκεψης':'Αποθήκευση επίσκεψης και υποχρεώσεων';
    const more=el(audioSummaryText,'details','','capture-more-fields');
    el(more,'summary','Περισσότερα πεδία');
    const directlyEditable=new Set([...audioSummaryText.querySelectorAll('[data-edit-field]')].map(control=>control.dataset.editField));
    for(const key of Object.keys(labels)){
      if(!Object.hasOwn(candidate,key)||directlyEditable.has(key))continue;
      button(more,labels[key],()=>openSectionEditor(key)).dataset.editField=key;
    }
    sourceToggle.hidden=false;
    editSummary.hidden=true;
    audioSummary.hidden=false;
    chart.hidden=true;
    audioPanel.hidden=true;
    const sourceVisible=composer.classList.contains('capture-show-source');
    inputLabel.hidden=!sourceVisible;
    extractButton.hidden=!sourceVisible;
    review.replaceChildren();
    review.hidden=true;
    showAmendmentEffects();
  }
  async function reviewSavedVisit(){
    if(busy||!amendment||!candidate||!patientId)return;
    const editing=amendment,id=patientId,ticket=generation,draftTicket=draftGeneration;
    const before=JSON.stringify(candidate),expected=editing.expected_token;
    const controller=new AbortController();heidiRequest=controller;
    const active=()=>ticket===generation&&draftTicket===draftGeneration&&id===patientId&&
      amendment===editing&&JSON.stringify(candidate)===before;
    busy=true;
    const control=audioSummaryText.querySelector('.next-visit-focus button:last-child');
    if(control)control.disabled=true;
    feedback.textContent='Έλεγχος της αποθηκευμένης επίσκεψης με AI…';
    try{
      const result=await request('/patient/'+encodeURIComponent(id)+'/visit/'+encodeURIComponent(editing.encounter_id)+'/review',{expected_token:expected},controller.signal);
      if(!active()||result.patient_id!==id||result.encounter_id!==editing.encounter_id||result.expected_token!==expected)return;
      if(result.status!=='ready'||!result.suggestions.length){
        feedback.textContent=result.status==='insufficient_evidence'
          ?'Δεν βρέθηκαν αρκετά σαφή κλινικά στοιχεία για προτάσεις.'
          :'Δεν προέκυψαν διαθέσιμες προτάσεις. Η καταγραφή διατηρήθηκε.';
        return;
      }
      const available=result.suggestions.filter(item=>item.evidence_basis==='saved_visit'&&
        item.purpose===candidate.reason_for_visit.text&&heidiAdviceGrounded(candidate,item));
      const existing=new Set(candidate.next_visit_focus.map(item=>item.text));
      for(const item of available){
        if(candidate.next_visit_focus.length>=3)break;
        if(!existing.has(item.text)){candidate.next_visit_focus.push(item);existing.add(item.text);}
      }
      showStructuredDraft();
      feedback.textContent=available.length?'Έλεγξε τις προτάσεις και αποθήκευσε όσες θέλεις.':'Τα στοιχεία άλλαξαν. Έλεγξε την καταγραφή και δοκίμασε ξανά.';
    }catch(e){if(active())feedback.textContent=e.message+' Η καταγραφή διατηρήθηκε.';}
    finally{if(heidiRequest===controller)heidiRequest=null;if(amendment===editing){busy=false;if(control?.isConnected)control.disabled=false;showAmendmentEffects();}}
  }
  function showPending(id,item,editMetadata=false){
    if(!composer.hidden||pendingBusy||patientId!==id)return;
    chart.querySelector('.patient-pending-dialog')?.remove();
    const dialog=el(chart,'dialog','','patient-journey-preview patient-pending-dialog');dialog.setAttribute('aria-label','Ενημέρωση υποχρέωσης');
    button(dialog,'Κλείσιμο',()=>dialog.close()).classList.add('patient-journey-close');
    el(dialog,'h3','Ενημέρωση υποχρέωσης');renderPending(el(dialog,'div'),id,[item]);
    if(editMetadata)dialog.querySelector('.pending-metadata-editor')?.setAttribute('open','');
    dialog.onclick=e=>{if(e.target===dialog)dialog.close();};dialog.onclose=()=>dialog.remove();dialog.showModal();
  }
  function renderPending(target,id,items,branch=false){
    target.replaceChildren();if(!items.length)el(target,'p','Δεν έχουν καταγραφεί υποχρεώσεις.');
    for(const item of items){const row=el(target,'article','','synthetic-pending-row'),copy=el(row,'div');
      row.dataset.pendingId=item.pending_id;
      if(branch){const title=button(copy,item.description,()=>showPending(id,item));title.classList.add('pending-open');title.setAttribute('aria-haspopup','dialog');}else el(copy,'strong',item.description);
      if(!branch||!item.checkpoints||item.checkpoints.steps.length>1)el(copy,'p',(statuses[item.status]||item.status)+' · '+(roles[item.responsible_role]||item.responsible_role));
      if(item.review_date)el(copy,'p','Επανέλεγχος: '+date(item.review_date));
      const progress=item.checkpoints;
      const actions=el(copy,'div','','pending-checkpoint-actions');let lastStageControls=null;
      async function mutate(path,body){
        if(!composer.hidden||pendingBusy||patientId!==id)return;pendingBusy=true;pendingControls(true);
        const captureOpen=$('captureOpen');if(captureOpen)captureOpen.disabled=true;
        const ticket=generation;for(const b of copy.querySelectorAll('button'))b.disabled=true;
        const status=el(copy,'p','Αποθήκευση…');status.setAttribute('role','status');
        try{await request('/patient/'+encodeURIComponent(id)+'/pending/'+encodeURIComponent(item.pending_id)+path,{...body,idempotency_key:crypto.randomUUID()});
          if(ticket!==generation)return;await open(id);window.dispatchEvent(new Event('cockpit:clinical-updates-changed'));
        }catch(e){if(ticket!==generation)return;status.textContent=e.message+' Έλεγξε την αποθηκευμένη κατάσταση.';button(copy,'Ανανέωση κατάστασης',()=>{if(composer.hidden)open(id);});}
        finally{if(ticket===generation){pendingBusy=false;if(captureOpen)captureOpen.disabled=false;}}
      }
      function stage(parent,step){
        parent=el(parent,'div','','pending-stage');parent.dataset.state=step.state;
        if(branch){const dot=button(parent,'',()=>showPending(id,item));dot.className='patient-followthrough-dot pending-open';dot.setAttribute('aria-label',step.question);dot.setAttribute('aria-haspopup','dialog');}
        el(parent,'p',step.state==='confirmed'?'✓ '+step.meaning:step.question);
        if(step.encounter_id){
          const visit=chartVisits.find(v=>v.encounter_id===step.encounter_id&&v.date>=item.source_date&&v.clinical);
          el(parent,'small',visit?'Συνδεδεμένη επίσκεψη · '+date(visit.date):'Η σύνδεση χρειάζεται επανέλεγχο.');
        }
        if(step.state==='not_yet')el(parent,'small','Όχι ακόμη · καταγράφηκε '+date(step.observed_not_yet_at));
        if(!item.checkpoint_write_allowed||item.status==='cancelled')return;
        const controls=el(parent,'div','','pending-checkpoint-actions');lastStageControls=controls;
        let target;
        if(!branch&&['performed','reviewed'].includes(step.key)&&step.state!=='confirmed'){
          const field=el(controls,'label','Σύνδεση με επίσκεψη ');
          target=el(field,'select');
          target.add(new Option('Χωρίς σύνδεση',''));
          for(const visit of chartVisits.filter(v=>v.clinical&&v.date>=item.source_date)){
            const reason=visit.clinical.reason_is_unspecified?'':visit.clinical.reason_for_visit?.text;
            target.add(new Option([date(visit.date),reason].filter(Boolean).join(' · '),visit.encounter_id));
          }
        }
        const act=(observation)=>mutate('/checkpoint',{checkpoint_key:step.key,observation,expected_revision:progress.revision,
          ...(observation==='yes_confirmed'&&target?.value?{encounter_id:target.value}:{}),
          retracts_event_id:observation==='retracted'?step.event_id:null});
        if(step.state==='confirmed')button(controls,'Αναίρεση',()=>act('retracted'));
        else{button(controls,'Ναι',()=>act('yes_confirmed'));button(controls,'Όχι ακόμη',()=>act('not_yet_observed'));}
      }
      if(progress&&branch){
        actions.classList.add('patient-followthrough-rail');actions.setAttribute('aria-label','Βήματα υποχρέωσης');
        for(const step of progress.steps)stage(actions,step);
        const end=el(actions,'div','','patient-followthrough-end');el(end,'span','','patient-followthrough-stop');el(end,'small','Τέλος');
        end.dataset.complete=String(progress.completed);
      }else if(progress){
        for(const step of progress.steps.filter(s=>s.state==='confirmed'))stage(actions,step);
        if(progress.next_checkpoint)stage(actions,progress.next_checkpoint);
        const later=progress.steps.filter(s=>s.state!=='confirmed'&&s.key!==progress.next_checkpoint?.key);
        if(later.length){const other=el(copy,'details');el(other,'summary','Έγινε ήδη επόμενο βήμα;');for(const step of later)stage(other,step);}
      }else if(item.checkpoint_write_allowed&&['open','awaiting_patient','awaiting_result'].includes(item.status)){
        if(!branch && ['test','investigation'].includes(item.item_type)){
          button(actions,'Παρακολούθηση εξέτασης · 4 στάδια',()=>{
            if(window.confirm('Να παρακολουθείται η εξέταση σε τέσσερα στάδια; Θα επιβεβαιώσεις κάθε στάδιο χωριστά.'))
              mutate('/checkpoint-plan',{expected_revision:item.lifecycle?.revision||0,template:'examination'});
          });
        }
        el(actions,'p','Ολοκληρώθηκε η ενέργεια;');
        for(const [label,observation]of [['Ναι','yes_confirmed'],['Όχι ακόμη','not_yet_observed']])
          button(actions,label,()=>mutate('/checkpoint-plan',{expected_revision:item.lifecycle?.revision||0,template:'completion',first_observation:observation}));

      }else if(!item.checkpoint_storage_ready)el(copy,'small','Η ενημέρωση των βημάτων δεν έχει ενεργοποιηθεί ακόμη.');
      else if(!item.checkpoint_write_allowed)el(copy,'small','Για ενημέρωση χρειάζεται η πρόσβαση γιατρού.');

      if(branch&&!progress){
        const existing=[...actions.childNodes];actions.classList.add('patient-followthrough-rail');
        const step=el(actions,'div','','pending-stage');step.dataset.state='unknown';const dot=button(step,'',()=>showPending(id,item));dot.className='patient-followthrough-dot pending-open';dot.setAttribute('aria-label','Ενημέρωση: '+item.description);dot.setAttribute('aria-haspopup','dialog');
        for(const child of existing)step.append(child);
        if(!existing.length)el(step,'p',statuses[item.status]||item.status);
        const end=el(actions,'div','','patient-followthrough-end');end.dataset.complete=String(item.status==='resolved');el(end,'span','','patient-followthrough-stop');el(end,'small',item.status==='resolved'?'Ολοκληρώθηκε':item.status==='cancelled'?'Ακυρώθηκε':'Τέλος');
      }
      if(item.checkpoint_write_allowed){
        const tools=lastStageControls||el(copy,'div','','pending-checkpoint-actions');
        if(item.status==='cancelled'&&item.lifecycle?.cancellation_event_id){
          button(tools,'Επαναφορά υποχρέωσης',()=>mutate('/lifecycle',{action:'restore',expected_revision:item.lifecycle.revision,cancellation_event_id:item.lifecycle.cancellation_event_id}));
          const permanent=button(tools,'Μόνιμη διαγραφή',()=>{permanent.hidden=true;warning.hidden=false;});
          const warning=el(tools,'div','','pending-removal-confirmation');warning.hidden=true;
          el(warning,'p','Η υποχρέωση θα αφαιρεθεί οριστικά και δεν θα μπορεί να επανέλθει. Η αποθηκευμένη επίσκεψη διατηρείται.');
          button(warning,'Οριστική διαγραφή',()=>mutate('/lifecycle',{action:'delete_permanently',expected_revision:item.lifecycle.revision,cancellation_event_id:item.lifecycle.cancellation_event_id}));
          button(warning,'Διατήρηση',()=>{warning.hidden=true;permanent.hidden=false;});
        }else if(['open','awaiting_patient','awaiting_result','resolved'].includes(item.status)){
          const remove=button(tools,branch?'Διαγραφή':'Διαγραφή υποχρέωσης',()=>{remove.hidden=true;confirmation.hidden=false;});
          remove.setAttribute('aria-label','Διαγραφή υποχρέωσης');
          const confirmation=el(tools,'div','','pending-removal-confirmation');confirmation.hidden=true;
          el(confirmation,'p','Να διαγραφεί αυτή η υποχρέωση; Μπορείς να την επαναφέρεις.');
          button(confirmation,'Διαγραφή',()=>mutate('/lifecycle',{action:'cancel',expected_revision:item.lifecycle?.revision||0}));
          button(confirmation,'Διατήρηση',()=>{confirmation.hidden=true;remove.hidden=false;});
        }
      }
      if(!branch && item.checkpoint_write_allowed &&
          ['open','awaiting_patient','awaiting_result','resolved'].includes(item.status) &&
          target.closest('.patient-pending-dialog')){
        const editor=el(copy,'details','','pending-metadata-editor');
        el(editor,'summary','Κατηγορία / Προθεσμία');
        const fields=el(editor,'div','','pending-metadata-fields');
        const catLabel=el(fields,'label','Κατηγορία');
        const category=el(catLabel,'select');category.setAttribute('aria-label','Κατηγορία υποχρέωσης');
        const known=[
          ['test','Εξετάσεις'],['result','Αποτελέσματα'],['document','Έγγραφα'],
          ['follow_up','Επανεξέταση'],['referral','Παραπομπή'],['other','Λοιπές']
        ];
        const initialCategory=item.item_type==='investigation'?'test':item.item_type;
        if(!known.some(v=>v[0]===initialCategory)){
          const legacy=el(category,'option','Άλλη υφιστάμενη κατηγορία');legacy.value=initialCategory;
        }
        for(const [key,label] of known){
          const option=el(category,'option',label);option.value=key;
        }
        category.value=initialCategory;
        const dateLabel=el(fields,'label','Προθεσμία');
        const due=el(dateLabel,'input');due.type='date';due.value=item.review_date||'';
        due.setAttribute('aria-label','Προθεσμία υποχρέωσης');
        const suggestion=!item.review_date?dateSuggestion(item.description,item.source_date):null;
        if(suggestion){
          const proposed=el(editor,'div','','pending-metadata-suggestion');
          el(proposed,'small',suggestion.approximate?
            'Ενδεικτική ημερομηνία (περίπου), από την καταγεγραμμένη επίσκεψη '+date(suggestion.sourceDate):
            'Πρόταση από τίτλο, με αφετηρία την καταγεγραμμένη επίσκεψη '+date(suggestion.sourceDate));
          button(proposed,'Χρήση πρότασης · '+date(suggestion.date),()=>{due.value=suggestion.date;due.focus();});
        }
        el(editor,'p','Η προθεσμία είναι ανεξάρτητη από το αν η υποχρέωση παραμένει ανοικτή. Το αρχικό κείμενο της επίσκεψης δεν αλλάζει.','clinical-muted');
        const buttons=el(editor,'div','','pending-metadata-actions');
        const validation=el(editor,'p','','clinical-muted');validation.setAttribute('role','status');
        button(buttons,'Αποθήκευση',()=>{
          const chosen=category.value===initialCategory?item.item_type:category.value;
          const reviewDate=due.value||null;
          if(chosen===item.item_type&&reviewDate===(item.review_date||null)){
            validation.textContent='Δεν έχουν γίνει αλλαγές.';return;
          }
          validation.textContent='';
          mutate('/metadata',{item_type:chosen,review_date:reviewDate,
            expected_revision:item.lifecycle?.revision??0});
        });
        button(buttons,'Χωρίς προθεσμία',()=>{due.value='';due.focus();});
        button(buttons,'Άκυρο',()=>{
          category.value=initialCategory;due.value=item.review_date||'';validation.textContent='';
          editor.open=false;
        });
      }
      if(!branch){
      if(item.source_excerpt)el(copy,'blockquote',item.source_excerpt);
      button(copy,'Δημιουργήθηκε στην επίσκεψη · '+date(item.source_date),async()=>{
        if(patientId!==id){if(!canLeave())return;await open(id);}showVisit(id,item.source_encounter_id);
      });
      }
    }
  }
  function showVisit(id,encounter){
    if(patientId!==id||pendingBusy||!canLeave())return false;
    const reader=chart.querySelector('.patient-visit-reader'),overview=chart.querySelector('.patient-chart-overview');
    const visit=[...chart.querySelectorAll('.patient-visit')].find(n=>n.id==='visit-'+encounter);
    if(!reader||!overview||!visit)return false;
    if(!overview.hidden)chartScroll=window.scrollY;
    chartReturnPoint=[...overview.querySelectorAll('.pv-stop')].find(n=>n.dataset.encounterId===encounter)||
      [...overview.querySelectorAll('.patient-journey-node')].find(n=>n.dataset.encounterId===encounter)?.querySelector('.patient-journey-point');
    for(const dialog of chart.querySelectorAll('dialog[open]'))dialog.close();
    for(const other of reader.querySelectorAll('.patient-visit')){other.hidden=other!==visit;other.open=other===visit;}
    overview.hidden=true;reader.hidden=false;
    visit.querySelector('summary').focus({preventScroll:true});reader.scrollIntoView({block:'start'});return true;
  }
  function returnToChart(){
    const reader=chart.querySelector('.patient-visit-reader'),overview=chart.querySelector('.patient-chart-overview');
    if(!reader||!overview||pendingBusy||!canLeave())return;
    for(const visit of reader.querySelectorAll('.patient-visit')){visit.hidden=true;visit.open=false;}
    reader.hidden=true;overview.hidden=false;chartReturnPoint?.focus({preventScroll:true});
    window.scrollTo({top:chartScroll,behavior:'auto'});
  }
  function canLeave(){if(window.CockpitPatients?.busy())return false;if(!composer.hidden){feedback.textContent='Κλείσε ή αποθήκευσε την τρέχουσα καταγραφή πριν αλλάξεις ασθενή.';composer.scrollIntoView({behavior:'smooth'});return false;}return true;}
  function releaseAudioBlob(){audioBlob=null;}
  function clearAudioRecovery(){releaseAudioBlob();audioTranscript='';audioRecoveryBinding='';audioProcessingFailure=null;audioTranscriptText.textContent='';audioRescue.hidden=true;audioTranscriptPanel.hidden=true;audioProcessedUnavailable.hidden=true;audioSummary.hidden=true;audioSummaryText.textContent='';audioFocused.hidden=true;audioView='closed';audioTranscriptTab.setAttribute('aria-pressed','false');audioProcessedTab.setAttribute('aria-pressed','false');}
  function updateAudioRescue(){
    const hasTransient=Boolean(audioBlob||audioTranscript),needsRescue=Boolean(audioProcessingFailure||(audioBlob&&!candidate));
    audioRescue.hidden=!needsRescue;
    audioRetryUpload.hidden=!audioBlob||Boolean(audioTranscript)||audioProcessingFailure?.code==='context_changed';
    audioRetryProcess.hidden=!audioTranscript||!audioRecoveryBinding||audioProcessingFailure?.retryable!==true;
    audioDownload.hidden=!audioBlob;
    audioDiscardButton.hidden=!hasTransient;
  }
  function showAudioView(view){
    if(!audioTranscript)return;
    audioView=view==='transcript'||view==='processed'?view:'closed';
    const transcriptView=audioView==='transcript';
    const processedView=audioView==='processed';
    audioTranscriptPanel.hidden=!transcriptView;
    review.hidden=!processedView;
    audioFocused.hidden=!processedView||!audioDraft;
    audioProcessedUnavailable.hidden=!processedView||Boolean(candidate);
    audioTranscriptTab.setAttribute('aria-pressed',String(transcriptView));
    audioProcessedTab.setAttribute('aria-pressed',String(processedView));
  }
  function toggleAudioView(view){showAudioView(audioView===view?'closed':view);}
  function downloadAudio(){
    if(!audioBlob)return;
    const url=URL.createObjectURL(audioBlob),link=document.createElement('a');
    link.href=url;link.download='visit-recording-'+(visitDate.value||'unsaved')+(audioBlob.type==='audio/mp4'?'.mp4':'.webm');
    document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),0);
  }
  function discardFailedAudio(){discardAudio();candidate=null;audioDraft=false;audioReview.hidden=true;review.replaceChildren();review.hidden=false;saveButton.hidden=true;feedback.textContent='';audioStatus.textContent='Τα προσωρινά δεδομένα απορρίφθηκαν από αυτή τη σελίδα.';audioStart.disabled=!audioReady||!informed.checked;}
  function discardAudio(){
    audioToken++;audioDiscard=true;audioAbort?.abort();audioAbort=null;
    clearInterval(audioTimer);audioTimer=null;
    if(audioRecorder&&audioRecorder.state!=='inactive'){try{audioRecorder.stop();}catch{}}
    audioStream?.getTracks().forEach(track=>track.stop());audioStream=null;audioRecorder=null;audioChunks=[];clearAudioRecovery();
  }
  async function loadAudioCapability(){
    const ticket=generation,draftTicket=draftGeneration,id=patientId;
    audioReady=false;audioStart.disabled=true;
    if(!navigator.mediaDevices?.getUserMedia||typeof MediaRecorder==='undefined'){
      audioStatus.textContent='Το μικρόφωνο δεν υποστηρίζεται από αυτό το πρόγραμμα περιήγησης.';return;
    }
    try{const result=await request('/visit-capture/audio/capability');
      if(ticket!==generation||draftTicket!==draftGeneration||id!==patientId||composer.hidden)return;
      audioReady=result.enabled===true;
      audioStatus.textContent=audioReady?'Έτοιμο για ηχογράφηση.':'Η ασφαλής επεξεργασία ήχου δεν έχει ενεργοποιηθεί ακόμη.';
      audioStart.disabled=!audioReady||!informed.checked;
    }catch(e){if(ticket===generation&&draftTicket===draftGeneration)audioStatus.textContent=e.message;}
  }
  function beginVisit(){if(!patientId||pendingBusy||!canLeave())return;resetDraft();composer.hidden=false;window.CockpitPatients?.remind(patientId);pendingControls(true);visitDate.value=new Intl.DateTimeFormat('en-CA',{timeZone:'Asia/Nicosia',year:'numeric',month:'2-digit',day:'2-digit'}).format(new Date());input.focus();composer.scrollIntoView({behavior:'smooth'});}
  async function startAudio(){
    if(!audioReady||!informed.checked||!patientId||composer.hidden||amendment||audioRecorder||busy||candidate||audioBlob||audioTranscript||!visitDate.value)return;
    draftGeneration++;contextId=null;source='';input.value='';review.replaceChildren();previews.replaceChildren();saveButton.hidden=true;
    const ticket=generation,draftTicket=draftGeneration,id=patientId,token=++audioToken;
    audioDiscard=false;audioStart.disabled=true;audioStatus.textContent='Άνοιγμα μικροφώνου…';
    let stream=null;
    try{
      const mime=['audio/webm;codecs=opus','audio/mp4','audio/webm'].find(type=>MediaRecorder.isTypeSupported(type));
      if(!mime)throw Error('Δεν υποστηρίζεται ασφαλής μορφή ήχου.');
      stream=await navigator.mediaDevices.getUserMedia({audio:true});
      if(!informed.checked)throw Error('Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος απορρίφθηκε.');
      if(ticket!==generation||draftTicket!==draftGeneration||id!==patientId||composer.hidden||token!==audioToken)throw Error('Η καρτέλα άλλαξε.');
      const context=await request('/visit-capture/context',{patient_id:id,client_session_id:session});
      if(!informed.checked)throw Error('Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος απορρίφθηκε.');
      if(ticket!==generation||draftTicket!==draftGeneration||id!==patientId||composer.hidden||token!==audioToken||context.patient_id!==id)throw Error('Η καρτέλα άλλαξε.');
      contextId=context.context_id;audioContextExpiresAt=context.expires_at||'';
      audioChunks=[];
      const recorder=new MediaRecorder(stream,{mimeType:mime,audioBitsPerSecond:64000});
      recorder.ondataavailable=event=>{if(token===audioToken&&event.data?.size)audioChunks.push(event.data);};
      recorder.onerror=()=>{if(token===audioToken){discardAudio();audioStatus.textContent='Η ηχογράφηση διακόπηκε. Δεν κρατήθηκε ήχος.';input.disabled=false;extractButton.disabled=false;visitDate.disabled=false;audioStop.disabled=true;audioStart.disabled=!audioReady||!informed.checked;}};
      recorder.onstop=()=>{
        stream.getTracks().forEach(track=>track.stop());clearInterval(audioTimer);audioTimer=null;
        if(token!==audioToken||audioDiscard)return;
        const blob=new Blob(audioChunks,{type:mime.split(';')[0]});audioChunks=[];audioRecorder=null;audioStream=null;audioBlob=blob;
        finishAudio(blob,token,id,ticket,draftTicket);
      };
      if(!informed.checked)throw Error('Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος απορρίφθηκε.');
      audioStream=stream;audioRecorder=recorder;recorder.start(1000);audioStarted=Date.now();audioStop.disabled=false;
      input.disabled=true;extractButton.disabled=true;visitDate.disabled=true;
      audioStatus.textContent='● Ηχογράφηση · 0:00';
      audioTimer=setInterval(()=>{if(token!==audioToken)return;const seconds=Math.floor((Date.now()-audioStarted)/1000);
        audioStatus.textContent='● Ηχογράφηση · '+Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
        if(seconds>=1800){discardAudio();audioStatus.textContent='Το όριο ηχογράφησης έληξε. Ο ήχος απορρίφθηκε.';audioStop.disabled=true;input.disabled=false;extractButton.disabled=false;visitDate.disabled=false;}
      },1000);
    }catch(e){stream?.getTracks().forEach(track=>track.stop());if(token===audioToken){audioStream=null;audioRecorder=null;audioStatus.textContent=e.message||'Δεν ξεκίνησε η ηχογράφηση.';audioStart.disabled=!audioReady||!informed.checked;}}
  }
  function stopAudio(){if(!audioRecorder||audioRecorder.state==='inactive')return;audioStop.disabled=true;audioStatus.textContent='Λήξη και επεξεργασία…';audioRecorder.stop();}
  function acceptAudioResult(result,id,usedContext,usedDate){
    if(result?.patient_id!==id||result?.context_id!==usedContext||!['complete','transcript_only'].includes(result?.processing_status)||
       typeof result.transcript!=='string'||result.transcript.length<10||typeof result.recovery_binding!=='string')throw Error('Η ταυτότητα ή η καταγραφή δεν επαληθεύτηκε.');
    audioTranscript=result.transcript;audioRecoveryBinding=result.recovery_binding;audioProcessingFailure=result.processing_failure||null;
    audioTranscriptText.textContent=audioTranscript;audioPatient.textContent=$('visitSelectedName').textContent;audioReview.hidden=false;audioPreviewed=null;
    if(result.processing_status==='transcript_only'){
      if(!audioProcessingFailure||typeof audioProcessingFailure.code!=='string'||typeof audioProcessingFailure.retryable!=='boolean'||'candidate'in result)throw Error('Η μερική επεξεργασία δεν επαληθεύτηκε.');
      candidate=null;audioDraft=false;audioReviewUnits=[];audioSuggestions=[];audioSuggestionDraft='';audioConsiderations=[];audioConsiderationsStatus='complete';
      review.replaceChildren();saveButton.hidden=true;audioFocused.replaceChildren();audioSummary.hidden=true;
      showAudioView('closed');updateAudioRescue();
      audioStatus.textContent=audioProcessingFailure.code==='source_identity_unresolved'?
        'Η μεταγραφή διατηρήθηκε, αλλά η ταυτότητα μέσα στην ηχογράφηση χρειάζεται χειροκίνητο έλεγχο. Δεν επιτρέπεται αυτόματη επανάληψη.':
        'Η μεταγραφή διατηρήθηκε. Η δημιουργία κλινικού κειμένου απέτυχε και μπορεί να επαναληφθεί χωρίς νέα ηχογράφηση.';
      feedback.textContent='Μπορείς να επικολλήσεις τη δική σου σύνοψη παρακάτω και να πατήσεις «Προετοιμασία καταγραφής».';return;
    }
    if(result.candidate?.schema_version!=='visit_capture_candidate_v1'||result.candidate?.encounter_date!==usedDate||
       !result.candidate?.source_bindings?.some(binding=>binding.role==='web_visit_audio')||!Array.isArray(result.review_units)||
       !Array.isArray(result.suggested_next_checks)||!Array.isArray(result.contextual_clinical_considerations)||
       !['complete','input_limit','unavailable'].includes(result.contextual_considerations_status)||result.processing_failure!==null)throw Error('Η ταυτότητα ή η καταγραφή δεν επαληθεύτηκε.');
    candidate=result.candidate;audioDraft=true;audioReviewUnits=result.review_units;audioSuggestions=result.suggested_next_checks.slice(0,6);
    audioSuggestionDraft=audioSuggestions.map(item=>item.text).join('\n');audioConsiderations=result.contextual_clinical_considerations.slice(0,4);audioConsiderationsStatus=result.contextual_considerations_status;
    bindClinician();review.hidden=false;drawReview();renderAudioFocused();releaseAudioBlob();updateAudioRescue();showAudioView('closed');
    showDraftSummary();saveButton.hidden=false;saveButton.disabled=false;saveButton.textContent='Αποθήκευση σύνοψης στον εμφανιζόμενο ασθενή';audioStatus.textContent='Η σύνοψη είναι έτοιμη.';
    feedback.textContent='Έλεγξε και διόρθωσε μόνο ό,τι χρειάζεται. Η μη επαληθευμένη μεταγραφή δεν αποθηκεύεται στον φάκελο.';
  }
  async function finishAudio(blob,token,id,ticket,draftTicket){
    if(token!==audioToken)return;
    if(!informed.checked){discardAudio();audioStatus.textContent='Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος απορρίφθηκε.';input.disabled=false;extractButton.disabled=false;visitDate.disabled=false;return;}
    if(!blob.size||blob.size>MAX_AUDIO_BYTES){discardAudio();audioStatus.textContent='Η ηχογράφηση υπερβαίνει το όριο μεγέθους. Ο ήχος απορρίφθηκε.';input.disabled=false;extractButton.disabled=false;visitDate.disabled=false;return;}
    busy=true;input.disabled=true;extractButton.disabled=true;audioAbort=new AbortController();
    try{
      const renewed=await request('/visit-capture/context/renew',{prior_context_id:contextId,patient_id:id,client_session_id:session});
      if(token!==audioToken||ticket!==generation||draftTicket!==draftGeneration||id!==patientId||renewed.patient_id!==id)throw Error('Η καρτέλα άλλαξε.');
      contextId=renewed.context_id;audioContextExpiresAt=renewed.expires_at||'';
      const usedContext=contextId,usedDate=visitDate.value;
      if(!informed.checked)throw Error('Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος απορρίφθηκε.');
      const r=await fetch('/clinical/visit-capture/audio/draft',{method:'POST',credentials:'same-origin',cache:'no-store',
        headers:{'Content-Type':blob.type,'X-Visit-Context':usedContext,'X-Encounter-Date':usedDate,'X-Visit-Retention-Acknowledged':'standard'},body:blob,signal:audioAbort.signal});
      if(!r.ok){if(r.status===401)window.dispatchEvent(new Event('clinical:request-login'));const failure=Error(r.status===409?'Ο φάκελος άλλαξε. Άνοιξέ τον ξανά. Ο ήχος παραμένει μόνο σε αυτή τη σελίδα για τοπική αποθήκευση.':'Η ηχογράφηση δεν επεξεργάστηκε. Ο ήχος διατηρήθηκε σε αυτή τη σελίδα.');failure.status=r.status;throw failure;}
      const result=await r.json();
      if(token!==audioToken||ticket!==generation||draftTicket!==draftGeneration||id!==patientId||contextId!==usedContext||visitDate.value!==usedDate)return;
      acceptAudioResult(result,id,usedContext,usedDate);
    }catch(e){if(token===audioToken&&ticket===generation&&draftTicket===draftGeneration){audioProcessingFailure={code:e.status===409?'context_changed':'upload_failed',retryable:e.status!==409};audioStatus.textContent=e.name==='AbortError'?'Η επεξεργασία ακυρώθηκε. Ο ήχος παραμένει σε αυτή τη σελίδα.':e.message;updateAudioRescue();}}
    finally{if(token===audioToken){busy=false;audioAbort=null;const retained=Boolean(audioBlob||audioTranscript);input.disabled=false;extractButton.disabled=false;visitDate.disabled=retained;audioStart.disabled=!audioReady||!informed.checked||Boolean(candidate||retained);}}
  }
  function retryAudioUpload(){if(!audioBlob||busy||audioProcessingFailure?.code==='context_changed')return;finishAudio(audioBlob,audioToken,patientId,generation,draftGeneration);}
  async function retryAudioProcessing(){
    if(!audioTranscript||!audioRecoveryBinding||audioProcessingFailure?.retryable!==true||busy||!patientId)return;
    const token=audioToken,ticket=generation,draftTicket=draftGeneration,id=patientId,usedDate=visitDate.value;busy=true;input.disabled=true;extractButton.disabled=true;audioAbort=new AbortController();updateAudioRescue();audioStatus.textContent='Επανάληψη επεξεργασίας της διατηρημένης μεταγραφής…';
    try{
      const r=await fetch('/clinical/visit-capture/audio/reprocess',{method:'POST',credentials:'same-origin',cache:'no-store',headers:{'Content-Type':'application/json','X-Visit-Retention-Acknowledged':'standard'},body:JSON.stringify({context_id:contextId,encounter_date:usedDate,transcript:audioTranscript,recovery_binding:audioRecoveryBinding}),signal:audioAbort.signal});
      if(!r.ok){if(r.status===401)window.dispatchEvent(new Event('clinical:request-login'));const failure=Error(r.status===409?'Η ασφαλής σύνδεση της μεταγραφής με την καρτέλα έληξε. Ο ήχος παραμένει διαθέσιμος για τοπική αποθήκευση.':'Η επεξεργασία απέτυχε ξανά. Η μεταγραφή και ο ήχος παραμένουν σε αυτή τη σελίδα.');failure.status=r.status;throw failure;}
      const result=await r.json();if(token!==audioToken||ticket!==generation||draftTicket!==draftGeneration||id!==patientId||visitDate.value!==usedDate)return;acceptAudioResult(result,id,contextId,usedDate);
    }catch(e){if(token===audioToken&&ticket===generation&&draftTicket===draftGeneration){if(e.status===409)audioProcessingFailure={code:'context_changed',retryable:false};audioStatus.textContent=e.name==='AbortError'?'Η επεξεργασία ακυρώθηκε.':e.message;updateAudioRescue();}}
    finally{if(token===audioToken){busy=false;audioAbort=null;const retained=Boolean(audioBlob||audioTranscript);input.disabled=false;extractButton.disabled=false;visitDate.disabled=retained;audioStart.disabled=true;updateAudioRescue();}}
  }
  informed.onchange=()=>{if(!informed.checked&&(audioRecorder||audioBlob||audioTranscript)){discardAudio();candidate=null;audioDraft=false;audioStop.disabled=true;audioReview.hidden=true;review.replaceChildren();saveButton.hidden=true;input.disabled=false;extractButton.disabled=false;visitDate.disabled=false;audioStatus.textContent='Η επιβεβαίωση ενημέρωσης αποσύρθηκε. Ο ήχος και η μεταγραφή απορρίφθηκαν από αυτή τη σελίδα.';}audioStart.disabled=!audioReady||!informed.checked||Boolean(audioRecorder||audioBlob||audioTranscript)||busy;};
  async function open(id){
    const samePatient=patientId===id;
    const obligationsOpen=samePatient && !!chart.querySelector('.cx-obligations[open]');
    const openedBranches=new Set(samePatient?[...chart.querySelectorAll('.patient-followthrough-branch[open]')].map(n=>n.id):[]);
    const openedTaskHistory=samePatient&&Boolean(chart.querySelector('.completed-obligations[open],.patient-deleted-obligations[open]'));
    window.dispatchEvent(new Event('cockpit:patient-opening'));
    reset();const ticket=generation;el(chart,'p','Φόρτωση καρτέλας…');
    $('visitWorkspaceHome').hidden=true;$('visitWorkspacePatient').hidden=false;
    for(const name of ['visitIdentityStatus','visitIdentityNote','visitBookingConfirmation','visitChoosePatient','visitDiaComposer','visitDiaPreview'])$(name).hidden=true;
    document.querySelector('.clinical-visit-actions').hidden=true;
    try{const data=await request('/patient/'+encodeURIComponent(id)+'/chart');await workspaceScriptsReady;if(ticket!==generation)return;
      if(data.patient_id!==id)throw Error('Δεν επιβεβαιώθηκε ο φάκελος.');patientId=id;chartPending=data.pending;chartVisits=data.visits;chart.replaceChildren();$('visitSelectedName').textContent=data.demographics.full_name||data.demographics.name||'Κλινικός φάκελος';
      $('visitSelectedReason').textContent=data.demographics.dob?'Γέννηση: '+date(data.demographics.dob):'';
      $('visitSelectedSource').textContent=data.demographics.synthetic_scenario?'ΔΟΚΙΜΑΣΤΙΚΗ ΚΑΡΤΕΛΑ':'ΚΑΡΤΕΛΑ ΑΣΘΕΝΟΥΣ';
      const chartOverview=el(chart,'div','','patient-chart-overview');
      const heading=el(chartOverview,'div','','patient-chart-heading');el(heading,'h2','Κλινική συνέχεια');
      button(heading,'Νέα επίσκεψη · Κλινική σημείωση',beginVisit).id='captureOpen';
      const grid=el(chartOverview,'div','','patient-chart-grid patient-chart-snapshot');
      const latest=data.visits[0];const c=latest?.clinical;
      const unified=window.CockpitPatients&&!data.demographics.synthetic_scenario&&id!=='cockpit-cp1-test';
      if(unified)$('captureOpen').textContent='＋ Νέα επίσκεψη';
      if(!unified){
        const overview=el(grid,'section','','patient-chart-card');el(overview,'h3','Κλινική εικόνα');
        if(c){
          el(overview,'p','Από την επίσκεψη '+date(latest.date));
          clinicalSummary(overview,c,null,{showFocus:false,detailParent:chartOverview});
          if(c.next_visit_focus?.length){
            renderNextFocus(grid,c).classList.add('patient-chart-card','patient-chart-next-visit');
            grid.classList.add('has-stored-focus');
          }else renderNextFocus(overview,c,{showEmpty:true});
        }
        else el(overview,'p',latest?'Η προηγούμενη επίσκεψη δεν διαθέτει δομημένη σύνοψη.':'Η πρώτη επίσκεψη θα εμφανιστεί εδώ μετά την αποθήκευση.');
      }
      const planning=unified?el(grid,'div','','pv pv-planning'):null;
      if(planning)planning.hidden=true;
      const activePending=data.pending.filter(p=>['open','awaiting_patient','awaiting_result'].includes(p.status));
      const finished=data.pending.filter(p=>p.status==='resolved');
      const deleted=data.pending.filter(p=>p.status==='cancelled');
      const activeLinks=new Map();
      function obligationLink(parent,item){const row=el(parent,'div','','patient-obligation-link');
        const b=button(row,item.description,()=>showPending(id,item));b.classList.add('pending-open');b.setAttribute('aria-haspopup','dialog');
        const route=unified&&item.status!=='resolved'&&item.status!=='cancelled'&&window.CockpitWorklist?.routeLabel(item.lifecycle?.worklist);
        el(row,'small',route||statuses[item.status]||item.status);
      }
      if(activePending.length||finished.length||deleted.length){
        const pending=el(grid,'section','','patient-chart-card patient-chart-obligations');
        el(pending,'h3','Υποχρεώσεις');
        for(const item of activePending){
          obligationLink(pending,item);
          activeLinks.set(item,pending.lastElementChild);
        }
        if(finished.length){const done=el(pending,'details','','completed-obligations');done.open=openedTaskHistory;el(done,'summary','Ολοκληρωμένες υποχρεώσεις · '+finished.length);for(const item of finished)obligationLink(done,item);}
        if(deleted.length){const history=el(pending,'details','','patient-deleted-obligations');el(history,'summary','Διαγραμμένες υποχρεώσεις · '+deleted.length);for(const item of deleted)obligationLink(history,item);}
      }
      if(unified){
        // Keep inline checkpoint actions available without a second timeline.
        const panel=grid.querySelector('.patient-chart-obligations');
        if(panel)for(const visit of data.visits){
          const origin=data.pending.filter(p=>p.status!=='cancelled'&&p.source_encounter_id===visit.encounter_id);
          if(!origin.length)continue;
          const branch=el(panel,'details','','patient-followthrough-branch');
          branch.id='followthrough-'+visit.encounter_id;
          branch.open=openedBranches.has(branch.id);
          el(branch,'summary','Ενέργειες επίσκεψης · '+date(visit.date)+' · '+origin.length);
          renderPending(el(branch,'div'),id,origin,true);
        }
      }else legacyJourney();
      function legacyJourney(){
        const timeline=el(chartOverview,'section','','patient-timeline');el(timeline,'h3','Πορεία ασθενούς');
        const scrollHint=el(timeline,'small','Σύρε οριζόντια για τη συνέχεια →','patient-journey-scroll-hint');scrollHint.hidden=true;
        const rail=el(timeline,'div','','patient-journey-rail');rail.setAttribute('aria-label','Επισκέψεις και συνέχεια');
        const track=el(rail,'div','','patient-journey-track');
        const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.classList.add('patient-journey-lines');svg.setAttribute('aria-hidden','true');track.append(svg);
        const selected=el(timeline,'dialog','','patient-journey-preview');selected.setAttribute('aria-label','Σύνοψη επίσκεψης');
        selected.onclick=e=>{if(e.target===selected)selected.close();};
        selected.onclose=()=>{for(const dot of rail.querySelectorAll('.patient-journey-point'))dot.setAttribute('aria-expanded','false');};
        const points=[];
        function selectPoint(point,b){
          for(const dot of rail.querySelectorAll('.patient-journey-point'))dot.setAttribute('aria-pressed',String(dot===b));
          selected.replaceChildren();button(selected,'Κλείσιμο',()=>selected.close()).classList.add('patient-journey-close');el(selected,'small',date(point.date));el(selected,'h4',point.title);
          for(const text of point.summary||[])el(selected,'p',text);
          button(selected,'Άνοιγμα',()=>showVisit(id,point.source));
          b.setAttribute('aria-expanded','true');selected.showModal();
        }
        for(const visit of data.visits)points.push({date:visit.date,title:visit.clinical?.reason_for_visit?.text||'Καταγεγραμμένη επίσκεψη',source:visit.encounter_id,summary:[...(visit.clinical?.findings||[]).slice(0,2).map(f=>'Ευρήματα: '+f.text),...(visit.clinical?.clinical_impression||[]).slice(0,2).map(f=>'Εκτίμηση: '+f.text),...(visit.clinical?.decisions||[]).slice(0,2).map(f=>'Απόφαση: '+f.text),...data.pending.filter(p=>p.source_encounter_id===visit.encounter_id&&['open','awaiting_patient','awaiting_result'].includes(p.status)).map(p=>'Υποχρέωση: '+p.description)]});
        points.sort((a,b)=>a.date.localeCompare(b.date));
        for(const point of points){
          const origin=data.pending.filter(p=>p.status!=='cancelled'&&p.source_encounter_id===point.source);
          const node=el(track,'section','','patient-journey-node');node.dataset.encounterId=point.source;
          node.classList.toggle('has-followthrough',Boolean(origin.length));
          const b=button(node,'',()=>selectPoint(point,b));b.className='clinical-secondary patient-journey-point';b.setAttribute('aria-pressed','false');b.setAttribute('aria-haspopup','dialog');b.setAttribute('aria-expanded','false');
          el(b,'small',date(point.date));el(b,'span',point.title);el(b,'span','','patient-journey-dot');
          if(!origin.length)continue;
          const branch=el(node,'details','','patient-followthrough-branch');branch.id='followthrough-'+point.source;branch.open=origin.some(p=>['open','awaiting_patient','awaiting_result'].includes(p.status))||openedBranches.has(branch.id)||openedTaskHistory;
          const heading=el(branch,'summary');
          const active=origin.filter(p=>!['resolved','cancelled'].includes(p.status)).length;
          el(heading,'small',active?'Συνέχεια επίσκεψης · '+active+' σε εκκρεμότητα':'Συνέχεια επίσκεψης · Κλειστή συνέχεια');
          renderPending(el(branch,'div'),id,origin,true);
          branch.ontoggle=()=>requestAnimationFrame(drawJourney);
        }
        if(!points.length)el(timeline,'p','Δεν έχουν καταγραφεί επισκέψεις.');
        // One drawing: primary line and each finite fork use their actual source-dot coordinates.
        function drawJourney(){
          if(!track.isConnected)return;
          svg.replaceChildren();scrollHint.hidden=track.scrollWidth<=rail.clientWidth;const bounds=track.getBoundingClientRect();
          svg.setAttribute('width',track.scrollWidth);svg.setAttribute('height',track.offsetHeight);
          const center=n=>{const r=n.getBoundingClientRect();return {x:r.left-bounds.left+r.width/2,y:r.top-bounds.top+r.height/2};};
          function path(d,cls,source){const p=document.createElementNS(svg.namespaceURI,'path');p.setAttribute('d',d);p.setAttribute('class',cls);if(source)p.dataset.source=source;svg.append(p);}
          const nodes=[...track.querySelectorAll('.patient-journey-node')];if(!nodes.length)return;
          const first=center(nodes[0].querySelector('.patient-journey-dot')),last=center(nodes.at(-1).querySelector('.patient-journey-dot'));
          path(`M ${first.x} ${first.y} H ${last.x}`,'journey-primary');
          path(`M ${last.x} ${last.y} H ${track.scrollWidth-16}`,'journey-future');
          for(const node of nodes){const from=center(node.querySelector('.patient-journey-dot'));
            for(const stages of node.querySelectorAll('.patient-followthrough-rail')){
              if(!stages.closest('.patient-followthrough-branch').open)continue;
              const dot=stages.querySelector('.patient-followthrough-dot'),stop=stages.querySelector('.patient-followthrough-stop');
              if(!dot||!stop||!dot.getClientRects().length)continue;
              const to=center(dot),end=center(stop);
              path(`M ${from.x} ${from.y} V ${to.y-12} Q ${from.x} ${to.y} ${from.x+12} ${to.y} H ${end.x}`,'journey-fork',node.dataset.encounterId);
            }
          }
        }
        journeyObserver=new ResizeObserver(drawJourney);journeyObserver.observe(track);
        for(const node of track.querySelectorAll('.patient-journey-node'))journeyObserver.observe(node);
        requestAnimationFrame(drawJourney);
      }

      const reader=el(chart,'section','','patient-visit-reader');reader.hidden=true;reader.setAttribute('aria-label','Επιλεγμένη επίσκεψη');
      button(reader,'Επιστροφή στην καρτέλα',returnToChart).id='patientVisitBack';
      for(const visit of data.visits){const block=el(reader,'details','','patient-visit');block.id='visit-'+visit.encounter_id;block.hidden=true;
        const summary=el(block,'summary');el(summary,'span',date(visit.date));el(summary,'strong',visit.clinical?.reason_for_visit?.text||'Καταγεγραμμένη επίσκεψη');
        const origin=data.pending.filter(p=>p.source_encounter_id===visit.encounter_id);for(const p of origin.filter(p=>['open','awaiting_patient','awaiting_result'].includes(p.status)))el(summary,'small','Ενεργή υποχρέωση: '+p.description);
        const body=el(block,'div','','patient-visit-body');const v=visit.clinical;
        if(v){button(body,'Επεξεργασία επίσκεψης',()=>beginAmend(visit.encounter_id)).classList.add('visit-edit');
          if(visit.revision)el(body,'small','Διορθωμένη καταγραφή · '+visit.revision);
          if(visit.amendments?.length){const history=el(body,'details','','visit-amendment-history');el(history,'summary','Ιστορικό διορθώσεων');
            for(const prior of [...visit.amendments].reverse()){const d=el(history,'details');el(d,'summary','Προηγούμενη καταγραφή · '+date(prior.date)+' · διορθώθηκε '+date(prior.amended_at));el(d,'p',prior.detail,'clinical-preview-text');}}
        }
        if(!v){el(body,'p','Παλαιότερη καταγραφή χωρίς δομημένη σύνοψη.');continue;}
        clinicalSummary(body,v,null,{showEmptyFocus:!unified});
        const historicalFocus=body.querySelector('.next-visit-focus h4');
        if(unified&&historicalFocus)historicalFocus.textContent='Αρχικές προτάσεις της καταγραφής · ιστορικό';
        const openOrigin=origin.filter(p=>['open','awaiting_patient','awaiting_result'].includes(p.status));
        if(openOrigin.length){el(body,'h4','Ενεργές υποχρεώσεις');renderPending(el(body,'div'),id,openOrigin);}
        const historical=origin.filter(p=>!['open','awaiting_patient','awaiting_result'].includes(p.status));
        if(historical.length){const history=el(body,'details','','completed-obligations');el(history,'summary','Ιστορικό υποχρεώσεων · '+historical.length);renderPending(el(history,'div'),id,historical);}
      }
      if(unified){
        window.CockpitPatients.mount(data,{overview:chartOverview,planning,obligationsOpen,
          showRemaining(shown){
            for(const [item,row] of activeLinks)row.hidden=shown.has(item);
          },
          summary:(parent,v)=>clinicalSummary(parent,v,null,{showFocus:false}),visit:x=>showVisit(id,x.encounter_id),
          pending:item=>showPending(id,item),heidi:isHeidiVisit,grounded:heidiAdviceGrounded,
          available:()=>ticket===generation&&patientId===id&&composer.hidden&&!pendingBusy});
      }
      const url=new URL(location.href);url.searchParams.set('chart',id);history.replaceState(null,'',url);return id;
    }catch(e){if(ticket===generation){chart.replaceChildren();el(chart,'p',e.message);}}
  }
  const labels={reason_for_visit:'Λόγος επίσκεψης',visit_type:'Τύπος επίσκεψης',specialty:'Ειδικότητα',what_changed:'Μεταβολές',findings:'Ιστορικό και ευρήματα',history:'Ιστορικό',clinical_impression:'Κλινική εκτίμηση',options_discussed:'Επιλογές που συζητήθηκαν',recommendations:'Συστάσεις',completed_actions:'Ενέργειες που ολοκληρώθηκαν',patient_preferences:'Προτιμήσεις ασθενούς',follow_up:'Παρακολούθηση',administrative_notes:'Διοικητικές σημειώσεις',coding:'Κωδικοποίηση',gesy_coded:'Κωδικοί',coding_complete:'Πλήρης κωδικοποίηση',decisions:'Αποφάσεις',medications:'Φάρμακα',pending:'Προτεινόμενες υποχρεώσεις',next_contact:'Επόμενη επαφή',safety_net:'Οδηγίες επανεπικοινωνίας',uncertainties:'Αβεβαιότητες',text:'Περιγραφή',type:'Είδος',responsible_role:'Υπεύθυνος',certainty:'Βεβαιότητα',region:'Περιοχή',name:'Φάρμακο',action:'Ενέργεια',dose:'Δόση',frequency:'Συχνότητα',route:'Οδός',duration:'Διάρκεια',value:'Τιμή',unit:'Μονάδα',approximate:'Κατά προσέγγιση',item_type:'Είδος υποχρέωσης',description:'Περιγραφή',trigger:'Προϋπόθεση',status:'Κατάσταση',external_dependency:'Εξωτερική εξάρτηση',actor:'Από ποιον',condition:'Προϋπόθεση',review_date:'Ημερομηνία επανελέγχου',when:'Ημερομηνία',time:'Ώρα',purpose:'Σκοπός',assess:'Προς αξιολόγηση',code:'Κωδικός',system:'Σύστημα',title:'Τίτλος',direction:'Μεταβολή'};
  const audioLabels={history:'Ιστορικό και συμπτώματα',findings:'Ευρήματα / εξέταση',recommendations:'Θεραπεία και συστάσεις',decisions:'Αποφάσεις / πλάνο',pending:'Επόμενα βήματα / υποχρεώσεις',follow_up:'Παρακολούθηση / επόμενος έλεγχος'};
  const enums={responsible_role:roles,item_type:{investigation:'Εξέταση',test:'Εξέταση',result:'Αποτέλεσμα',document:'Έγγραφο',follow_up:'Επανέλεγχος',referral:'Παραπομπή',other:'Άλλο'},certainty:{certain:'Βέβαιο',uncertain:'Αβέβαιο',conflicting:'Αντικρουόμενο'},action:{prescribed:'Έναρξη',continued:'Συνέχιση',stopped:'Διακοπή'},status:{open:statuses.open,awaiting_patient:statuses.awaiting_patient,awaiting_result:statuses.awaiting_result},type:{therapy:'Θεραπεία',referral:'Παραπομπή',medication:'Αγωγή',investigation:'Εξέταση',advice:'Οδηγία',sick_leave:'Άδεια ασθενείας',admin:'Διοικητικό'}};
  function edited(obj){
    if(candidate&&(obj===candidate.reason_for_visit||
        (candidate.reason_is_unspecified&&candidate.reason_for_visit.text!=='Κλινική καταγραφή'))){
      candidate.reason_is_unspecified=false;
    }
    if(obj&&typeof obj==='object'&&!Array.isArray(obj)&&obj.provenance){
      if(!obj.provenance.includes('clinician_edit'))obj.provenance.push('clinician_edit');
      if('verification'in obj)obj.verification='clinician_confirmed';
    }
    if(candidate?.next_visit_focus?.length){
      const heidi=candidate.source_bindings.some(binding=>binding.role==='heidi_today');
      const fields=['reason_for_visit','history','findings','clinical_impression','recommendations','decisions','options_discussed',
          'follow_up','safety_net','uncertainties','completed_actions','administrative_notes','patient_preferences',
          'pending','next_contact','what_changed'];
      const texts=fields.flatMap(key=>[candidate[key]].flat()).filter(Boolean)
        .flatMap(f=>[f.text,f.source_excerpt,f.description,f.purpose]).filter(Boolean);
      candidate.next_visit_focus=candidate.next_visit_focus.filter(item=>
        !candidate.reason_is_unspecified&&item.purpose===candidate.reason_for_visit.text&&
        (heidi?heidiAdviceGrounded(candidate,item):item.source_excerpts.every(excerpt=>texts.some(text=>text.includes(excerpt))))
      );
    }
    previews.replaceChildren();
    if(isStructuredDraft())showAmendmentEffects();
    else if(!amendment)audioSummary.hidden=true;
    if(audioDraft){audioPreviewed=null;saveButton.disabled=false;}
  }
  function fields(parent,obj,only){
    let extra=null;
    for(const [key,value] of Object.entries(obj)){
      if(only&&key!==only)continue;
      if(['schema_version','source_identity_state','source_bindings','comparison_basis','encounter_date','provenance','verification','reason_is_unspecified','next_visit_focus'].includes(key))continue;
      if(key==='source_excerpt'){if(value)el(parent,'blockquote',value);continue;}
      if(Array.isArray(value)){const group=el(parent,key==='uncertainties'&&audioDraft?'details':'section');group.dataset.field=key;el(group,key==='uncertainties'&&audioDraft?'summary':'h4',labels[key]||key);const rows=el(group,'div');
        for(const item of [...value]){const row=el(rows,'div','','capture-field-group');
          if(typeof item==='object')fields(row,item);else{const l=el(row,'label',labels[key]||key);const t=el(l,'input');t.value=item;t.oninput=()=>{const index=Array.from(rows.querySelectorAll(':scope > .capture-field-group')).indexOf(row);value[index]=t.value;edited(obj);};}
          button(row,'Αφαίρεση',()=>{const index=Array.from(rows.querySelectorAll(':scope > .capture-field-group')).indexOf(row);if(index>=0)value.splice(index,1);row.remove();edited(obj);});
        }
        if(['what_changed','findings','clinical_impression','decisions','recommendations','completed_actions','patient_preferences','medications','pending','safety_net','uncertainties','gesy_coded','assess'].includes(key))
          button(group,'Προσθήκη · '+(labels[key]||key),()=>{value.push(newField(key));edited(obj);drawReview();});
        continue;}
      if(value&&typeof value==='object'){const group=el(parent,'fieldset');el(group,'legend',labels[key]||key);fields(group,value);if(['duration','external_dependency','next_contact'].includes(key))button(group,'Αφαίρεση · '+labels[key],()=>{obj[key]=null;edited(obj);drawReview();});continue;}
      // Empty optional objects cannot be edited as strings.
      if(value===null&&['duration','external_dependency','next_contact'].includes(key)){
        button(parent,'Προσθήκη · '+(labels[key]||key),()=>{obj[key]=key==='next_contact'?{when:null,time:null,purpose:'',assess:[],provenance:['clinician_edit']}:key==='duration'?{value:1,unit:'ημέρες',approximate:false}:{actor:'',condition:''};edited(obj);drawReview();});continue;}
      let destination=parent;
      if(['type','certainty','region','item_type','specialty','visit_type','system','coding_complete'].includes(key)){
        if(!extra){extra=el(parent,'details');el(extra,'summary','Λεπτομέρειες');}destination=extra;
      }
      const label=el(destination,'label',labels[key]||key);let control;
      const choices=key==='status'&&'text'in obj?{accepted:'Αποδέχθηκε',declined:'Αρνήθηκε',undecided:'Δεν αποφάσισε'}:enums[key];
      if(choices){control=el(label,'select');for(const [v,title]of Object.entries({...choices,...(value&&!choices[value]?{[value]:value}:{})})){const option=el(control,'option',title);option.value=v;}}
      else{control=el(label,['text','description','purpose'].includes(key)?'textarea':'input');if(typeof value==='boolean')control.type='checkbox';else if(typeof value==='number')control.type='number';else if(['review_date','when'].includes(key))control.type='date';}
      if(typeof value==='boolean')control.checked=value;else control.value=value??'';
      if(control.tagName==='TEXTAREA')control.rows=2;
      control.oninput=()=>{obj[key]=typeof value==='boolean'?control.checked:typeof value==='number'?Number(control.value):control.value||null;edited(obj);};
    }
  }
  function newField(key){
    const fact={text:'',provenance:['clinician_edit'],verification:'clinician_confirmed',certainty:'certain'};
    if(key==='pending')return {source_excerpt:null,item_type:'other',description:'',trigger:null,status:'open',responsible_role:'clinician',external_dependency:null,review_date:null,provenance:['clinician_edit']};
    if(key==='medications')return {name:'',action:'prescribed',dose:null,frequency:null,route:null,duration:null,provenance:['clinician_edit'],verification:'clinician_confirmed',certainty:'certain'};
    if(key==='gesy_coded')return {system:'ICD10',code:'',title:'',provenance:['clinician_edit']};
    if(key==='assess')return '';
    if(key==='decisions')return {...fact,type:'advice',responsible_role:null};
    if(key==='recommendations')return {...fact,type:'advice'};
    if(key==='patient_preferences')return {...fact,status:'undecided'};
    if(key==='findings')return {...fact,region:null};
    if(key==='what_changed')return {...fact,direction:'unchanged'};
    return fact;
  }
  function bindClinician(){if(!candidate.source_bindings.some(b=>b.source_ref==='clinician_edit'))candidate.source_bindings.push({source_ref:'clinician_edit',role:'clinician_edit'});}
  const audioCompactKeys=['reason_for_visit','what_changed','history','findings','clinical_impression','options_discussed','recommendations','completed_actions','decisions','patient_preferences','pending','follow_up','safety_net','administrative_notes','uncertainties'];
  const audioMetadataKeys=new Set(['schema_version','source_identity_state','source_bindings','comparison_basis','encounter_date','reason_is_unspecified','next_visit_focus']);
  function hasReviewContent(value){
    if(value===null||value===undefined||value===''||value===false)return false;
    if(Array.isArray(value))return value.some(hasReviewContent);
    if(typeof value==='object')return Object.entries(value).some(([key,item])=>!['provenance','verification','certainty'].includes(key)&&hasReviewContent(item));
    return true;
  }
  function markClinicianFact(fact){
    if(!fact||typeof fact!=='object')return;
    if(!Array.isArray(fact.provenance))fact.provenance=[];
    if(!fact.provenance.includes('clinician_edit'))fact.provenance.push('clinician_edit');
    if('verification'in fact)fact.verification='clinician_confirmed';
  }
  function audioItemText(key,item){return key==='pending'?item.description:item.text;}
  function syncAudioLines(key,value,raw){
    const lines=raw.split('\n').map(line=>line.trim()).filter(Boolean),available=value.map(item=>({item,used:false}));
    const next=lines.map((text,index)=>{
      let match=available.find(entry=>!entry.used&&entry.item&&typeof entry.item==='object'&&audioItemText(key,entry.item)===text);
      if(match){match.used=true;return match.item;}
      match=available[index]&&!available[index].used?available[index]:available.find(entry=>!entry.used);
      let fact;
      if(match&&match.item&&typeof match.item==='object'){match.used=true;fact={...match.item,provenance:[...(match.item.provenance||[])]};}
      else fact=newField(key);
      if(key==='pending')fact.description=text;else fact.text=text;markClinicianFact(fact);return fact;
    });
    value.splice(0,value.length,...next);edited();
  }
  function compactAudioFields(parent,obj){
    const expected=new Set([...audioCompactKeys,...audioMetadataKeys,'coding','medications','next_contact']);
    const unsupported=Object.entries(obj).some(([key,value])=>!expected.has(key)&&hasReviewContent(value))||
      ['coding','medications','next_contact'].some(key=>hasReviewContent(obj[key]));
    if(unsupported){fields(parent,obj);return;}
    const intro=el(parent,'p','Μόνο οι ενότητες που περιέχουν κείμενο εμφανίζονται. Κάθε γραμμή είναι ένα στοιχείο· διόρθωσε ή αφαίρεσε μόνο ό,τι χρειάζεται.','clinical-muted');
    intro.id='captureAudioCompactHelp';
    for(const key of audioCompactKeys){
      const value=obj[key];
      if(key==='reason_for_visit'){
        if(!value||!String(value.text||'').trim())continue;
        const section=el(parent,'section','','capture-audio-compact-section');section.dataset.field=key;
        el(section,'h4',audioLabels[key]||labels[key]||key);const textarea=el(section,'textarea');textarea.value=value.text;textarea.rows=2;
        textarea.setAttribute('aria-describedby',intro.id);textarea.oninput=()=>{value.text=textarea.value;markClinicianFact(value);edited();};
        continue;
      }
      if(!Array.isArray(value)||!value.length)continue;
      const section=el(parent,'section','','capture-audio-compact-section');section.dataset.field=key;
      el(section,'h4',audioLabels[key]||labels[key]||key);const textarea=el(section,'textarea');textarea.value=value.map(item=>audioItemText(key,item)).join('\n');textarea.rows=Math.min(6,Math.max(2,value.length));
      textarea.setAttribute('aria-describedby',intro.id);textarea.oninput=()=>syncAudioLines(key,value,textarea.value);
    }
  }
  function renderAudioSuggestions(parent){
    if(!audioSuggestions.length)return;
    const section=el(parent,'details','','capture-audio-suggestions');el(section,'summary','Προαιρετικές γενικές υπενθυμίσεις');
    el(section,'h4','Προτάσεις AI για την επόμενη επίσκεψη');
    el(section,'p','Δεν είναι καταγραφή όσων ειπώθηκαν και δεν αποθηκεύονται αυτόματα. Διέγραψε όποια γραμμή δεν θέλεις.','clinical-muted');
    const textarea=el(section,'textarea');textarea.value=audioSuggestionDraft;textarea.rows=Math.min(6,Math.max(2,audioSuggestions.length));
    textarea.oninput=()=>{audioSuggestionDraft=textarea.value;};
    const details=el(section,'details');el(details,'summary','Γιατί προτείνονται');
    const list=el(details,'ul');for(const item of audioSuggestions){const row=el(list,'li');el(row,'strong',item.text);row.append(document.createTextNode(' — '+item.rationale));}
    button(section,'Προσθήκη στο πλάνο',()=>{
      const lines=audioSuggestionDraft.split('\n').map(line=>line.trim()).filter(Boolean);
      const known=new Set(candidate.follow_up.map(item=>item.text));
      for(const text of lines)if(!known.has(text)){const item=newField('follow_up');item.text=text;candidate.follow_up.push(item);known.add(text);}
      audioSuggestions=[];audioSuggestionDraft='';edited();drawReview();
    });
  }
  function renderAudioConsiderations(parent){
    if(candidate?.next_visit_focus?.length){renderNextFocus(parent,candidate);return;}
    if(audioConsiderationsStatus==='complete')return;
    const categories={history_question:'Ερώτηση ιστορικού',focused_examination:'Στοχευμένη εξέταση',investigation_consideration:'Πιθανή διερεύνηση',referral_consideration:'Πιθανή παραπομπή',management_review:'Επανεξέταση διαχείρισης',safety_check:'Έλεγχος ασφάλειας'};
    const confidence={low:'Χαμηλή',moderate:'Μέτρια',high:'Υψηλή'};
    const section=el(parent,'section','','capture-ai-considerations');
    el(section,'h4','Κλινικές σκέψεις AI από τα συμφραζόμενα');
    el(section,'p','Οι προτάσεις συνδέονται με τον σκοπό και τον ρόλο του γιατρού. Παραμένουν ξεχωριστές από αποφάσεις και υποχρεώσεις.','capture-ai-warning');
    if(audioConsiderationsStatus==='input_limit')el(section,'p','Δεν δημιουργήθηκαν σκέψεις επειδή το ασφαλές όριο του συνολικού κειμένου ξεπεράστηκε. Το κλινικό προσχέδιο παραμένει διαθέσιμο.','clinical-muted');
    if(audioConsiderationsStatus==='unavailable')el(section,'p','Οι πρόσθετες σκέψεις δεν ήταν διαθέσιμες. Το κλινικό προσχέδιο παραμένει διαθέσιμο.','clinical-muted');
    if(audioConsiderationsStatus==='purpose_unspecified')el(section,'p','Δεν προτάθηκαν σημεία επανελέγχου επειδή δεν ταξινομήθηκε σκοπός επίσκεψης. Η κλινική καταγραφή παραμένει διαθέσιμη.','clinical-muted');

  }
  function drawReview(){
    review.replaceChildren();
    if(candidate&&candidate.source_identity_state!=='consistent'&&!audioDraft){
      review.hidden=true;
      return;
    }
    if(isStructuredDraft()){
      review.hidden=!editorField;
      if(editorField){
        const heading=el(review,'h4',labels[editorField],'capture-editor-heading');heading.tabIndex=-1;
        fields(review,candidate,editorField);
        button(review,'Επιστροφή στην καταγραφή',closeSectionEditor);
      }
      return;
    }
    if(candidate?.prepared_note){el(review,'p','Διόρθωσε τη σημείωση στο πλαίσιο κειμένου. Όλες οι ενότητες διατηρούνται.','clinical-muted');return;}
    if(audioDraft){compactAudioFields(review,candidate);renderAudioSuggestions(review);renderAudioConsiderations(review);}else {fields(review,candidate);renderNextFocus(review,candidate);}
    button(review,'Προεπισκόπηση καταγραφής',preview);
  }
  function renderAudioFocused(){
    audioFocused.replaceChildren();
    if(!audioDraft)return;
    const unique=[...new Map(audioReviewUnits.map(item=>[item.text,item])).values()];
    if(!unique.length)return;
    el(audioFocused,'p','Δεν χρειάζεται ξεχωριστή επιβεβαίωση για κάθε σημείο. Οι αμφίβολες φράσεις παραμένουν στις Αβεβαιότητες.','clinical-muted');
    const details=el(audioFocused,'details');el(details,'summary','Προαιρετικός επανέλεγχος '+unique.length+' σημείων');
    const list=el(details,'ul');for(const item of unique)el(list,'li',item.text);
  }
  function taskReview(){
    if(!amendment)return;
    const section=el(previews,'section','','amendment-task-review');el(section,'h4','Έλεγχος υποχρεώσεων');
    const kept=new Set();
    for(const item of candidate.pending){const id=pendingBindings.get(item),original=amendment.originals.get(id);const same=original&&JSON.stringify(item)===original;
      if(same)kept.add(id);el(section,'p',(same?'Διατηρείται με την κατάστασή της: ':id?'Αντικατάσταση με νέα εκκρεμότητα: ':'Νέα εκκρεμότητα: ')+item.description);}
    for(const [id,description] of amendment.descriptions)if(!kept.has(id))el(section,'p','Στις διαγραμμένες: '+description);
    if(!candidate.pending.length&&!amendment.descriptions.size)el(section,'p','Δεν υπάρχουν υποχρεώσεις.');
  }
  function showAmendmentEffects(){
    if(!amendment||!(isStructuredDraft()||candidate?.prepared_note))return;
    const kept=new Set();
    const lines=[];
    const changes=[];
    for(const item of candidate.pending){
      const id=pendingBindings.get(item);
      const serialized=JSON.stringify(item);
      if(id&&amendment.originals.get(id)===serialized){kept.add(id);continue;}
      changes.push([id,serialized]);
      lines.push((id?'Αντικατάσταση με νέα εκκρεμότητα: ':'Νέα εκκρεμότητα: ')+item.description);
    }
    for(const [id,description] of amendment.descriptions){
      if(kept.has(id))continue;
      changes.push([id,null]);
      lines.push('Στις διαγραμμένες: '+description);
    }
    const key=changes.length?JSON.stringify(changes):'';
    if(key!==taskEffectsKey)taskEffects.open=false;
    taskEffectsKey=key;
    taskEffects.hidden=!key;
    taskEffectsLabel.textContent='Αλλαγές στις υποχρεώσεις ('+lines.length+')';
    taskEffectsList.replaceChildren();
    for(const line of lines)el(taskEffectsList,'li',line);
    saveButton.disabled=busy||Boolean(key&&reviewedTaskEffects!==key);
  }
  async function beginAmend(encounter){
    if(!patientId||pendingBusy||!canLeave())return;
    const id=patientId,ticket=generation,draftTicket=++draftGeneration;
    try{const result=await request('/patient/'+encodeURIComponent(id)+'/visit/'+encodeURIComponent(encounter)+'/edit');
      if(ticket!==generation||draftTicket!==draftGeneration||!composer.hidden||pendingBusy)return;
      resetDraft();amendment={...result,request_id:crypto.randomUUID(),originals:new Map(),descriptions:new Map(),submitted:null};
      candidate=result.candidate;
      candidate.pending.forEach((item,index)=>{const pid=result.pending_bindings[index];pendingBindings.set(item,pid);amendment.originals.set(pid,JSON.stringify(item));amendment.descriptions.set(pid,item.description);});
      bindClinician();composerTitle.textContent='Επεξεργασία επίσκεψης · '+date(candidate.encounter_date);
      audioPanel.hidden=true;
      amendmentNote.hidden=false;amendmentNote.textContent='Επίλεξε το σημείο που θέλεις να διορθώσεις.';
      visitDate.value=candidate.encounter_date;saveButton.textContent='Αποθήκευση διορθώσεων';saveButton.hidden=false;saveButton.disabled=false;
      captureMode=candidate.prepared_note?'direct':candidate.source_bindings.some(b=>b.role==='heidi_today')?'heidi':'ai';input.value=candidate.prepared_note?.text||'';updateCaptureMode();if(candidate.prepared_note)amendmentNote.textContent='Διόρθωσε το πλήρες κείμενο. Η νέα μορφή εμφανίζεται αυτόματα χωρίς AI. Οι αμετάβλητες υποχρεώσεις διατηρούν την κατάστασή τους.';
      composer.hidden=false;chart.hidden=true;pendingControls(true);drawReview();feedback.textContent='Η αποθηκευμένη επίσκεψη είναι έτοιμη για επεξεργασία. Δεν έχει αλλάξει τίποτα ακόμη.';
      if(isStructuredDraft()){
        feedback.textContent='';
        showStructuredDraft();
      }
      if(candidate.prepared_note)showDraftSummary();
      composer.scrollIntoView({block:'start'});
    }catch(e){if(ticket===generation&&draftTicket===draftGeneration){const status=el(chart,'p',e.message);status.setAttribute('role','status');}}
  }
  async function extract(){
    if(busy||!patientId||input.value.trim().length<10||!visitDate.value)return;
    resetStructuredDisplay();
    captureIdentity.hidden=true;captureIdentity.replaceChildren();heidiFocusStatus=null;
    // Manual text is a separate draft owner. Invalidate audio callbacks while
    // keeping its recovery data until extraction actually succeeds.
    if(!amendment){audioToken++;audioAbort?.abort();audioReview.hidden=true;audioSummary.hidden=true;review.hidden=false;}
    const ticket=generation,draftTicket=++draftGeneration;busy=true;extractButton.disabled=true;saveButton.hidden=true;review.replaceChildren();previews.replaceChildren();feedback.textContent='Προετοιμασία καταγραφής…';
    source=input.value;input.disabled=true;visitDate.disabled=true;
    const heidi=captureMode==='heidi', controller=heidi?new AbortController():null;
    if(heidi)heidiRequest=controller;
    try{const recovering=Boolean(audioTranscript||audioBlob);
      const context=await request('/visit-capture/context',{patient_id:patientId,client_session_id:recovering?session+'-manual-'+crypto.randomUUID():session},controller?.signal);if(ticket!==generation||draftTicket!==draftGeneration)return;
      const body={context_id:context.context_id,text:source,encounter_date:visitDate.value};
      if(heidi)body.source_kind='heidi';
      const result=await request('/visit-capture/extract',body,controller?.signal);
      if(ticket!==generation||draftTicket!==draftGeneration)return;
      if(heidi&&(result.patient_id!==patientId||result.context_id!==context.context_id))throw Error('Η σύνδεση της σύνοψης με την καρτέλα δεν επαληθεύτηκε.');
      contextId=context.context_id;candidate=result.candidate;if(!amendment){audioDraft=false;discardAudio();}pendingBindings=new Map();bindClinician();
      if(candidate.source_identity_state!=='consistent'){
        review.hidden=true;audioSummary.hidden=true;saveButton.hidden=true;feedback.textContent='';
        inputLabel.hidden=false;
        const title=candidate.source_identity_state==='conflict'?'Ασυμφωνία με την καρτέλα':'Χρειάζεται έλεγχος της καρτέλας';
        el(captureIdentity,'h4',title);
        el(captureIdentity,'p','Έλεγξε ότι η σύνοψη αφορά την επιλεγμένη καρτέλα. Το κείμενο παραμένει παρακάτω για διόρθωση και νέα επεξεργασία.');
        captureIdentity.hidden=false;captureIdentity.tabIndex=-1;captureIdentity.focus();
        return;
      }
      heidiFocusStatus=heidi?result.visit_focus_status:null;
      drawReview();showDraftSummary();
      feedback.textContent='Η καταγραφή είναι έτοιμη για έλεγχο και αποθήκευση.';
      saveButton.hidden=false;saveButton.disabled=false;
      if(isStructuredDraft()){
        showAmendmentEffects();
        audioSummaryText.tabIndex=-1;
        audioSummaryText.focus();
      }else await preview();
    }catch(e){if(ticket===generation&&draftTicket===draftGeneration){feedback.textContent=e.message;if(audioTranscript){audioReview.hidden=false;if(audioDraft){drawReview();renderAudioFocused();audioSummary.hidden=false;saveButton.hidden=false;saveButton.disabled=false;feedback.textContent+=' Η προηγούμενη σύνοψη παραμένει διαθέσιμη.';}showAudioView('closed');updateAudioRescue();}}}
    finally{
      if(controller&&heidiRequest===controller)heidiRequest=null;
      if(ticket===generation&&draftTicket===draftGeneration){
        busy=false;extractButton.disabled=false;input.disabled=false;visitDate.disabled=false;
        if(composer.classList.contains('capture-result-ready'))showAmendmentEffects();
      }
    }
  }
  function scheduleDirectImport(){
    clearTimeout(directTimer);const draftTicket=++draftGeneration,ticket=generation,id=patientId;
    saveButton.hidden=true;previews.replaceChildren();review.hidden=true;audioPreviewed=null;
    if(taskEffects.open)taskEffects.open=false;
    taskEffects.hidden=true;
    if(!input.value.trim()){audioSummary.hidden=true;if(!audioDraft)candidate=null;return;}
    audioSummaryText.replaceChildren();const instant=el(audioSummaryText,'section','','patient-chart-card');
    clinicalSummary(instant,{prepared_note:{text:input.value}});audioSummary.hidden=false;chart.hidden=true;
    if(input.value.length>30000){feedback.textContent='Το πλήρες κείμενο διατηρήθηκε. Το όριο εισαγωγής είναι 30.000 χαρακτήρες· δεν έγινε περικοπή ή αποθήκευση.';return;}
    feedback.textContent='Ετοιμάζεται για Αποθήκευση χωρίς AI…';
    directTimer=setTimeout(()=>importReadyNote(ticket,draftTicket,id),200);
  }
  async function importReadyNote(ticket,draftTicket,id){
    const text=input.value,usedDate=visitDate.value;
    const current=()=>ticket===generation&&draftTicket===draftGeneration&&id===patientId&&captureMode==='direct'&&input.value===text&&visitDate.value===usedDate;
    if(!current()||!usedDate)return;
    try{
      const context=contextId?{context_id:contextId,patient_id:id}:await request('/visit-capture/context',{patient_id:id,client_session_id:session+'-ready-'+draftTicket});
      if(!current())return;
      const result=await request('/visit-capture/import',{context_id:context.context_id,text,encounter_date:usedDate});
      if(!current()||result.patient_id!==id||result.context_id!==context.context_id||result.candidate?.prepared_note?.text!==text)return;
      const priorBindings=new Map();
      if(amendment&&candidate)for(const item of candidate.pending){const binding=pendingBindings.get(item);if(binding){const queue=priorBindings.get(item.description)||[];queue.push({binding,item});priorBindings.set(item.description,queue);}}
      candidate=result.candidate;contextId=context.context_id;source=text;pendingBindings=new Map();
      for(let i=0;i<candidate.pending.length;i++){const old=priorBindings.get(candidate.pending[i].description)?.shift();if(old){candidate.pending[i]=old.item;pendingBindings.set(old.item,old.binding);}}
      audioDraft=false;discardAudio();audioReview.hidden=true;bindClinician();drawReview();review.hidden=true;showDraftSummary();
      const p=await preview();if(!current())return;
      saveButton.hidden=!p?.can_save;
      if(amendment)showAmendmentEffects();else saveButton.disabled=false;
      feedback.textContent=p?.can_save?'Η πλήρης σημείωση είναι έτοιμη. Δεν έγινε κλήση AI. Αποθηκεύεται μόνο με «Αποθήκευση».':'Δεν ολοκληρώθηκε ο έλεγχος για Αποθήκευση. Το κείμενο διατηρήθηκε.';
    }catch(e){if(current()){feedback.textContent=e.message+' Το πλήρες κείμενο παραμένει στο πλαίσιο.';saveButton.hidden=true;inputLabel.hidden=false;}}
  }
  async function refreshAudioContextIfNeeded(){
    if(!audioDraft)return true;
    // Clinical context timestamps are naive UTC from the existing API.
    const expires=Date.parse(/[zZ]|[+-]\d\d:\d\d$/.test(audioContextExpiresAt)?audioContextExpiresAt:audioContextExpiresAt+'Z');
    if(!Number.isFinite(expires)){feedback.textContent='Η ισχύς της καρτέλας δεν επαληθεύτηκε. Άνοιξε ξανά την επίσκεψη.';return false;}
    if(expires-Date.now()>120000)return true;
    const old=contextId,id=patientId,ticket=generation,draftTicket=draftGeneration;
    try{const renewed=await request('/visit-capture/context/renew',{prior_context_id:old,patient_id:id,client_session_id:session});
      if(ticket!==generation||draftTicket!==draftGeneration||id!==patientId||old!==contextId||renewed.patient_id!==id)return false;
      contextId=renewed.context_id;audioContextExpiresAt=renewed.expires_at||'';
      audioPreviewed=null;saveButton.disabled=true;previews.replaceChildren();
      return true;
    }catch(e){feedback.textContent=e.message;return false;}
  }
  async function preview(explicitSaveAcceptance=false){
    explicitSaveAcceptance=explicitSaveAcceptance===true;
    if(audioDraft&&!await refreshAudioContextIfNeeded())return;
    if(amendment&&!contextId){const ticket=generation,draftTicket=draftGeneration;try{const c=await request('/visit-capture/context',{patient_id:patientId,client_session_id:session});if(ticket!==generation||draftTicket!==draftGeneration)return;contextId=c.context_id;}catch(e){if(ticket===generation&&draftTicket===draftGeneration)feedback.textContent=e.message;return;}}
    const ticket=generation,draftTicket=draftGeneration,id=patientId,usedContext=contextId;if(!candidate)return;const submitted=JSON.stringify(candidate);try{
    const p=await request('/visit-capture/preview',{context_id:usedContext,candidate,recording_patient_confirmed:audioDraft&&explicitSaveAcceptance});if(ticket!==generation||draftTicket!==draftGeneration||id!==patientId||usedContext!==contextId||JSON.stringify(candidate)!==submitted||p.patient_id!==id||p.context_id!==usedContext)return;
    if(isStructuredDraft()||(amendment&&candidate.prepared_note)){showAmendmentEffects();return p;}
    previews.replaceChildren();taskReview();for(const [key,label]of [['snapshot','Συνοπτική εικόνα'],['brief','Προετοιμασία επίσκεψης'],['detail','Πλήρης καταγραφή']]){const d=el(previews,'details');el(d,'summary',label);el(d,'p',p[key],'clinical-preview-text');}
    if(audioDraft)audioPreviewed=explicitSaveAcceptance&&p.can_save?submitted:null;if(!amendment)showDraftSummary();
    return p;
  }catch(e){if(ticket===generation&&draftTicket===draftGeneration)feedback.textContent=e.message;}}
  input.onpaste=()=>{directCollapse=true;};
  input.oninput=()=>{
    if(captureMode==='direct'){scheduleDirectImport();return;}
    draftGeneration++;
    if(amendment){
      saveButton.hidden=true;previews.replaceChildren();
      feedback.textContent='Πάτησε «Προετοιμασία καταγραφής» για να χρησιμοποιήσεις το νέο κείμενο.';
      return;
    }
    if(audioDraft){
      saveButton.hidden=true;audioPreviewed=null;previews.replaceChildren();
      feedback.textContent='Πάτησε «Προετοιμασία καταγραφής» για να χρησιμοποιήσεις το επικολλημένο κείμενο. Η προηγούμενη σύνοψη διατηρείται μέχρι να πετύχει.';
      return;
    }
    candidate=null;
    resetStructuredDisplay();
    audioSummary.hidden=true;saveButton.hidden=true;review.replaceChildren();previews.replaceChildren();
  };
  visitDate.oninput=()=>{
    if(captureMode==='direct'){scheduleDirectImport();return;}
    if(amendment){
      candidate.encounter_date=visitDate.value;
      previews.replaceChildren();
      if(isStructuredDraft()&&visitDate.value)showStructuredDraft();
    }else input.oninput();
  };
  async function save(){if(amendment)return saveAmendment();if(busy||!candidate||!contextId)return;
    const attempt={};
    saveAttempt=attempt;
    const ticket=generation,draftTicket=draftGeneration,id=patientId,submitted=JSON.stringify(candidate),wasAudio=audioDraft;
    const current=()=>ticket===generation&&draftTicket===draftGeneration&&id===patientId&&JSON.stringify(candidate)===submitted&&audioDraft===wasAudio;
    busy=true;saveButton.disabled=true;extractButton.disabled=true;
    if(wasAudio||candidate.prepared_note||isStructuredDraft()){
      const p=await preview(true);
      if(!current()||!p?.can_save||(wasAudio&&audioPreviewed!==submitted)){
        // A closed or replaced draft must not unlock the next draft's controls.
        if(saveAttempt===attempt&&ticket===generation&&id===patientId){
          saveAttempt=null;
          busy=false;saveButton.disabled=false;extractButton.disabled=false;
          feedback.textContent='Η σύνοψη άλλαξε ή δεν μπορεί να αποθηκευτεί. Δες τις αλλαγές και πάτησε ξανά Αποθήκευση.';
        }
        return;
      }
    }
    feedback.textContent='Αποθήκευση…';
    try{await request('/visit-capture/save',{context_id:contextId,candidate,recording_patient_confirmed:wasAudio});if(ticket!==generation||draftTicket!==draftGeneration)return;await open(id);window.dispatchEvent(new Event('cockpit:clinical-updates-changed'));
    }catch(e){if(ticket!==generation||draftTicket!==draftGeneration)return;
      // A lost response may follow a committed save. Never offer a fresh write
      // blindly; the user can inspect the authoritative chart first.
      feedback.textContent=e.message+' Έλεγξε την καρτέλα πριν επαναλάβεις την καταγραφή.';
      recoverSave.hidden=false;
    }
  }
  async function saveAmendment(){
    if(busy||!candidate)return;
    const ticket=generation,draftTicket=draftGeneration,id=patientId,editing=amendment;
    const active=()=>ticket===generation&&draftTicket===draftGeneration&&id===patientId&&editing===amendment&&!composer.hidden;
    if(isStructuredDraft()||candidate.prepared_note){
      if(taskEffectsKey&&taskEffectsKey!==reviewedTaskEffects)return;
      // Validate the already reviewed draft before the existing audited write.
      const snapshot=JSON.stringify(candidate);
      busy=true;saveButton.disabled=true;
      const checked=await preview();
      if(editing!==amendment||id!==patientId)return;
      busy=false;showAmendmentEffects();
      if(!active()||!checked?.can_save||!contextId||snapshot!==JSON.stringify(candidate))return;
    }else{
      if(!contextId){await preview();if(!active()||!contextId)return;}
      if(!previews.querySelector('.amendment-task-review')){await preview();if(active())feedback.textContent='Έλεγξε τις υποχρεώσεις και πάτησε ξανά «Αποθήκευση διορθώσεων».';return;}
    }
    if(!active())return;
    const body={context_id:contextId,expected_token:editing.expected_token,request_id:editing.request_id,candidate,pending_bindings:candidate.pending.map(p=>pendingBindings.get(p)||null)};
    const serialized=JSON.stringify(body);
    if(editing.submitted&&editing.submitted!==serialized){feedback.textContent='Η προηγούμενη αποθήκευση έχει αβέβαιο αποτέλεσμα. Έλεγξε την καρτέλα πριν κάνεις νέα διόρθωση.';return;}
    editing.submitted=serialized;busy=true;
    const controls=[...composer.querySelectorAll('button,input,textarea,select')];const disabled=controls.map(c=>c.disabled);controls.forEach(c=>c.disabled=true);
    feedback.textContent='Αποθήκευση διορθώσεων…';
    try{await request('/patient/'+encodeURIComponent(id)+'/visit/'+encodeURIComponent(editing.encounter_id)+'/amend',body);
      if(ticket!==generation||draftTicket!==draftGeneration)return;
      await open(id);showVisit(id,editing.encounter_id);window.dispatchEvent(new Event('cockpit:clinical-updates-changed'));
    }catch(e){if(active()){if(e.status===422)editing.submitted=null;feedback.textContent=(e.status===422?'Έλεγξε τα πεδία και κράτησε τις νέες υποχρεώσεις ανοικτές. ':e.message+' ')+'Το πρόχειρο διατηρήθηκε. Μπορείς να επαναλάβεις την ίδια αποθήκευση ή να κλείσεις και να ελέγξεις την καρτέλα.';busy=false;controls.forEach((c,i)=>c.disabled=disabled[i]);}}
  }
  async function renderUpdates(target,active,close,scope=patientId==='cockpit-cp1-test'?'test':'real'){const ticket=generation;target.replaceChildren();el(target,'p','Φόρτωση ενημερώσεων…');
    try{const data=await request('/clinical-updates?scope='+scope+'&active_only=true');if(ticket!==generation||!active())return;target.replaceChildren();
      button(target,scope==='test'?'Πραγματικοί φάκελοι':'Δοκιμαστικός ασθενής',()=>renderUpdates(target,active,close,scope==='test'?'real':'test'));
      const items=data.items.filter(p=>['open','awaiting_patient','awaiting_result'].includes(p.status));
      el(target,'p',items.length?'Ανοικτές υποχρεώσεις ανά ασθενή · έως 100':'Δεν υπάρχουν ανοικτές υποχρεώσεις.');
      const groups=new Map();
      for(const item of items){
        let group=groups.get(item.patient_id);
        if(!group){group=el(target,'section','','patient-updates-group');el(group,'h3',item.patient_name);groups.set(item.patient_id,group);}
        const b=button(group,'',async()=>{close();if(!canLeave())return;await open(item.patient_id);const current=chartPending.find(p=>p.pending_id===item.pending_id);if(current)showPending(item.patient_id,current);});
        b.className='doctor-action-row';b.dataset.pendingId=item.pending_id;
        const copy=el(b,'span');el(copy,'strong',item.description);el(copy,'small',(item.checkpoints?.next_checkpoint?.question||statuses[item.status]||item.status)+' · '+date(item.source_date));el(b,'span','›');
      }
    }catch(e){if(ticket===generation&&active()){target.replaceChildren();el(target,'p',e.message);}}
  }
  $('visitBackHome').addEventListener('click',()=>{if(!canLeave())return;reset();const u=new URL(location.href);u.searchParams.delete('chart');history.replaceState(null,'',u);});
  window.addEventListener('clinical:unauthenticated',reset);
  window.addEventListener('clinical:authenticated',()=>{reset();const id=new URL(location.href).searchParams.get('chart');if(id)open(id);});
  window.CockpitStoredChart={async openVisit(id,encounter){if(!canLeave()||pendingBusy)return false;if(await open(id)!==id)return false;return showVisit(id,encounter);},async openPending(id,pending,options={}){if(!canLeave())return;if(patientId!==id&&await open(id)!==id)return;const item=chartPending.find(p=>p.pending_id===pending);if(item)showPending(id,item,Boolean(options?.editMetadata));},open(id){if(!canLeave())return;return open(id);},reset,renderPending,renderUpdates,beginVisit,canLeave,cancelPendingRead(){if(patientId===null)generation++;}};
  window.addEventListener('pagehide',discardAudio);
  window.addEventListener('beforeunload',e=>{if(!composer.hidden&&(input.value.trim()||candidate||busy||audioRecorder||audioBlob||audioTranscript)){e.preventDefault();e.returnValue='';}});
  const id=new URL(location.href).searchParams.get('chart');if(id)open(id);
})();
