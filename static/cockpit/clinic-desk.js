/* Topic hints for navigation only. Never assign a patient or change a checkpoint. */
(() => {
  "use strict";
  document.addEventListener("DOMContentLoaded",()=>document.documentElement.classList.add("desk-ready"),{once:true});
  const fold = value => String(value||"").normalize("NFD").replace(/\p{M}/gu,"").toLowerCase().replace(/ς/g,"σ");
  const tests=[
    ["Αναλύσεις",/αναλυσε|αιματολογ|εργαστηρι|βιοχημ|γενικη αιμα|αιμοληψ|blood test|\b(?:cbc|labs?|tsh|crp|pth)\b/],
    ["MRI",/\bmri\b|μαγνητικ/],
    ["Οστεοπόρωση · DXA",/\b(?:dxa|dexa|bmd)\b|οστικ.{0,8}πυκνοτ|οστεοπ[οω]ρω/],
    ["Ακτινογραφίες",/ακτινογρ|\bx[- ]?rays?\b/],
    ["Αξονική",/αξονικ|\bct\b/],
    ["Φυσιοθεραπεία",/φυσιοθερ|physio/]
  ];
  function topics(value) {
    const s=fold(value);
    return tests.filter(([,re])=>re.test(s)).map(([t])=>t);
  }
  function mail(item,detail=false) {
    const s=fold([item.from,item.subject,detail?item.body:""].join(" "));
    if(/γεσυ|g[eê]sy|gesy\.org|general healthcare system/.test(s)) return "ΓεΣΥ";
    if(/@(?:[\w-]+\.)*(?:cal|calendly)\.com(?:>|\s|$)/.test(s))
      return item.category==="review"?"Έλεγχος ραντεβού":"Πρόγραμμα";
    if(/χειρουργ|αλλαγ.{0,8}ωρα|ραντεβου|appointment|booking/.test(s))return "Πρόγραμμα";
    if(/τιμολογ|αποδειξ|πληρωμ|ενοικ|invoice|receipt|payment|payout|billing/.test(s))return "Οικονομικά";
    if(/εκθεσ|βεβαιωσ|πιστοποιητικ/.test(s))return "Έγγραφα";
    if(topics(s).length||/πορισμ|αποτελεσμ|results?|report/.test(s))return "Εξετάσεις";
    if(/radiolog|ακτινολογ|απεικον|mripaphos/.test(s))return "Απεικονίσεις";
    if(/wetransfer/.test(s)&&/sent you|\.zip|\.rar|σασ εστειλε/.test(s))return "Αρχεία προς έλεγχο";
    return "Αλληλογραφία";
  }
  function filters(root, labels, selected, choose) {
    if(!root)return;
    const nodes=labels.map(([value,n])=>{
      const b=document.createElement("button");
      b.type="button";b.className="desk-pill";b.setAttribute("aria-pressed",String(value===selected));
      b.textContent=(value||"Όλα")+" · "+n;
      b.onclick=()=>choose(value);
      return b;
    });
    root.replaceChildren(...nodes);
  }
  window.CockpitDesk=Object.freeze({mail,topics,filters,fold});
})();
