/* Shared read-only projection of chart-owned secretary assignments. */
(() => {
  "use strict";
  const categories={appointment:"Ραντεβού",results:"Αποτελέσματα",referral:"Παραπεμπτικά",
    documents:"Έγγραφα / Άδειες",surgery:"Χειρουργεία",message:"Μηνύματα",medication:"Φάρμακα",other:"Λοιπά"};
  const priorities={normal:"Κανονική",high:"Αυξημένη"};
  const metadata=item=>[
    item.task_category ? categories[item.task_category]||"Μη διαθέσιμη κατηγορία" : "Χωρίς κατηγορία",
    item.task_priority ? "Προτεραιότητα · "+(priorities[item.task_priority]||"Μη διαθέσιμη") : "Χωρίς προτεραιότητα"
  ].join(" · ");
  async function read(signal){
    const r=await fetch("/clinical/chart-assignments",{credentials:"same-origin",cache:"no-store",
      signal:AbortSignal.any([signal,AbortSignal.timeout(20000)])});
    if(!signal.aborted&&[401,403].includes(r.status))window.dispatchEvent(new Event("clinical:unauthenticated"));
    if(!r.ok)throw Error("Assignment source unavailable");
    const result=await r.json();
    if(result?.source!=="chart_assignments"||!Array.isArray(result.items)||result.items.some(x=>
      !x||x.source!=="chart"||typeof x.id!=="string"||!x.id||typeof x.patient_id!=="string"||!x.patient_id||
      typeof x.patient_name!=="string"||typeof x.text!=="string"||!["open","done"].includes(x.status)||
      x.task_category!=null&&!Object.hasOwn(categories,x.task_category)||
      x.task_priority!=null&&!Object.hasOwn(priorities,x.task_priority)||
      x.instructions!=null&&typeof x.instructions!=="string")||
      new Set(result.items.map(x=>JSON.stringify([x.patient_id,x.id]))).size!==result.items.length)
      throw Error("Invalid assignment projection");
    return result.items;
  }
  function open(item){
    if(item?.source!=="chart"||!item.id||!item.patient_id)return;
    window.CockpitOpenChartAssignment?.(item.patient_id,item.id);
  }
  window.CockpitAssignments={read,open,metadata,categories,priorities};
})();
