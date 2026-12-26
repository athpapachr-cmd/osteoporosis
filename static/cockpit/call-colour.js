(() => {
  "use strict";
  const prefix="cockpit.call-colour.v1.";
  const valid=new Set(["red","amber","blue"]);
  const cache=new Map();
  async function key(row){
    const bytes=new TextEncoder().encode(JSON.stringify([row.todo_id]));
    const digest=await crypto.subtle.digest("SHA-256",bytes);
    return prefix+Array.from(new Uint8Array(digest),n=>n.toString(16).padStart(2,"0")).join("");
  }
  async function hydrate(rows){
    await Promise.all(rows.filter(r=>r.todo_id).map(async row=>{
      try {
      const k=await key(row);
      if(row.handled===true){localStorage.removeItem(k);cache.delete(row.todo_id);return;}
      const value=localStorage.getItem(k);
      if(row.handled===false&&valid.has(value))cache.set(row.todo_id,{key:k,value});
      else cache.delete(row.todo_id);
      } catch {cache.delete(row.todo_id);}
    }));
  }
  async function set(row,value){
    if(row.handled!==false||!row.todo_id||(!valid.has(value)&&value!==""))throw Error("Invalid request");
    const k=await key(row);
    if(value){localStorage.setItem(k,value);cache.set(row.todo_id,{key:k,value});}
    else {localStorage.removeItem(k);cache.delete(row.todo_id);}
    window.dispatchEvent(new Event("cockpit:call-colour"));
  }
  async function clear(row){
    cache.delete(row.todo_id);
    try {const k=await key(row);localStorage.removeItem(k);} catch {}
    window.dispatchEvent(new Event("cockpit:call-colour"));
  }
  function get(row){return row.handled===false?cache.get(row.todo_id)?.value||null:null;}
  window.CockpitCallColour={hydrate,set,clear,get,prefix};
})();
