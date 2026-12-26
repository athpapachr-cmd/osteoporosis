'use strict';
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const {webcrypto} = require('node:crypto');
const stored = new Map();
let blocked = false;
const localStorage = {
  getItem(key) { if (blocked) throw Error('blocked'); return stored.get(key) || null; },
  setItem(key, value) { if (blocked) throw Error('blocked'); stored.set(key, value); },
  removeItem(key) { if (blocked) throw Error('blocked'); stored.delete(key); }
};
function load() {
  const window = {dispatchEvent() {}};
  vm.runInNewContext(fs.readFileSync('static/cockpit/call-colour.js','utf8'),
    {window, crypto:webcrypto, TextEncoder, Uint8Array, localStorage, Event:class {}});
  return window.CockpitCallColour;
}
(async () => {
  const row = {todo_id:'synthetic-1',handled:false,name:'synthetic name',summary:'synthetic text'};
  const first=load();
  await first.set(row,'blue');
  assert.equal(first.get(row),'blue');
  assert(!JSON.stringify([...stored]).includes('synthetic'));
  const second=load();
  await second.hydrate([{...row,summary:'changed source text'}]);
  assert.equal(second.get(row),'blue');
  await second.clear({...row,handled:true});
  assert.equal(stored.size,0);
  await second.hydrate([row]);
  assert.equal(second.get(row),null);
  blocked=true;
  await assert.rejects(second.set(row,'red'));
  await second.hydrate([row]);
  await second.clear({...row,handled:true});
  console.log('Call colour persistence and storage failure PASS');
})().catch(error=>{console.error(error);process.exitCode=1;});
