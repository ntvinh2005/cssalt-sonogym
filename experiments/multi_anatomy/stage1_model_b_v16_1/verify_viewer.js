"use strict";

const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sonogym-v161-viewer-"));
const chrome = spawn(process.argv[2], ["--headless", "--no-sandbox", "--disable-dev-shm-usage",
  "--disable-background-networking", "--window-size=1320,860", "--remote-debugging-pipe", "--user-data-dir="+profile],
  {stdio:["ignore","ignore","ignore","pipe","pipe"]});
const pending = new Map();
const errors = [];
const loaded = [];
let buffer = "", number = 0, sessionId;

chrome.stdio[4].on("data", chunk => {
  buffer += chunk.toString("utf8");
  let end;
  while ((end=buffer.indexOf("\x00")) >= 0) {
    const result = JSON.parse(buffer.slice(0,end));
    buffer = buffer.slice(end+1);
    if (result.method === "Runtime.exceptionThrown") errors.push(result.params.exceptionDetails);
    if (result.method === "Network.requestWillBeSent") loaded.push(result.params.request.url);
    if (!pending.has(result.id)) continue;
    const {resolve,reject} = pending.get(result.id);
    pending.delete(result.id);
    result.error ? reject(new Error(JSON.stringify(result.error))) : resolve(result.result);
  }
});
function command(method, params={}, useSession=true) {
  const id = ++number;
  const message = {id,method,params,...(sessionId && useSession ? {sessionId} : {})};
  return new Promise((resolve,reject) => {
    pending.set(id,{resolve,reject});
    chrome.stdio[3].write(JSON.stringify(message)+"\x00");
  });
}

async function read(expression) {
  const r = await command("Runtime.evaluate",{expression,returnByValue:true});
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}

async function wait(expression) {
  for (let k=0; k<80; k++) {
    if (await read(expression)) return;
    await new Promise(resolve => setTimeout(resolve, 150));
  }
  throw new Error("Viewer timeout: "+expression);
}

async function main() {
  const {targetId} = await command("Target.createTarget",{url:"about:blank"},false);
  ({sessionId} = await command("Target.attachToTarget",{targetId,flatten:true},false));
  await command("Page.enable");
  await command("Runtime.enable");
  await command("Network.enable");
  const url = pathToFileURL(path.resolve(process.argv[3])).href+"#s1405";
  await command("Page.navigate",{url});
  await wait("document.getElementById('cluster')?.options.length > 1");
  assert.equal(await read("document.getElementById('case').options.length"),44);
  assert.equal(loaded.filter(n=>n.includes("-evaluator.js")).length,0);
  assert.equal(await read("actor.id"),"s1405");
  assert.equal(await read("actor.xyz.length === 3*actor.vertex.length"),true);
  assert.equal(await read("actor.vertex.length === new Set(actor.vertex).size"),true);
  await read("document.getElementById('open-evaluator').click()");
  await wait("!document.getElementById('eval').hidden");
  assert.equal(await read("evaluation.maps.D4.length === actor.vertex.length"),true);
  assert.equal(await read("evaluation.full.length > evaluation.visible.length"),true);
  await read(`(() => { const cid=Object.values(evaluation.clusters).find(c=>c.geometry).id;
    pick(cid); document.getElementById('full').click(); document.getElementById('visible').click();
    document.getElementById('bias').click(); document.getElementById('extents').click();
    document.getElementById('graph').value='E2'; document.getElementById('oracle').value='groups'; paint(); })()`);
  assert.match(await read("document.getElementById('details').textContent"),/Center displacement/);
  assert.equal(await read("document.getElementById('cloud').width > 0"),true);
  if (await read("Boolean(actor.v162)")) {
    await wait("document.getElementById('v162-edge')?.options.length > 1");
    assert.equal(await read("actor.v162.levels['V162-R4'].length === actor.vertex.length"),true);
    assert.equal(await read("evaluation.v162.gained.length === actor.vertex.length"),true);
    await read(`(() => {
      document.getElementById('v162-map').value='relative';
      document.getElementById('v162-edges').value='forest';
      document.getElementById('v162-edge').value='0';
      document.getElementById('v162-oracle').value='damage';
      document.getElementById('v162-sacrum').click();
      paint();
    })()`);
    assert.match(await read("document.getElementById('v162-edge-detail').textContent"),/Learned offset/);
    assert.match(await read("document.getElementById('v162-node').textContent"),/R4 level/);
    console.log("PASS V16.2 edge, slot, Sacrum and preservation overlays");
  }
  if (await read("Boolean(actor.v163)")) {
    assert.equal(await read("actor.v163.maps['V163-H4'].length === actor.vertex.length"),true);
    assert.equal(await read("evaluation.v163.damaged.length === actor.vertex.length"),true);
    await read(`(() => {
      document.getElementById('v163-map').value='V163-H2';
      document.getElementById('v163-map').dispatchEvent(new Event('change'));
      document.getElementById('v163-relative').value='V163-H2';
      document.getElementById('v163-relative').dispatchEvent(new Event('change'));
      document.getElementById('v163-component').value='1';
      document.getElementById('v163-groups').click();
      document.getElementById('v163-edges').value='inversions';
      document.getElementById('v163-oracle').value='ideal';
      document.getElementById('v163-sacrum').click();
      paint();
    })()`);
    assert.match(await read("document.getElementById('v163-component-detail').textContent"),/Legal starts/);
    assert.match(await read("document.getElementById('v163-solver').textContent"),/H4 uses/);
    assert.match(await read("document.getElementById('v163-edge-status').textContent"),/components/);
    await read("document.getElementById('v163-edges').value='status'; paint(); true");
    console.log("PASS V16.3 numbering comparisons, component and edge inspection, violations and evaluator overlays");
  }
  if (await read("Boolean(actor.v164)")) {
    assert.equal(await read("actor.v164.candidates[0].identity"),0);
    assert.equal(await read("evaluation.v164.reference_levels.length === actor.vertex.length"),true);
    await read(`(() => {
      const c=document.getElementById('v164-candidate');
      c.selectedIndex=1;
      c.dispatchEvent(new Event('change'));
      document.getElementById('v164-evaluator').value='100';
      paint();
    })()`);
    assert.match(await read("document.getElementById('v164-detail').textContent"),/Oracle selection/);
    assert.match(await read("document.getElementById('v164-detail').textContent"),/S2 rank/);
    console.log("PASS V16.4 candidate browser, measured overlays and evaluator-only preservation oracle");
  }
  const shot = await command("Page.captureScreenshot",{format:"png"});
  fs.writeFileSync(process.argv[4],Buffer.from(shot.data,"base64"));
  await read("selectCase('s1391'); true");
  await wait("actor.id === 's1391'");
  assert.equal(await read("evaluation === null"),true);
  if (await read("Boolean(actor.v164)")) {
    assert.equal(await read("actor.v164.h3_available"),true);
    assert.equal(await read("evaluation===null"),true);
    await read("document.getElementById('open-evaluator').click()");
    await wait("!document.getElementById('eval').hidden");
    assert.equal(await read("Object.hasOwn(evaluation.v164.oracle,'100')"),true);
  }
  if (await read("Boolean(document.getElementById('dataset'))")) {
    for (const arm of ["E1","E2"]) {
      await read(`(() => { const d=document.getElementById('dataset'); d.value='${arm}';
        d.dispatchEvent(new Event('change')); })()`);
      await wait(`actor.dataset && $('status').textContent.includes('measured') && $('dataset').value === '${arm}'`);
      assert.equal(await read("evaluation === null"),true);
      assert.equal(await read("actor.xyz.length === 3*actor.vertex.length && actor.levels.P2.length === actor.vertex.length"),true);
      assert.equal(await read("actor.raw.length > 0 && actor.edges.E2.length > 0"),true);
      await read("$('graph').value='E2'; $('colors').value='raw-a'; paint(); $('colors').value='P2'; paint();");
      await read("$('open-evaluator').click()");
      await wait("!$('eval').hidden");
      assert.equal(await read("evaluation.dataset === actor.dataset && evaluation.truth.length === actor.vertex.length"),true);
      await read("$('oracle').value='reference'; paint();");
    }
    await read("$('dataset').value='E0'; $('dataset').dispatchEvent(new Event('change'))");
    await wait("Boolean(actor.v164) && $('status').textContent.includes('measured')");
    assert.equal(await read("evaluation === null"),true);
    console.log("PASS Model A V2 detector and fusion switch, native vertex alignment, E2 and separated evaluator layers");
  }
  assert.equal(errors.length,0,JSON.stringify(errors));
  console.log("PASS offline 44-case catalog, separated layers, measured vertex alignment, 3D controls and case change");
}

const timer=setTimeout(() => {
  console.error("Browser smoke test timed out");
  chrome.kill();
  process.exit(1);
}, 25000);
main().catch(error => {console.error(error);process.exitCode=1;}).finally(async () => {
  clearTimeout(timer);
  await Promise.race([command("Browser.close",{},false).catch(() => {}),
                      new Promise(resolve => setTimeout(resolve, 1000))]);
  chrome.stdio[3].destroy();
  chrome.stdio[4].destroy();
  chrome.unref();
  // Chrome can still flush its temporary profile after acknowledging Browser.close.
  await new Promise(resolve => setTimeout(resolve, 1000));
  try {
    fs.rmSync(profile,{recursive:true,force:true,maxRetries:5,retryDelay:200});
  } catch (error) {
    console.warn("Temporary browser profile cleanup deferred:", error.code);
  }
});
