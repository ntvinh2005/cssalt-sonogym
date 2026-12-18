"use strict";

const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { pathToFileURL } = require("node:url");

const profile = fs.mkdtempSync(path.join(os.tmpdir(), "sonogym-scan-viewer-"));
const chrome = spawn(process.argv[2], ["--headless", "--no-sandbox", "--disable-dev-shm-usage",
  "--disable-background-networking", "--allow-file-access-from-files", "--window-size=1320,860", "--remote-debugging-pipe", "--user-data-dir="+profile],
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

const [before, replay, evidence, ...requiredVariants] = process.argv.slice(3);
const after = replay.endsWith(".json") ? (() => {
  const {node,port,token}=JSON.parse(fs.readFileSync(replay,"utf8"));
  return "http://"+node+":"+port+"/"+token+"/index.html?view=calibrated-v9";
})() : replay;
const sample = {s0513:.50, s0703:.32, s1372:.76, s1233:.48, s0344:.61};
const position = (desktop) => command("Emulation.setDeviceMetricsOverride",desktop ?
  {width:1440, height:1040, deviceScaleFactor:1, mobile:false} :
  {width:390, height:844, deviceScaleFactor:2, mobile:false});

async function open(viewer, id, ratio, caseCount=44) {
  const url = (viewer.startsWith("http") ? viewer : pathToFileURL(path.resolve(viewer,"index.html")).href)+"#"+id;
  await command("Page.navigate",{url});
  await wait(`document.querySelector('#case-id')?.textContent==='${id}' && Boolean(document.querySelector('#ultrasound')?.dataset.frame)`);
  assert.equal(await read("document.querySelectorAll('.case-row').length"),caseCount);
  const wanted = await read(`Math.floor(state.data.frames.length*${ratio})`);
  await read(`setStage(0); seek(${wanted}); true`);
  await wait(`Number(document.querySelector('#ultrasound')?.dataset.frame)===${wanted}`);
  return wanted;
}

const live = () => read(`(() => {
  const canvas=$("ultrasound"), depth=$("depth-ruler"), c=canvas.getBoundingClientRect(), r=depth.getBoundingClientRect();
  const frame=state.data.frames[state.frame];
  return {case:state.data.id, frame:state.frame, sequence:frame.sequence, station:frame.station, lane:frame.lane,
    time:frame.time, dpr:devicePixelRatio, canvasWidth:c.width, canvasHeight:c.height, top:c.top,
    rulerTop:r.top, rulerHeight:r.height, bufferWidth:canvas.width, bufferHeight:canvas.height,
    fit:getComputedStyle(canvas).objectFit, imageBottom:c.bottom,
    expectedFrame:canvas.dataset.frame, cloud:$("cloud").dataset.pointCount,
    ticks:[...depth.querySelectorAll(".tick")].map(t=>{
      const a=t.getBoundingClientRect(); return [Number(t.dataset.depthMm),a.top+a.height/2];
    })};
})()`);

function closeTo(got,want,tolerance=.12) {
  assert(Math.abs(got-want)<=tolerance, `${got} not within ${tolerance} of ${want}`);
}

async function shot(name) {
  const result = await command("Page.captureScreenshot",{format:"png"});
  fs.writeFileSync(path.join(evidence,name+".png"),Buffer.from(result.data,"base64"));
}

async function change(id, checked, ready) {
  await read(`if ($("${id}").checked!==${checked}) $("${id}").click(); true`);
  if (ready) await wait(ready);
}

function validateTicks(view) {
  closeTo(view.canvasHeight,view.rulerHeight);
  closeTo(view.top,view.rulerTop);
  closeTo(view.canvasWidth/view.canvasHeight,.75,.001);
  assert.equal(view.bufferHeight,200);
  for (const [mm,y] of view.ticks) closeTo(y,view.top+view.canvasHeight*((mm-3)/.5+.5)/200);
  assert.deepEqual(view.ticks.map(([mm])=>mm),[10,20,30,40,50,60,70,80,90,100,3,102.5]);
}

async function nativePixels(frame) {
  const result = await command("Runtime.evaluate",{awaitPromise:true,returnByValue:true,expression:
    `(async () => {
      const data=state.data, frame=${frame};
      const image=await loadScan(Math.floor(frame/data.perSheet));
      const at=frame%data.perSheet, w=scanCalibration.width,h=scanCalibration.height;
      const raw=document.createElement("canvas"); raw.width=w; raw.height=h;
      raw.getContext("2d").drawImage(image,(at%data.columns)*w,Math.floor(at/data.columns)*h,w,h,0,0,w,h);
      const r=raw.getContext("2d").getImageData(0,0,w,h).data;
      const shown=scanRaster.getContext("2d").getImageData(0,0,w,h).data;
      return {same:r.every((x,i)=>shown[i]===x), grayscale:r.every((x,i)=>i%4===3 || x===r[i-i%4]),
              dark:Array.from(r.filter((x,i)=>i%4===0 && x<=5)).length/(w*h)};
    })()`});
  if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails));
  assert(result.result.value.same && result.result.value.grayscale);
  return result.result.value.dark;
}

async function synthetic() {
  const matched=await read(`(() => {
    const {width,height}=scanCalibration;
    const grid=document.createElement("canvas"); grid.width=width; grid.height=height;
    const ctx=grid.getContext("2d"); ctx.fillStyle="#161616"; ctx.fillRect(0,0,width,height);
    const columns=[45,75,105], rows=[0,100,199];
    ctx.fillStyle="#fff";
    for (let i=0;i<rows.length;i++) ctx.fillRect(columns[i]-2,rows[i],5,1);
    const results=[];
    for (const trapezoid of [false,true]) {
      drawScanRaster(grid,0,0,trapezoid);
      drawScanOverlay(columns,rows,0,rows.length,trapezoid,true);
      const r=scanRaster.getBoundingClientRect(), o=scanOverlay.getBoundingClientRect();
      const stroke=scanOverlay.getContext("2d"), image=scanRaster.getContext("2d");
      const n=scanRaster.width;
      results.push(rows.every((y,i)=>{
        const span=trapezoid ? n*(.68+.32*y/199) : n;
        const x=Math.floor((n-span)/2+(columns[i]+.5)*span/width);
        return image.getImageData(x,y,1,1).data[0]>220 && stroke.getImageData(x,y,1,1).data[3]>20;
      }) && r.y===o.y && r.height===o.height && r.width===o.width && r.x===o.x);
    }
    scanRaster.hidden=true; drawUltrasound();
    return results;
  })()`);
  assert.deepEqual(matched,[true,true]);
}

async function verifyV33(){
  if(await read("Boolean(window.SONO_V33_OBSERVATIONS)")){
    const names=await read("Object.keys(window.SONO_V33_OBSERVATIONS)");
    assert.equal(names.length,8);
    await position(false);
    const controlPosition=await read('getComputedStyle($("v33-open")).position');
    assert(!["fixed","absolute"].includes(controlPosition));
    await position(true);
    await read('$("v33-open").click(); true');
    for(const id of names){
      await read(`$("v33-case").value="${id}"; $("v33-case").dispatchEvent(new Event("change")); true`);
      assert.equal(await read('$("v33-sample").options.length'),12);
      const items=await read('$("v33-sample").options.length');
      for(let i=0;i<items;i++){
        await read(`$("v33-sample").value="${i}"; $("v33-sample").dispatchEvent(new Event("change")); true`);
        await wait('[...$("v33-observations").querySelectorAll("img")].filter(el=>!el.hidden).every(el=>el.complete&&el.naturalWidth===150&&el.naturalHeight===200)');
      }
    }
    await shot("v33-paired-observations");
    await read('$("v33-observations").close(); true');
    const nested=await read('Object.entries(configurations.cases).filter(([,a])=>a.includes("V33-Nested")).map(([k])=>k)');
    for(const id of nested){
      const initial=loaded.length;
      await read(`loadCase("${id}","V33-Nested"); true`);
      await wait(`state.data.id==="${id}" && state.data.variant==="V33-Nested" && !state.loading`);
      assert(await read(`(() => {
        const d=state.data,n=d.vertex.length;
        return !state.reference && !d.jointIdentityTruth && d.vertex.every((v,i)=>v===i) &&
          d.xyz.length===3*n && d.rawVoxel.every(v=>v<n) &&
          Object.values(d.methods).every(m=>m.values.length===n && m.side.length===n);
      })()`));
      assert(!loaded.slice(initial).some(url=>/V33-Nested-evaluation\.js$/.test(url)));
    }
    if(nested.length){
      await read('setStage(3); $("representation-audit").open=true; true');
      await shot("v33-nested-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Fixed lumbar joint identity")');
      assert(loaded.some(url=>/V33-Nested-evaluation\.js$/.test(url)));
      await shot("v33-nested-evaluator");
    }
    fs.writeFileSync(path.join(evidence,"v33-browser-audit.json"),JSON.stringify({pairedAnatomies:names,nestedAnatomies:nested,pairedViews:96},null,2)+"\n");
    console.log(`PASS V33 matched 96 image pairs and ${nested.length} nested anatomies`);
  }
}

async function verifyV35() {
  await open(after,"s0519",.4);
  await read('$("v35-open").click(); true');
  await wait('$("v35-events").open && $("v35-image").complete && $("v35-image").naturalWidth===150');
  const cases = await read('Object.keys(window.SONO_V35_INDEX)');
  assert(cases.includes("s0519"));
  assert.equal(loaded.some(url=>/v35\/.+\/evaluator\.js$/.test(url)),false);
  const modes=await read('[...$("v35-domain").options].map(e=>e.value)');
  assert(modes.includes("direct"));
  if (modes.includes("sweep")){
    await read('$("v35-domain").value="sweep"; $("v35-domain").dispatchEvent(new Event("change")); true');
    await wait('$("v35-image").src.includes("/s0519/sweep/") && $("v35-image").naturalWidth===150');
  }
  await read('$("v35-frame").value="10"; $("v35-frame").dispatchEvent(new Event("input")); true');
  await wait('$("v35-image").src.endsWith("/10.png") && $("v35-image").naturalWidth===150 && $("v35-pose").textContent.includes("relative rotation")');
  await shot("v35-actor");
  await read('$("v35-reference").click(); true');
  await wait('!$("v35-evaluator").hidden && $("v35-evaluator").textContent.includes("Evaluator event")');
  assert(loaded.some(url=>/v35\/s0519\/.+\/evaluator\.js$/.test(url)));
  await position(false);
  await wait('window.innerWidth===390 && window.matchMedia("(max-width:550px)").matches');
  const layout = await read(`(() => {
    const dialog=$("v35-events"), {left,right}=dialog.getBoundingClientRect();
    return {left,right,viewport:window.innerWidth,scroll:dialog.scrollWidth,client:dialog.clientWidth};
  })()`);
  assert(layout.left>=0 && layout.right<=layout.viewport && layout.scroll<=layout.client+1,JSON.stringify(layout));
  await shot("v35-mobile-evaluation");
  const mapAvailable=await read('Boolean(window.SONO_V35_INDEX.s0519 && $("v35-map"))');
  if (mapAvailable){
    await read('$("v35-map").click(); true');
    await wait('state.data.variant==="V35-Repair" && $("method").value.endsWith("-safeguarded")');
    assert.equal(loaded.some(url=>/V35-Repair-evaluation\.js$/.test(url)),false);
    await read('flipReference(); true');
    await wait('Boolean(state.reference)');
    assert(loaded.some(url=>/V35-Repair-evaluation\.js$/.test(url)));
  }
  fs.writeFileSync(path.join(evidence,"v35-browser-audit.json"),JSON.stringify({
    acquisitionAnatomies:cases,acquisitionModes:modes,alignedFrame:10,evaluatorLoadsOnRequest:true,
    repairActor:mapAvailable,repairEvaluator:mapAvailable,mobileLayout:layout,scriptErrors:errors.length
  },null,2)+"\n");
  console.log("PASS V35 registered frames, actor repair, on-demand evaluator, and mobile Chromium");
}

async function verifyV34() {
  await open(after,"s0058",.48);
  await read('loadCase("s0058","V34-Repair"); true');
  await wait('state.data.variant==="V34-Repair" && $("method").value==="V34-Emit"');
  assert.equal(await read('$("method").querySelectorAll("option").length>=2'),true);
  assert.equal(loaded.some(url=>/V34-Repair-evaluation\.js$/.test(url)),false);
  await read('flipReference(); true');
  await wait('Boolean(state.reference)');
  assert(loaded.some(url=>/V34-Repair-evaluation\.js$/.test(url)));
  await shot("v34-repair-evaluation");
  await read('$("v34-open").click(); true');
  await wait('$("v34-counting").open && $("v34-image").complete && $("v34-image").naturalWidth===150');
  const cases=await read('[...$("v34-case").options].map(e=>e.value)');
  assert.equal(cases.length,8);
  assert.equal(loaded.some(url=>/v34-frames\/.+\/evaluator\.js$/.test(url)),false);
  await read('$("v34-case").value="s0726"; $("v34-case").dispatchEvent(new Event("change")); true');
  await read('$("v34-arm").value="robot"; $("v34-arm").dispatchEvent(new Event("change")); true');
  await wait('$("v34-image").src.includes("/s0726/robot/") && $("v34-image").naturalWidth===150');
  await read('$("v34-frame").value="10"; $("v34-frame").dispatchEvent(new Event("input")); true');
  await wait('$("v34-image").src.endsWith("/10.png") && $("v34-image").naturalWidth===150');
  await read('$("v34-reference").click(); true');
  await wait('!$("v34-qualified").hidden && $("v34-qualified").textContent.includes("Evaluator event")');
  assert(loaded.some(url=>/v34-frames\/s0726\/robot\/evaluator\.js$/.test(url)));
  await position(false);
  await wait('window.innerWidth===390 && window.matchMedia("(max-width:550px)").matches');
  const layout = await read(`(() => {
    const dialog = $("v34-counting");
    const {left,right} = dialog.getBoundingClientRect();
    return {left,right,viewport:window.innerWidth,scroll:dialog.scrollWidth,client:dialog.clientWidth};
  })()`);
  assert(layout.left >= 0 && layout.right <= layout.viewport &&
         layout.scroll <= layout.client + 1, JSON.stringify(layout));
  await shot("v34-mobile-counting");
  fs.writeFileSync(path.join(evidence,"v34-browser-audit.json"),JSON.stringify({
    acquisitionAnatomies:cases, alignedFrame:10, mobileWidth:390, evaluatorLoadsOnRequest:true,
    repairActor:true, repairEvaluator:true, mobileLayout:layout, scriptErrors:errors.length},null,2)+"\n");
  console.log("PASS V34 repair, registered ultrasound scrubbing, separate evaluator layer and mobile Chromium");
}

async function verifyV37() {
  await open(after, "s0015", .40);
  await read('loadCase("s0015","V37-Hierarchy"); true');
  await wait('state.data.variant==="V37-Hierarchy" && state.method==="V37-Parts"');
  assert.equal(loaded.some(url=>url.endsWith("V37-Hierarchy-evaluation.js")), false);
  await read('$("representation-audit").open=true; $("method").value="V37-B2"; $("method").dispatchEvent(new Event("change")); true');
  await wait('!$("representation-embedding").hidden && Number($("representation-embedding").dataset.points)>0');
  await read('$("method").value="V37-B4"; $("method").dispatchEvent(new Event("change")); true');
  await wait('!$("v37-vote-open").hidden');
  await read('$("v37-vote-open").click(); true');
  await wait('$("v37-vote-dialog").open && Number($("v37-vote-canvas").dataset.votes)>0');
  const vectors=await read('Number($("v37-vote-canvas").dataset.votes)');
  await shot("v37-center-votes");
  await read('$("v37-vote-dialog").close(); true');
  await change("reference", true, 'Boolean(state.data.jointIdentityTruth?.["V37-B4"]?.error.length)');
  assert(loaded.some(url=>url.endsWith("V37-Hierarchy-evaluation.js")));
  assert.equal(errors.length,0,JSON.stringify(errors));
  fs.writeFileSync(path.join(evidence,"v37-browser-audit.json"),
    JSON.stringify({case:"s0015", embedding:true, vectors, evaluatorLoadsOnRequest:true, scriptErrors:0},null,2)+"\n");
  console.log("PASS V37 group modes, learned embedding, virtual vote vectors and separate evaluator in Chromium");
}

async function verifyV38() {
  await open(after, "s0762", .40, 3);
  assert.equal(loaded.some(url=>url.endsWith("v38/s0762/evaluator.js")),false);
  await read('$("v38-open").click(); true');
  await wait('$("v38-evidence").open && Boolean($("v38-images").querySelector("canvas[data-ready]"))');
  await wait('$("v38-shape-image").complete && $("v38-shape-image").naturalWidth > 0');
  assert.equal(loaded.some(url=>url.endsWith("v38/s0762/evaluator.js")),false);
  await change("v38-reference",true,'$("v38-images").textContent.includes("Provisional")');
  assert(loaded.some(url=>url.endsWith("v38/s0762/evaluator.js")));
  await shot("v38-observed-evidence");
  await read('$("v38-evidence").close(); setStage(3); $("method").value="V38-Shape"; $("method").dispatchEvent(new Event("change")); true');
  await wait('state.method==="V38-Shape"');
  assert.equal(errors.length,0,JSON.stringify(errors));
  await shot("v38-actual-proposal");
  console.log("PASS V38 measured B-mode, shape-ray views, original V34 and experimental map with separate evaluator annotations");
}

async function main() {
  fs.mkdirSync(evidence,{recursive:true});
  const {targetId} = await command("Target.createTarget",{url:"about:blank"},false);
  ({sessionId} = await command("Target.attachToTarget",{targetId,flatten:true},false));
  await command("Page.enable");
  await command("Runtime.enable");
  await command("Network.enable");
  await position(true);
  if(process.env.SONOGYM_V38_ONLY==="1"){
    await verifyV38();
    return;
  }
  if(process.env.SONOGYM_V37_ONLY==="1"){
    await verifyV37();
    return;
  }
  if(process.env.SONOGYM_V35_ONLY==="1"){
    await verifyV35();
    assert.equal(errors.length,0,JSON.stringify(errors));
    return;
  }
  if(process.env.SONOGYM_V34_ONLY==="1"){
    await verifyV34();
    assert.equal(errors.length,0,JSON.stringify(errors));
    return;
  }
  if(process.env.SONOGYM_V33_ONLY==="1"){
    await open(after,"s0010",.48);
    assert(await read("Boolean(window.SONO_V33_OBSERVATIONS)"));
    await verifyV33();
    assert.equal(errors.length,0,JSON.stringify(errors));
    return;
  }
  await open(before,"s0513",sample.s0513);
  const previous = await live();
  const contentHeight = previous.canvasWidth/(previous.bufferWidth/previous.bufferHeight);
  closeTo(contentHeight/previous.canvasHeight,.5,.001);
  assert.equal(previous.fit,"contain");
  await shot("before-s0513-trapezoid");
  await change("trapezoid",false,'$("ultrasound").dataset.shape==="original"');
  await shot("before-s0513-native");
  await change("overlay",true);
  await shot("before-s0513-native-overlay");

  const rows=[], routingCases=[], numberedRoutingCases=[], checkpointCases=[], jointCases=[], decisionCases=[], jointIdentityCases=[], sideRecoveryCases=[], observationCases=[], operation95Cases=[];
  for (const [id,ratio] of Object.entries(sample)) {
    const frame=await open(after,id,ratio);
    const warped=await live();
    validateTicks(warped);
    assert.equal(warped.bufferWidth,300);
    await change("trapezoid",false,'$("ultrasound").dataset.shape==="original"');
    const raw=await live();
    validateTicks(raw);
    assert.equal(raw.bufferWidth,150);
    closeTo(raw.top,warped.top);
    closeTo(raw.canvasHeight,warped.canvasHeight);
    const dark=await nativePixels(frame);
    const original=await read('scanRaster.toDataURL()');
    await shot(`after-${id}-native`);
    await change("overlay",true);
    assert.equal(await read('scanRaster.toDataURL()'),original);
    assert.equal(await read("state.frame"),frame);
    assert.equal(await read('$("cloud").dataset.pointCount'),raw.cloud);
    await shot(`after-${id}-native-overlay`);
    await change("trapezoid",true,'$("ultrasound").dataset.shape==="trapezoid"');
    assert.equal(await read("state.frame"),frame);
    if (id==="s0513") await shot("after-s0513-trapezoid-overlay");
    await change("overlay",false);
    await shot(`after-${id}-trapezoid`);
    const beforeDepth=await read("scanRaster.toDataURL()");
    await change("show-depth",false);
    assert.equal(await read("scanRuler.hidden"),true);
    assert.equal(await read("scanRaster.toDataURL()"),beforeDepth);
    await change("show-depth",true);
    rows.push({raw,warped,darkFractionAtMost5:dark});
    if (id==="s0513") {
      assert(warped.canvasHeight>1.9*contentHeight);
      await synthetic();
    }
  }
  await position(false);
  await wait("devicePixelRatio===2");
  await open(after,"s0513",sample.s0513);
  const mobile=await live();
  validateTicks(mobile);
  await read('$("ultrasound").closest(".image-panel").scrollIntoView(); true');
  await shot("after-s0513-mobile-dpr2");
  assert.equal(await read("document.querySelector('.scan-raster').getBoundingClientRect().right < innerWidth"),true);
  await synthetic();
  await read('$("play").click(); true');
  await wait("Number(scanRaster.dataset.frame)>"+mobile.frame);
  await read('$("play").click(); true');
  await wait("Number(scanRaster.dataset.frame)===state.frame");
  const paused=await live();
  await read("seek(0); true");
  await wait("Number(scanRaster.dataset.frame)===0");
  assert.notEqual(paused.frame,await read("state.frame"));
  await read("loadCase('s0703'); true");
  await wait('scanRaster.dataset.case==="s0703" && Number(scanRaster.dataset.frame)===state.frame');
  if (requiredVariants.length) assert(await read("Boolean(configurations)"),"Required reconstruction configurations failed to load");
  if (await read("Boolean(configurations)")) {
    await open(after,"s1379",.55);
    await wait("state.data.id==='s1379' && !state.loading");
    const frame=await read("state.frame");
    const variants=await read('Array.from($("reconstruction").options).map(x=>x.value)');
    assert(["E0","V2","E1",...requiredVariants].every(variant=>variants.includes(variant)));
    for (const variant of variants) {
      await read(`$("reconstruction").value="${variant}"; $("reconstruction").dispatchEvent(new Event("change")); true`);
      await wait(`state.data.variant==="${variant}" && !scanRaster.hidden && !state.loading`);
      assert.equal(await read("state.frame"),frame);
      assert.equal(await read("state.reference===null"),true);
      assert.equal(await read('state.data.xyz.length===3*state.data.vertex.length && state.data.methods[state.method].values.length===state.data.vertex.length'),true);
      if (requiredVariants.includes(variant) && !["V24","V25"].includes(variant) && !variant.startsWith("V25_1_") && !variant.startsWith("V26-") && !variant.startsWith("V27-") && !variant.startsWith("V28-") && !variant.startsWith("V29-") && !variant.startsWith("V30-") && !variant.startsWith("V31-") && !variant.startsWith("V32-")) {
        await read('setStage(3); $("show-graph").checked=true; drawCloud(); true');
        assert.equal(await read('state.data.graph.length===6*state.data.graphDetails.edges.length'),true);
        assert.equal(await read('state.data.graphDetails.probability.every(row=>row.length===9)'),true);
        assert.equal(await read('Array.from(document.querySelectorAll(".cluster-tag:not([hidden])")).every(tag=>/^(TP|SAP|SP) · L[1-5]$/.test(tag.textContent))'),true);
        await shot(`s1379-${variant}-graph-labels`);
        await read('setStage(0); true');
      }
      await read("flipReference(); true");
      await wait("state.reference!==null");
      assert.equal(await read("state.reference.length===state.data.vertex.length"),true);
      await read(`flipReference(); setStage(0); seek(${frame}); true`);
      await wait("Number(scanRaster.dataset.frame)===state.frame");
    }
    if (await read("Boolean(configurations.identity)")) {
      await read('loadCase("s1379","V17-frozen"); true');
      await wait('state.data.variant==="V17-frozen" && !state.loading');
      const original=await read('Array.from(state.data.methods.P2.values)');
      await read('loadCase("s1379","V18"); true');
      await wait('state.data.variant==="V18" && !state.loading');
      assert.deepEqual(await read('Array.from(state.data.methods.P2.values)'),original);
      await read('$("identity-audit").open=true; true');
      await wait('$("identity-audit-content").textContent.includes("gate closed")');
      assert.equal(await read('$("identity-audit-content").textContent.includes("Evaluator-only")'),false);
      assert(!loaded.some(url=>url.endsWith("absolute-evaluator.js")));
      await shot("v18-actor-evidence");
      await read('flipReference(); true');
      await wait('$("identity-audit-content").textContent.includes("Evaluator-only candidate oracle")');
      await shot("v18-evaluator-evidence");
      await read('flipReference(); true');
      await wait('!$("identity-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V18 exact fallback, measured evidence panel and evaluator-only candidate oracle separation");
    }
    if (await read("Boolean(configurations.factor)")) {
      await read('loadCase("s1379","V19"); true');
      await wait('state.data.variant==="V19" && !state.loading');
      assert.equal(await read('state.method==="F5" && state.data.methods.F5.values.length===state.data.vertex.length'),true);
      await read('$("factor-audit").open=true; true');
      await wait('$("factor-audit-content").textContent.includes("Candidate energy")');
      assert.equal(await read('$("factor-node").options.length>0 && $("factor-edge").options.length>0 && $("factor-group").options.length>0'),true);
      await read('$("factor-edge").selectedIndex=1; $("factor-edge").dispatchEvent(new Event("change")); true');
      assert.equal(await read('$("factor-audit-content").textContent.includes("Relationship evidence")'),true);
      assert(!loaded.some(url=>url.endsWith("factor-evaluator.js")));
      await shot("v19-factor-actor");
      await read('flipReference(); true');
      await wait('$("factor-audit-content").textContent.includes("Evaluator-only candidate oracle")');
      await shot("v19-factor-evaluator");
      await read('flipReference(); true');
      await wait('!$("factor-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V19 factor inspection, exact per-cloud vertex alignment and separate evaluator fetch");
    }
    if (await read("Boolean(configurations.assignment)")) {
      await read('loadCase("s1364","V20"); true');
      await wait('state.data.id==="s1364" && state.data.variant==="V20" && !state.loading');
      assert.equal(await read('state.method==="S6" && state.data.methods.S6.values.length===state.data.vertex.length'),true);
      await read('$("factor-audit").open=true; true');
      await wait('$("factor-audit-content").textContent.includes("Counterfactual L1–L5")');
      await read('$("factor-audit").scrollIntoView({block:"start"}); true');
      await shot("v20-assignment-actor");
      assert(!loaded.some(url=>url.endsWith("assignment-evaluator.js")));
      await read('flipReference(); true');
      await wait('$("factor-audit-content").textContent.includes("Evaluator-only candidate oracle")');
      await shot("v20-assignment-evaluator");
      await read('flipReference(); true');
      await wait('!$("factor-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V20 original indices, counterfactual inspector and separate evaluator fetch");
    }
    if (await read("Boolean(configurations.landmark)")) {
      await read('loadCase("s1391","V21"); true');
      await wait('state.data.id==="s1391" && state.data.variant==="V21" && !state.loading');
      assert.equal(await read('state.method==="E5" && state.data.methods.E5.values.length===state.data.vertex.length'),true);
      await read('setStage(0); seek(state.data.frames.findIndex(r=>state.data.landmarkActor.frames[r.sequence])); true');
      await wait('scanOverlay.dataset.landmarkMarks==="2"');
      await shot("v21-c1-paired-margins");
      await read('$("factor-audit").open=true; true');
      await wait('$("factor-audit-content").textContent.includes("Associated L5 clusters")');
      assert(!loaded.some(url=>url.endsWith("landmark-evaluator.js")));
      await read('flipReference(); true');
      await wait('$("factor-audit-content").textContent.includes("Evaluator-only ideal L5 / S1")');
      await read('$("factor-audit").scrollIntoView({block:"start"}); true');
      await shot("v21-reference-landmark");
      await read('flipReference(); true');
      await wait('!$("factor-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V21 held margin projection, original point indexing and separate oracle fetch");
    }
    if (await read("Boolean(configurations.propagation)")) {
      await read('loadCase("s1391","V22"); true');
      await wait('state.data.id==="s1391" && state.data.variant==="V22" && !state.loading');
      assert(await read('state.method==="V22P6" && ["V22P0","V22P1","V22P6"].every(k=>state.data.methods[k].values.length===state.data.vertex.length)'));
      await read('setStage(0); seek(state.data.frames.findIndex(r=>state.data.landmarkActor.frames[r.sequence])); true');
      await wait('scanOverlay.dataset.landmarkMarks==="2"');
      await read('setStage(3); $("factor-audit").open=true; true');
      await wait('$("factor-audit-content").textContent.includes("Propagated level beliefs")');
      assert(await read('$("factor-group").parentElement.hidden'));
      await read('$("factor-node").selectedIndex=Math.min(2,$("factor-node").length-1); $("factor-node").dispatchEvent(new Event("change")); true');
      await wait('$("factor-audit-content").textContent.includes("Initial level beliefs")');
      assert(!loaded.some(url=>url.endsWith("propagation-evaluator.js")));
      await shot("v22-graph-propagation");
      await read('flipReference(); true');
      await wait('$("factor-audit-content").textContent.includes("Evaluator-only fixed lumbar correctness")');
      await read('flipReference(); true');
      await wait('!$("factor-audit-content").textContent.includes("Evaluator-only")');
      await read('loadCase("s1372","V22"); true');
      await wait('state.data.id==="s1372" && state.data.variant==="V22" && !state.loading');
      assert.equal(await read("state.data.landmarkActor.scope"),"unavailable");
      console.log("PASS V22 landmark overlays, V21/V22 aligned arrays, propagation controls and evaluator-only fetch");
    }
    if (await read("Boolean(configurations.correspondence)")) {
      await read('loadCase("s1391","V23"); true');
      await wait('state.data.id==="s1391" && state.data.variant==="V23" && !state.loading');
      assert(await read('state.method==="V23T5" && ["V23T0","V23T3","V23T4","V23T5"].every(k=>state.data.methods[k].values.length===state.data.vertex.length)'));
      await read('setStage(0); seek(state.data.frames.findIndex(r=>state.data.landmarkActor.frames[r.sequence])); true');
      await wait('scanOverlay.dataset.landmarkMarks==="2"');
      await read('setStage(3); $("factor-audit").open=true; true');
      await wait('$("factor-audit-content").textContent.includes("Initial absolute-level evidence")');
      assert(!loaded.some(url=>url.endsWith("correspondence-evaluator.js")));
      assert(await read('[...$("factor-candidate").options].every(o=>!o.value.startsWith("O"))'));
      await read('$("factor-candidate").value="J0"; $("factor-candidate").dispatchEvent(new Event("change")); true');
      await wait('state.data.displayedCorrespondence.key==="J0"');
      await read('$("factor-candidate").value="J5"; $("factor-candidate").dispatchEvent(new Event("change")); true');
      await wait('state.data.displayedCorrespondence.key==="J5"');
      await shot("v23-measured-joint-correspondence");
      await read('flipReference(); true');
      await wait('[...$("factor-candidate").options].some(o=>o.value==="O5")');
      await read('$("factor-candidate").value="O5"; $("factor-candidate").dispatchEvent(new Event("change")); true');
      await wait('state.data.displayedCorrespondence.key==="O5" && $("factor-audit-content").textContent.includes("Evaluator-only fixed lumbar bins")');
      await shot("v23-perfect-correspondence-evaluator");
      await read('flipReference(); true');
      await wait('[...$("factor-candidate").options].every(o=>!o.value.startsWith("O"))');
      await read('loadCase("s1372","V23"); true');
      await wait('state.data.id==="s1372" && state.data.variant==="V23" && !state.loading');
      assert.equal(await read("state.data.landmarkActor.scope"),"unavailable");
      console.log("PASS V23 measured and perfect correspondence layering, six-state beliefs and sealed vertex alignment");
    }
    if (await read("Boolean(configurations.representationAudit?.V24)")) {
      await read('loadCase("s1391","V24"); true');
      await wait('state.data.id==="s1391" && state.data.variant==="V24" && !state.loading');
      assert(await read('!state.data.graph && ["V24R1","V24R2"].every(k=>state.data.representations[k].membership.length===state.data.vertex.length)'));
      await read('setStage(2); $("representation-audit").open=true; true');
      await wait('Number($("representation-embedding").dataset.points)===state.data.vertex.length');
      assert(!loaded.some(url=>url.endsWith("representation-evaluator.js")));
      await read('$("method").value="V24R1"; $("method").dispatchEvent(new Event("change")); true');
      await wait('$("representation-audit-content").textContent.includes("Mean semantic confidence") && state.method==="V24R1"');
      await shot("v24-measured-representation");
      if(await read("Boolean(state.data.methods.V24G1)")){
        await read('$("method").value="V24G1"; $("method").dispatchEvent(new Event("change")); true');
        await wait('state.method==="V24G1" && state.data.representations.V24G1.membership.length===state.data.vertex.length');
        assert(await read('!state.data.graph && !state.data.graphDetails && state.data.methods.V24G1.values.every(x=>x===0)'));
      }
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only cluster loss")');
      await read('$("representation-color").value="Mixed levels"; $("representation-color").dispatchEvent(new Event("change")); true');
      await shot("v24-evaluator-mixed-levels");
      await read('flipReference(); true');
      await wait('!$("representation-audit-content").textContent.includes("Evaluator-only")');
      await read('loadCase("s1233","V24"); true');
      await wait('state.data.id==="s1233" && state.data.variant==="V24" && !state.loading');
      console.log("PASS V24 measured and reference layering, embeddings, cluster switching and no stale graph");
    }
    if (await read("Boolean(configurations.representationAudit?.V25)")) {
      assert(!loaded.some(url=>url.endsWith("routing-evaluator.js")));
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        await read(`loadCase("${id}","V25"); true`);
        await wait(`state.data.id==="${id}" && state.data.variant==="V25" && !state.loading`);
        assert(await read(`(() => {
          const d=state.data, r=d.representationAudit, n=d.vertex.length;
          return !state.reference && !d.graph && !d.graphDetails
            && d.xyz.length===3*n && d.vertex.every((v,i)=>v===i)
            && r.routingAudit.probability.length===4*n && r.routingAudit.conditional.length===3*n
            && r.routingAudit.lumbar.length===n
            && Object.entries(r.arms).every(([k,a])=>a.routing.length===n && a.region.length===n
               && a.context.length===n && a.admission.length===n
               && d.representations[k].membership.length===n
               && (k==="V25S0" || d.methods[k].values.every(x=>x===0)));
        })()`));
        routingCases.push(id);
      }
      assert.equal(routingCases.length,44);
      assert(!loaded.some(url=>url.endsWith("routing-evaluator.js")));
      await read('loadCase("s1372","V25"); true');
      await wait('state.data.id==="s1372" && !state.loading');
      await read('setStage(2); $("representation-audit").open=true; $("method").value="V25S3"; $("method").dispatchEvent(new Event("change")); true');
      await wait('$("representation-audit-content").textContent.includes("Conditional TP / SAP / SP") && state.method==="V25S3"');
      await read('$("representation-color").value="Context recovery"; $("representation-color").dispatchEvent(new Event("change")); true');
      await shot("v25-routing-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only cluster loss")');
      assert(loaded.some(url=>url.endsWith("routing-evaluator.js")));
      await shot("v25-routing-evaluator");
      await read('flipReference(); true');
      await wait('!$("representation-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V25 all 44 browser-loaded actor routes, probability inspection and separate evaluator load");
    }
    if (await read("Boolean(configurations.numberedRouting)")) {
      const variants=await read("configurations.numberedRouting");
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const variant of variants){
          await read(`loadCase("${id}","${variant}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${variant}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data, n=d.vertex.length, repr=d.representations["J-Long"];
            const ids=new Set(repr.membership);
            return !state.reference && !d.representationTruth && d.xyz.length===3*n
              && d.vertex.every((v,i)=>v===i) && repr.membership.length===n
              && d.methods.P2.values.length===n && d.representationAudit.recovered.length===n
              && d.graph.length===6*d.graphDetails.edges.length
              && d.graphDetails.edges.every(edge=>edge.every(i=>ids.has(i)))
              && d.graphDetails.probability.every(p=>p.length===9)
              && d.graphDetails.probability.length===d.graphDetails.edges.length;
          })()`));
        }
        numberedRoutingCases.push(id);
      }
      assert.equal(numberedRoutingCases.length,44);
      const beforeInspector=loaded.length;
      await read('loadCase("s1372","V25_1_D3"); true');
      await wait('state.data.id==="s1372" && state.data.variant==="V25_1_D3" && !state.loading');
      await read('setStage(3); $("representation-audit").open=true; $("show-graph").checked=true; drawCloud(); true');
      await wait('$("representation-audit-content").textContent.includes("Selected candidate")');
      assert(!loaded.slice(beforeInspector).some(url=>url.endsWith("-evaluation.js")));
      assert(await read('state.data.methods.P2.values.some(v=>v>0) && state.data.graph.length>0'));
      await shot("v25-1-numbering-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only lost strict instances")');
      assert(loaded.slice(beforeInspector).some(url=>url.endsWith("V25_1_D3-evaluation.js")));
      await read('$("representation-color").value="Lost strict support"; $("representation-color").dispatchEvent(new Event("change")); true');
      await shot("v25-1-instance-evaluator");
      await read('flipReference(); true');
      await wait('!$("representation-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V25.1 all 176 numbered variants, aligned actor graph, recovery and evaluator switching");
    }
    if (await read("Boolean(configurations.checkpointRouting)")) {
      const route=await read("configurations.checkpointRouting");
      const beforeChecks=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        await read(`loadCase("${id}","${route.default}"); true`);
        await wait(`state.data.id==="${id}" && state.data.variant==="${route.default}" && !state.loading`);
        assert(await read(`(() => {
          const d=state.data, n=d.vertex.length;
          return d.vertex.every((v,i)=>v===i) && d.xyz.length===3*n
            && d.methods.P2.values.length===n && d.representationAudit.recovered.length===n
            && d.graph.length===6*d.graphDetails.edges.length
            && d.graphDetails.probability.length===d.graphDetails.edges.length
            && d.graphDetails.probability.every(x=>x.length===9)
            && d.checkpointRoute.sha256.length===64;
        })()`));
        checkpointCases.push(id);
      }
      assert.equal(checkpointCases.length,44);
      await read(`loadCase("s1372","${route.chosen}"); true`);
      await wait(`state.data.id==="s1372" && state.data.variant==="${route.chosen}" && !state.loading`);
      const ids=await read('Array.from($("reconstruction").options).map(o=>o.value).filter(x=>x.startsWith("V26-"))');
      for(const k of ids){
        await read(`loadCase("s1372","${k}"); true`);
        await wait(`state.data.id==="s1372" && state.data.variant==="${k}" && !state.loading`);
        assert(await read('state.data.methods.P2.values.length===state.data.vertex.length && state.reference===null'));
      }
      await read(`loadCase("s1372","${route.chosen}"); true`);
      await wait(`state.data.id==="s1372" && state.data.variant==="${route.chosen}" && !state.loading`);
      await read('setStage(3); $("representation-audit").open=true; $("show-graph").checked=true; true');
      await wait('$("representation-audit-content").textContent.includes("Selected candidate")');
      assert(!loaded.slice(beforeChecks).some(url=>url.endsWith("-evaluation.js")));
      await shot("v26-numbered-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only actual / candidate oracle")');
      assert(loaded.slice(beforeChecks).some(url=>/V26-.*-evaluation\.js$/.test(url)));
      await shot("v26-reference");
      await read('flipReference(); true');
      await wait('!$("representation-audit-content").textContent.includes("Evaluator-only")');
      console.log("PASS V26 checkpoint and route switching, measured indexing, actor graph and separate 44-case review");
    }
    if (await read("Boolean(configurations.jointRouting)")) {
      const joint=await read("configurations.jointRouting");
      const start=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const mode of joint.modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data, n=d.vertex.length;
            const membership=d.representations["J-Long"].membership;
            const ids=new Set(membership);
            return !state.reference && d.vertex.every((v,i)=>v===i) && d.xyz.length===3*n
              && membership.length===n && d.graphDetails.edges.every(e=>e.every(i=>ids.has(i)))
              && d.methods.P2.values.length===n && d.methods.V27RawTop.values.length===n
              && d.graph.length===6*d.graphDetails.edges.length && Boolean(d.jointAudit);
          })()`));
        }
        jointCases.push(id);
      }
      assert.equal(jointCases.length,44);
      await read(`loadCase("s1372","${joint.default}"); true`);
      await wait(`state.data.id==="s1372" && state.data.variant==="${joint.default}" && !state.loading`);
      await read('setStage(3); $("representation-audit").open=true; $("show-graph").checked=true; drawCloud(); true');
      await wait('$("representation-audit-content").textContent.includes("S2 top before P2")');
      assert(!loaded.slice(start).some(url=>url.endsWith("-evaluation.js")));
      await shot("v27-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only actual / candidate oracle")');
      assert(loaded.slice(start).some(url=>/V27-.*-evaluation\.js$/.test(url)));
      await shot("v27-evaluator");
      console.log("PASS V27 all 176 actor graph views, original vertex indices, S2/P2 views and separate evaluator request");
    }
    if(await read("Boolean(configurations.decisionRouting)")){
      const audit=await read("configurations.decisionRouting");
      const start=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const mode of audit.modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data, repr=d.representations["J-Long"], t=d.decisionAudit;
            return !state.reference && !d.representationTruth && d.vertex.every((v,i)=>v===i) &&
              d.xyz.length===3*d.vertex.length && repr.membership.length===d.vertex.length &&
              d.graph.length===6*d.graphDetails.edges.length && d.methods.P2.values.length===d.vertex.length &&
              t.candidates[t.selected] && t.candidates[t.top] && (t.view!=="D1" || t.guard);
          })()`));
        }
        decisionCases.push(id);
      }
      assert.equal(decisionCases.length,44);
      await read(`loadCase("s1391","${audit.default}"); true`);
      await wait(`state.data.id==="s1391" && state.data.variant==="${audit.default}" && !state.loading`);
      await read('setStage(3); $("representation-audit").open=true; $("show-graph").checked=true; drawCloud(); true');
      await wait('$("representation-audit-content").textContent.includes("D1 decision")');
      await read(`previewDecisionCandidate(Object.keys(state.data.decisionAudit.candidates).find(x=>Number(x)!==state.data.decisionAudit.selected)); true`);
      await wait('state.method==="V28Preview" && $("representation-audit-content").textContent.includes("Absolute anchor improvement")');
      assert(await read(`(() => {
        const d=state.data, m=d.decisionAudit.candidates[d.previewId].levels;
        return d.methods.V28Preview.values.every((v,i)=>v===(m[d.representations["J-Long"].membership[i]]??0));
      })()`));
      assert(!loaded.slice(start).some(url=>url.endsWith("-evaluation.js")));
      await shot("v28-actor-conditions");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Evaluator-only candidate correct")');
      assert(loaded.slice(start).some(url=>/V28-.*-evaluation\.js$/.test(url)));
      await shot("v28-evaluator");
      console.log("PASS V28 all 308 actor views, candidate-specific P2 trace and preview, separate evaluator fetch");
    }
    if(await read("Boolean(configurations.jointIdentityRouting)")){
      const audit=await read("configurations.jointIdentityRouting");
      const initial=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const mode of audit.modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data,n=d.vertex.length,j=d.jointIdentity;
            return !state.reference && !d.jointIdentityTruth && d.vertex.every((v,i)=>v===i) &&
              d.xyz.length===3*n && j.superpoint.length===n && j.probability.length===4*n &&
              j.uncertainty.length===n && j.frame.right.length===j.frame.points.length &&
              configurations.jointIdentityRouting.methods.every(k=>{
                const m=d.methods[k], r=d.representations[m.representation];
                return m.values.length===n && m.side.length===n && r.membership.length===n &&
                  d.representationAudit.arms[k].registration.every(t=>t.slots.length===25);
              });
          })()`));
        }
        jointIdentityCases.push(id);
      }
      assert.equal(jointIdentityCases.length,44);
      assert(!loaded.slice(initial).some(url=>/V29-.*-evaluation\.js$/.test(url)));
      await read(`loadCase("s1391","${audit.default}"); true`);
      await wait(`state.data.id==="s1391" && state.data.variant==="${audit.default}" && !state.loading`);
      await read('setStage(3); $("method").value="V29A4"; $("method").dispatchEvent(new Event("change")); $("representation-audit").open=true; $("show-graph").checked=true; drawCloud(); true');
      await wait('$("representation-audit-content").textContent.includes("Matched / missing template slots")');
      await shot("v29-actor-template");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Fixed lumbar joint identity")');
      assert(loaded.slice(initial).some(url=>/V29-.*-evaluation\.js$/.test(url)));
      await read('$("representation-color").value="Fixed joint errors"; $("representation-color").dispatchEvent(new Event("change")); true');
      await shot("v29-evaluator-template");
      console.log("PASS V29 all 88 reconstruction views, six joint-identity maps per view, measured alignment and separate fixed-domain evaluator overlay");
    }
    if(await read("Boolean(configurations.sideRecoveryRouting)")){
      const audit=await read("configurations.sideRecoveryRouting");
      const initial=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const mode of audit.modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data,n=d.vertex.length,j=d.jointIdentity.sideRecovery, base=d.methods.P2;
            return !state.reference && !d.jointIdentityTruth && !d.perfectSideGraph && !j.graphs.G1 &&
              d.vertex.every((v,i)=>v===i) && d.xyz.length===3*n &&
              configurations.sideRecoveryRouting.methods.every(k=>{
                const m=d.methods[k],repr=d.representations[m.representation];
                return m.values.length===n && m.side.length===n && j.restored[k].length===n &&
                  repr.membership.length===n && base.values.every((x,i)=>m.values[i]===x) &&
                  (k==="P2" || d.methods.V30S0.side.every((x,i)=>x<0||m.side[i]===x));
              }) && Object.values(j.graphs).every(g=>g.segments.length===6*g.edges.length);
          })()`));
        }
        sideRecoveryCases.push(id);
      }
      assert.equal(sideRecoveryCases.length,44);
      assert(!loaded.slice(initial).some(url=>/V30-.*-evaluation\.js$/.test(url)));
      await read(`loadCase("s1364","${audit.default}"); true`);
      await wait(`state.data.id==="s1364" && state.data.variant==="${audit.default}" && !state.loading`);
      await read('setStage(3); $("method").value="V30S1"; $("method").dispatchEvent(new Event("change")); $("representation-audit").open=true; $("show-graph").checked=true; drawCloud(); true');
      await wait('$("representation-audit-content").textContent.includes("Restored side points") && $("evidence-graph").options.length===3');
      await read('$("representation-color").value="Restored side points"; $("representation-color").dispatchEvent(new Event("change")); $("evidence-graph").value="G3"; $("evidence-graph").dispatchEvent(new Event("change")); true');
      await shot("v30-actor-recovery");
      await read('flipReference(); true');
      await wait('$("evidence-graph").options.length===4 && $("representation-audit-content").textContent.includes("Fixed lumbar joint identity")');
      assert(loaded.slice(initial).some(url=>/V30-.*-evaluation\.js$/.test(url)));
      await shot("v30-evaluator");
      console.log("PASS V30 all 132 reconstruction views, unchanged numbering, fill-only side, graph switches and separate reference");
    }
    if(await read("Boolean(configurations.observationRouting)")){
      const initial=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        const modes=await read(`configurations.cases["${id}"].filter(k=>k.startsWith("V31-"))`);
        assert(modes.includes("V31-A2")&&modes.includes("V31-Trained")&&modes.includes("V31-Official"));
        for(const mode of modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data,n=d.vertex.length,j=d.jointIdentity,o=j.observation;
            return !state.reference && !d.jointIdentityTruth && d.vertex.every((v,i)=>v===i) &&
              d.xyz.length===3*n && Object.values(d.methods).every(m=>m.values.length===n&&m.side.length===n) &&
              (d.variant==="V31-Official" ? !o : o.ptr.length===n+1&&o.ptr[n]===o.frames.length &&
                o.repeats.every((v,i)=>o.ptr[i+1]-o.ptr[i]===v)&&o.lanes.length===n&&o.rms.length===n);
          })()`));
        }
        observationCases.push(id);
      }
      assert.equal(observationCases.length,44);
      assert(!loaded.slice(initial).some(url=>/V31-.*-evaluation\.js$/.test(url)));
      await read('loadCase("s1391","V31-A2"); true');
      await wait('state.data.id==="s1391" && state.data.variant==="V31-A2" && !state.loading');
      await read('setStage(3); $("method").value="V31Fill"; $("method").dispatchEvent(new Event("change")); $("representation-audit").open=true; true');
      await wait('$("representation-audit-content").textContent.includes("Registered echo hits")');
      await shot("v31-registered-observations");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Fixed lumbar joint identity")');
      assert(loaded.slice(initial).some(url=>/V31-A2-evaluation\.js$/.test(url)));
      await shot("v31-evaluator");
      console.log("PASS V31 on all 44 cases, registered echo support and separate evaluator loading");
    }
    if(await read("Boolean(configurations.v32Routing)")){
      const audit=await read("configurations.v32Routing");
      const initial=loaded.length;
      for(const id of await read("Object.keys(configurations.cases).sort()")){
        for(const mode of audit.modes){
          await read(`loadCase("${id}","${mode}"); true`);
          await wait(`state.data.id==="${id}" && state.data.variant==="${mode}" && !state.loading`);
          assert(await read(`(() => {
            const d=state.data,n=d.vertex.length,j=d.jointIdentity;
            return !state.reference && !d.jointIdentityTruth && state.method==="V32Emit" &&
              d.vertex.every((v,i)=>v===i) && d.xyz.length===3*n &&
              Object.entries(d.methods).every(([k,m])=>m.values.length===n && m.side.length===n &&
                d.representations[m.representation].membership.length===n &&
                j.sideRecovery.restored[k].length===n && d.representationAudit.arms[k].repairEvidence);
          })()`));
        }
        operation95Cases.push(id);
      }
      assert.equal(operation95Cases.length,44);
      assert(!loaded.slice(initial).some(url=>/V32-.*-evaluation\.js$/.test(url)));
      await read('loadCase("s1372","V32-Repair"); true');
      await wait('state.data.id==="s1372" && state.data.variant==="V32-Repair" && !state.loading');
      await read('setStage(3); $("representation-audit").open=true; true');
      await wait('$("representation-audit-content").textContent.includes("Readmitted measured vertices")');
      await shot("v32-actor");
      await read('flipReference(); true');
      await wait('$("representation-audit-content").textContent.includes("Fixed lumbar joint identity")');
      assert(loaded.slice(initial).some(url=>/V32-Repair-evaluation\.js$/.test(url)));
      await shot("v32-evaluator");
      console.log("PASS V32 132 whole-map views on all 44 anatomies and separate reference loading");
    }
    await verifyV33();
    console.log("PASS reconstruction comparison modes, separate evaluation layers and per-cloud vertex alignment");
  }
  assert.equal(errors.length,0,JSON.stringify(errors));
  fs.writeFileSync(path.join(evidence,"browser-audit.json"),JSON.stringify({
    previous,previousImageHeight:contentHeight,cases:rows,mobile,paused,routingCases,numberedRoutingCases,checkpointCases,jointCases,decisionCases,jointIdentityCases,sideRecoveryCases,observationCases,operation95Cases},null,2)+"\n");
  console.log("PASS five recorded cases, native atlas pixel equality, physical ticks, top/middle/bottom echo-overlay grid,"
    +" 44-case catalog, desktop DPR 1, mobile DPR 2, playback, scrub, mode and case switches.");
}

const timer=setTimeout(() => {
  console.error("Browser smoke test timed out");
  chrome.kill();
  process.exit(1);
}, requiredVariants.some(k=>k.startsWith("V32-")) ? 860000 : requiredVariants.some(k=>k.startsWith("V31-")) ? 730000 : requiredVariants.some(k=>k.startsWith("V30-")) ? 600000 : requiredVariants.some(k=>k.startsWith("V28-")||k.startsWith("V29-")) ? 440000 : requiredVariants.some(k=>k.startsWith("V27-")) ? 360000 : requiredVariants.some(k=>k.startsWith("V25_1_")||k.startsWith("V26-")) ? 240000 : requiredVariants.includes("V25") ? 150000 : 75000);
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
