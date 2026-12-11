import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";

const viewer = path.resolve(process.argv[2]);
const names = fs.readdirSync(path.join(viewer, "cases")).sort();
assert.equal(names.length,44);
await import(pathToFileURL(path.join(viewer,"fusion.js")).href);
const read = (v,Class) => {
  const bytes = Uint8Array.from(Buffer.from(v,"base64"));
  return new Class(bytes.buffer);
};
let total=0;
for(const id of names){
  const file=fs.readFileSync(path.join(viewer,"cases",id,"case.js"),"utf-8").trim();
  const d=JSON.parse(file.slice("window.SONO_CASE=".length,-1));
  const raw=read(d.rawXYZ,Float32Array), xyz=read(d.xyz,Float32Array);
  const f=new globalThis.SonoFusion(raw,read(d.rawVoxel,Uint32Array),read(d.rawScore,Float32Array),d.pointCount);
  const mid=d.frames[Math.floor(d.frames.length/2)].end;
  const midA=Array.from(f.seek(mid));
  const final=f.seek(d.rawCount);
  for(let j=0;j<final.length;j++){
    assert(final[j]>=0);
    for(let k=0;k<3;k++) assert.equal(raw[3*final[j]+k],xyz[3*j+k],id+": final representatives");
  }
  assert.deepEqual(Array.from(f.seek(mid)),midA,id+": backwards replay");
  assert(d.frames.every((row,i)=>i===0||d.frames[i-1].end===row.start),id+": frame slices");
  for(let i=0;i<d.frames.length;i+=d.perSheet) assert(fs.existsSync(path.join(viewer,"cases",id,"scan-"+Math.floor(i/d.perSheet)+".webp")));
  total+=d.frames.length;
}
assert.equal(total,37405);
console.log("Fusion, all 44 exact final clouds, reverse scrubbing and 37,405 frame slots verified.");

if (!process.argv[3]) process.exit(0);
const require=createRequire(path.join(process.argv[3],"package.json"));
const puppeteer=require("puppeteer-core"), chrome=require("@sparticuz/chromium");
const browser=await puppeteer.launch({executablePath:await chrome.executablePath(),
  args:chrome.args,headless:true,defaultViewport:{width:1440,height:1024}});
try{
  const page=await browser.newPage();
  const errors=[];
  page.on("pageerror",e=>errors.push(e.message));
  page.on("requestfailed",r=>errors.push(r.url()+" "+r.failure()?.errorText));
  const url=process.argv[4]??pathToFileURL(path.join(viewer,"index.html")).href;
  await page.goto(url+"#s1391");
  await page.waitForSelector("#ultrasound[data-frame]");
  assert.equal(await page.$eval("#case-id",x=>x.textContent),"s1391");
  const tiles=(await page.$$(".case-row")).length;
  assert.equal(tiles,44);
  const labels=()=>page.$$eval(".cluster-tag:not([hidden])",els=>els.map(e=>[Number(e.dataset.cluster),e.dataset.level,e.textContent]));
  const expected=(id,method,onlyNumbered)=>{
    const f=fs.readFileSync(path.join(viewer,"cases",id,"case.js"),"utf-8").trim();
    const d=JSON.parse(f.slice("window.SONO_CASE=".length,-1));
    const m=d.methods[method], clusterIDs=read(d.representations[m.representation].membership,Int32Array);
    const values=read(m.values,Uint8Array), parts=read(d.representations[m.representation].semantic,Uint8Array);
    const partNames=["TP","SAP","SP","Sacrum","Other"], levelsByCluster=new Map();
    for(const [i,c] of clusterIDs.entries()){
      if(c>=0) levelsByCluster.set(c,[values[i],parts[i]]);
    }
    return [...levelsByCluster].filter(([, [l]])=>!onlyNumbered||l>0).sort(([a],[b])=>a-b)
      .map(([c,[l,p]])=>{
        const level=l ? "L"+l : "Unassigned";
        return [c,level,partNames[p]+" · "+level];
      });
  };
  assert.equal(await page.$eval("html",x=>x.lang),"en");
  assert.equal(await page.$eval("#cloud-title",x=>x.textContent),"Vertebral numbering");
  assert.deepEqual(await labels(),expected("s1391","A1",true));
  await page.select("#method","C1");
  assert.deepEqual(await labels(),expected("s1391","C1",true));
  assert.deepEqual((await labels()).filter(([,l])=>l==="L4"),[
    [3,"L4","TP · L4"],[12,"L4","SAP · L4"],[21,"L4","SP · L4"]
  ]);
  assert.match(await page.$eval('.cluster-tag[data-cluster="12"]',e=>e.title),/Superior articular process/);
  await page.click("#cluster-summary");
  assert.deepEqual(await page.$$eval(".cluster-row",rows=>rows.map(r=>[Number(r.dataset.cluster),r.dataset.level,r.firstChild.textContent])),
      expected("s1391","C1",false));
  const unassigned='.cluster-row[data-level="Unassigned"]';
  await page.click(unassigned);
  assert.equal(await page.$eval(unassigned,r=>r.getAttribute("aria-pressed")),"true");
  assert.equal((await labels()).filter(([,l])=>l==="Unassigned").length,1);
  await page.click(unassigned);
  await page.click("#cluster-summary");
  const beforeRotate=await page.$eval("#cloud",e=>e.toDataURL());
  const bounds=await page.$eval("#cloud",e=>{const b=e.getBoundingClientRect();return {x:b.x+b.width/2,y:b.y+b.height/2};});
  await page.mouse.move(bounds.x,bounds.y);
  await page.mouse.down();
  await page.mouse.move(bounds.x+38,bounds.y+23,{steps:4});
  await page.mouse.up();
  assert(await page.$eval("#cloud",e=>e.toDataURL())!==beforeRotate,"Rotation should redraw cluster points and leader lines");
  assert.deepEqual(await labels(),expected("s1391","C1",true));
  await page.click("#reset");
  await page.click("#show-levels");
  assert.deepEqual(await labels(),[]);
  await page.click("#show-levels");
  assert.deepEqual(await labels(),expected("s1391","C1",true));
  assert.match(await page.$eval("#stats",x=>x.textContent),/884\s*\/\s*885/);
  await page.click("#reference");
  await page.waitForSelector("#reference[aria-pressed=true]");
  assert.deepEqual(await labels(),expected("s1391","C1",true));
  await page.click("#reference");
  await page.click("#stages button:nth-child(1)");
  await page.waitForSelector("#ultrasound[data-frame='0']");
  assert.deepEqual(await labels(),[]);
  assert(await page.$eval(".image-panel",e=>e.getBoundingClientRect().x)<await page.$eval(".cloud-panel",e=>e.getBoundingClientRect().x));
  await page.$eval("#timeline",r=>{r.value=Math.floor(Number(r.max)/2);r.dispatchEvent(new Event("input"));});
  await page.waitForSelector("#stages button:nth-child(1)[aria-pressed=true]");
  assert(await page.$eval("#cloud",x=>Number(x.dataset.pointCount))>100);
  await page.click("#stages button:nth-child(3)");
  assert.match(await page.$eval("#model-tag",x=>x.textContent),/clusters/);
  await page.click("#stages button:nth-child(4)");
  await page.screenshot({path:path.join(viewer,"../preview-web.png")});
  await page.goto(url+"#s1233");
  await page.waitForFunction(()=>document.querySelector("#case-id").textContent==="s1233");
  await page.waitForFunction(()=>document.querySelector("#ultrasound").dataset.frame===document.querySelector("#timeline").max);
  await page.select("#method","M0");
  assert.deepEqual(await labels(),expected("s1233","M0",true));
  assert.match(await page.$eval("#stats",x=>x.textContent),/844\s*\//);
  await page.click("#play");
  await page.waitForFunction(()=>Number(document.querySelector("#timeline").value)>2);
  await page.click("#play");
  assert.match(await page.$eval("#usd-link",x=>x.href),/isaac-sim\/s1233\.usd$/);
  assert.deepEqual(errors,[]);
  console.log("Chromium verifies cluster-level assignments from the archived memberships, separate labels for clusters on the same level, unassigned cluster inspection, camera tracking, stage visibility, playback and method switching.");
} finally { await browser.close(); }
