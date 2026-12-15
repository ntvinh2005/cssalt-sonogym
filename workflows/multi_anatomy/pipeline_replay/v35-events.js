"use strict";
(() => {
  const catalog=window.SONO_V35_INDEX;
  const get=id=>document.querySelector("#v35-"+id);
  const dialog=get("events"), cases=get("case"), mode=get("domain"), slider=get("frame");
  const ref=get("reference");
  let bank=null, truth=null, nonce=0;
  const classes=["Sacrum","Gap","Vertebral bone"];
  const ordinal=["Unresolved","L5–S1","L4–L5","L3–L4","L2–L3","L1–L2"];
  const domain={direct:"Virtual direct-pose",sweep:"Executed robot sweep"};
  function script(url,key,callback){
    if(!url)return;
    const a=document.createElement("script");
    a.src=url;
    a.onload=()=>{callback(window[key]);a.remove();};
    document.head.append(a);
  }
  const options=(node,items)=>node.replaceChildren(...items.map(([key,title])=>new Option(title,key)));
  function path(frames,current){
    const canvas=get("path"), ctx=canvas.getContext("2d");
    ctx.clearRect(0,0,450,160);
    const x=frames.map(p=>-p.pose[0]),y=frames.map(p=>p.pose[1]);
    const minX=Math.min(...x),minY=Math.min(...y),dx=Math.max(1,Math.max(...x)-minX),dy=Math.max(6,Math.max(...y)-minY);
    const at=k=>[15+420*(x[k]-minX)/dx,130-108*(y[k]-minY)/dy];
    for(let j=0;j<frames.length;j++){
      if(j&&frames[j].lane===frames[j-1].lane&&Math.abs(x[j]-x[j-1])<=8){
        ctx.strokeStyle="#587b90";
        ctx.beginPath();ctx.moveTo(...at(j-1));ctx.lineTo(...at(j));ctx.stroke();
      }
      const [a,b]=at(j),t=frames[j].track;
      ctx.fillStyle=j===current?"white":t?.absolute_ordinal?"#66d4a9":t?"#f4bc75":"#739db2";
      ctx.fillRect(a-2,b-2,j===current?6:4,j===current?6:4);
    }
    ctx.fillStyle="#d6e5ed";ctx.fillText("Caudal",15,151);ctx.fillText("Cranial",392,151);
  }
  function draw(){
    if(!bank)return;
    const i=Number(slider.value), frame=bank.frames[i], t=frame.track;
    get("image").src=frame.image;
    get("index").value=(i+1)+" / "+bank.frames.length;
    get("pose").textContent="Probe-frame displacement "+frame.relative_translation.map(v=>v.toFixed(1)).join(", ")+
      " mm · relative rotation "+frame.relative_rotation_deg.toFixed(1)+"° · pass "+(frame.lane+1);
    get("event").textContent=frame.probability ?
      (classes[frame.event]||"Ambiguous event")+" · "+frame.probability.map((p,k)=>classes[k]+" "+(p*100).toFixed(1)+"%").join(" · ") :
      "No C4 prediction exported for this sequence";
    get("track").textContent=t ? "Track "+t.relative_track+" · "+
      ordinal[t.absolute_ordinal]+" · "+t.frames.length+" observations"+
      (!t.absolute_ordinal && t.ordinal_hypotheses.length?" · "+t.ordinal_hypotheses.map(k=>ordinal[k]).join(", "):"") :
      (bank.anchor?"No counted gap on this observation":"No supported sacral anchor");
    get("links").textContent=frame.links.length ? frame.links.map(z=>"Frame "+(z.frame+1)+
      " · same gap "+(100*z.association).toFixed(1)+"% · cranial adjacency "+(100*z.relation[1]).toFixed(1)+"%").join(" | ") : "";
    const evaluator=get("evaluator"), canvas=get("overlay");
    evaluator.hidden=!truth;
    canvas.hidden=!truth;
    const ctx=canvas.getContext("2d");ctx.clearRect(0,0,150,200);
    if(truth){
      const y=truth.events[i];
      evaluator.textContent="Evaluator event "+(classes[y]||"Unadjudicated")+
        (y===1?" · "+ordinal[truth.ordinal[i]]:"")+" · complete sequence "+(truth.complete?"yes":"no");
      ctx.strokeStyle="#f9c47c";
      for(const [row,col] of truth.traces[i].windows){
        ctx.beginPath();ctx.arc(col,row,4,0,Math.PI*2);ctx.stroke();
      }
    }
    path(bank.frames,i);
  }
  function evaluate(){
    truth=null;draw();
    if(!ref.checked)return;
    const current=nonce, actor=bank;
    script(catalog[cases.value][mode.value].evaluator,"SONO_V35_REFERENCE",data=>{
      if(nonce===current&&bank===actor&&ref.checked){truth=data;draw();}
    });
  }
  function load(){
    const id=++nonce;bank=null;truth=null;
    script(catalog[cases.value][mode.value].actor,"SONO_V35_SEQUENCE",data=>{
      if(nonce!==id)return;
      bank=data;slider.max=data.frames.length-1;slider.value=0;draw();evaluate();
    });
  }
  function choose(){
    options(mode,Object.keys(catalog[cases.value]).map(k=>[k,domain[k]]));load();
  }
  get("open").addEventListener("click",()=>{
    const current=location.hash.replace(/^#/,"");
    if(catalog[current]){cases.value=current;choose();}
    dialog.showModal();
  });
  get("map").addEventListener("click",async ()=>{
    dialog.close();
    await loadCase(cases.value,"V35-Repair");
    const select=document.querySelector("#method"), selected="V35-"+mode.value+"-safeguarded";
    if([...select.options].some(o=>o.value===selected)){
      select.value=selected;select.dispatchEvent(new Event("change"));
    }
  });
  for(const [e,name,fn] of [[cases,"change",choose],[mode,"change",load],[slider,"input",draw],[ref,"change",evaluate]]){
    e.addEventListener(name,fn);
  }
  options(cases,Object.keys(catalog).sort().map(k=>[k,k]));
  if(cases.options.length)choose();else get("open").hidden=true;
})();
