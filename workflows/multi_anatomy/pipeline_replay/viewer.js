"use strict";

const $ = id => document.getElementById(id);
const catalog = window.SONO_INDEX;
const configurations = window.SONO_CONFIGS;
const methodLabels = {...catalog.methods,...configurations?.methods};
const fmt = new Intl.NumberFormat("en-US");
const levels = ["#54677b","#60dad0","#7fa8ff","#ba92ec","#ffbf69","#ff816a"];
const partNames = ["TP","SAP","SP","Sacrum","Other"];
const fullPartNames = ["Transverse process","Superior articular process","Spinous process","Sacrum","Other"];
const semantics = ["#59c7b9","#82a8e3","#e49279","#f1c579","#485970"];
const groups = ["#5ddeba","#7ba7ff","#feb766","#ad8ae7","#e98793","#89d572","#76d6e5","#dd9bc8","#d1d871","#fd9973","#b2a2f0","#a0b9d5"];
const cohorts = {D28:"D28",calibration:"Calibration",retrospective:"Retrospective"};
const names = ["Scan","Reconstruct","Cluster","Number"];
const stageTitles = ["Scan points in 3D","Fused point cloud","Anatomical clusters","Vertebral numbering"];
const notes = [
  "B-mode shows the current frame. The 3D view shows the recorded probe path, image plane, and Model A points.",
  "Each 1.5 mm voxel retains one representative measured point from the frames played so far.",
  "Colors show the clusters from the complete scan. The sacrum and unclustered points have separate colors.",
  "Each cluster label shows its anatomical structure and predicted lumbar level. Open Cluster assignments to inspect every cluster, including unassigned clusters."
];
const state = {data:null, stage:3, frame:0, method:"A1", group:"all", camera:{yaw:-.30, pitch:.19, zoom:1}, reference:null, selectedCluster:null,
               playing:false, stageEnd:0, animation:0, load:0, lastTime:0, buffers:new Map()};

const number = n => fmt.format(n);
const percent = (n,d) => d ? (100*n/d).toLocaleString("en-US",{maximumFractionDigits:1})+"%" : "—";
const button = (label, click) => Object.assign(document.createElement("button"),{textContent:label,onclick:click});
const typed = (data, Class) => new Class(Uint8Array.from(atob(data), c => c.charCodeAt(0)).buffer);
const message = content => { $("notice").textContent=content; $("notice").hidden=!content; };

function fileScript(file, key) {
  return new Promise((resolve,reject) => {
    const script=document.createElement("script");
    script.src=file;
    script.onload=()=>{const value=window[key]; delete window[key]; script.remove(); resolve(value);};
    script.onerror=()=>{script.remove(); reject(new Error(file));};
    document.head.append(script);
  });
}

function catalogList() {
  const term=$("search").value.toLowerCase().trim();
  const rows=catalog.cases.filter(v=>(state.group==="all"||v.cohort===state.group)&&v.id.includes(term));
  $("case-count").textContent=number(rows.length);
  $("case-list").replaceChildren(...rows.map(row=>{
    const b=button(row.id,()=>loadCase(row.id));
    b.className="case-row";
    b.setAttribute("aria-current",row.id===state.data?.id);
    const method=row.methods.A1;
    const t=document.createElement("small");
    t.textContent=percent(method.correct,method.qualified);
    t.title="J-Long + V14.1 A1";
    b.append(t);
    return b;
  }));
  for(const b of $("filter").children) b.setAttribute("aria-pressed",b.dataset.cohort===state.group);
}

async function loadCase(id,variant) {
  const choices=configurations?.cases[id];
  const preferred=variant ?? state.data?.variant;
  const selected=choices?.includes(preferred) ? preferred : choices?.[0];
  const preserveFrame=state.data?.id===id;
  if (state.loading || (preserveFrame && state.data?.variant===selected)) return;
  const previousFrame=state.frame, previousStage=state.stage;
  stop();
  state.loading=true;
  const sequence=++state.load;
  message("Loading case "+id+"…");
  try {
    const payloadVariant=configurations?.routes?.[id]?.[selected] ?? selected;
    const entry="cases/"+id+(payloadVariant ? "/"+payloadVariant : "/case");
    const data=await fileScript(entry+".js","SONO_CASE");
    if(data.id!==id || data.variant!==payloadVariant) throw new Error("Unexpected replay dataset");
    data.payloadVariant=payloadVariant;
    data.variant=selected;
    if (configurations?.factor?.[selected]) {
      data.factorActor=await fileScript("cases/"+id+"/factor-actor.js","SONO_FACTOR_ACTOR");
      if(data.factorActor.case!==id) throw new Error("Unexpected factor dataset");
      data.methods.F5=data.factorActor.method;
    }
    if (configurations?.assignment?.[selected]) {
      data.assignmentActor=await fileScript("cases/"+id+"/assignment-actor.js","SONO_ASSIGNMENT_ACTOR");
      if(data.assignmentActor.case!==id) throw new Error("Unexpected assignment dataset");
      data.methods.S6=data.assignmentActor.method;
    }
    if (configurations?.landmark?.[selected]) {
      data.landmarkActor=await fileScript("cases/"+id+"/landmark-actor.js","SONO_LANDMARK_ACTOR");
      if(data.landmarkActor.case!==id) throw new Error("Unexpected landmark dataset");
      data.methods.E5=data.landmarkActor.method;
    }
    if (configurations?.propagation?.[selected]) {
      data.propagationActor=await fileScript("cases/"+id+"/propagation-actor.js","SONO_PROPAGATION_ACTOR");
      if(data.propagationActor.case!==id) throw new Error("Unexpected propagation dataset");
      data.landmarkActor=data.propagationActor.landmark;
      Object.assign(data.methods,data.propagationActor.methods);
    }
    if (configurations?.correspondence?.[selected]) {
      data.correspondenceActor=await fileScript("cases/"+id+"/correspondence-actor.js","SONO_CORRESPONDENCE_ACTOR");
      if(data.correspondenceActor.case!==id) throw new Error("Unexpected landmark correspondence dataset");
      Object.assign(data.methods,data.correspondenceActor.methods);
    }
    if(configurations?.representationAudit?.[selected]){
      const sheet=configurations.representationAudit[selected]==="routing" ? "routing" : "representation";
      data.representationSheet=sheet;
      data.representationAudit=await fileScript("cases/"+id+"/"+sheet+"-actor.js","SONO_REPRESENTATION_ACTOR");
      const routing=data.representationAudit.routingAudit;
      if(routing){
        for(const key of ["probability","lumbar","conditional"]) routing[key]=typed(routing[key],Float32Array);
        for(const arm of Object.values(data.representationAudit.arms))
          for(const key of ["routing","region","context","admission"]) arm[key]=typed(arm[key],Uint8Array);
      }
      if(data.representationAudit.case!==id) throw new Error("Unexpected representation dataset");
      data.methods=data.representationAudit.methods;
      data.representations=data.representationAudit.representations;
      data.graph=null;
      data.graphDetails=null;
    }
    if(data.representationAudit?.numbering){
      if(data.representationAudit.case!==id) throw new Error("Unexpected numbered routing dataset");
      data.representationAudit.recovered=typed(data.representationAudit.recovered,Uint8Array);
    }
    if(data.jointIdentity){
      const j=data.jointIdentity;
      for(const key of ["probability","distance","uncertainty"]) j[key]=typed(j[key],Float32Array);
      j.alternatives=typed(j.alternatives,Uint8Array);
      j.superpoint=typed(j.superpoint,Int32Array);
      if(j.observation){
        const o=j.observation;
        for(const key of ["repeats","ptr","frames"]) o[key]=typed(o[key],Uint32Array);
        o.lanes=typed(o.lanes,Uint16Array);
        for(const key of ["diversity","rms"]) o[key]=typed(o[key],Float32Array);
      }
      if(j.sideRecovery){
        for(const k of Object.keys(j.sideRecovery.restored))
          j.sideRecovery.restored[k]=typed(j.sideRecovery.restored[k],Uint8Array);
        for(const g of Object.values(j.sideRecovery.graphs)) g.segments=typed(g.segments,Float32Array);
      }
    }
    if (data.graph) data.graph=typed(data.graph,Float32Array);
    data.referenceFile=selected ? entry+"-evaluation.js" : "cases/"+id+"/evaluation.js";
    Object.assign(data,{xyz:typed(data.xyz,Float32Array),vertex:typed(data.vertex,Uint32Array),
                        rawXYZ:typed(data.rawXYZ,Float32Array),rawRow:typed(data.rawRow,Uint16Array),
                        rawCol:typed(data.rawCol,Uint16Array),rawScore:typed(data.rawScore,Float32Array),
                        rawVoxel:typed(data.rawVoxel,Uint32Array)});
    for(const item of Object.values(data.representations)){
      item.membership=typed(item.membership,Int32Array);
      item.semantic=typed(item.semantic,Uint8Array);
      item.clusters=new Set(item.membership).size - Number(item.membership.includes(-1));
    }
    for(const item of Object.values(data.methods)){
      item.values=typed(item.values,Uint8Array);
      if(data.jointIdentity) item.side=typed(item.side,Int8Array);
    const representation=data.representations[item.representation];
      item.clusters=clusterAssignments(data.xyz,item.values,representation.membership,representation.semantic);
    }
    data.fusion = new SonoFusion(data.rawXYZ,data.rawVoxel,data.rawScore,data.pointCount);
    data.middle=[0,0,0];
    const lo=[Infinity,Infinity,Infinity], hi=[-Infinity,-Infinity,-Infinity];
    for(let i=0;i<data.xyz.length;i++){
      const j=i%3;
      lo[j]=Math.min(lo[j],data.xyz[i]);
      hi[j]=Math.max(hi[j],data.xyz[i]);
    }
    data.middle=lo.map((v,j)=>(v+hi[j])/2);
    data.span=Math.max(...hi.map((v,j)=>v-lo[j]));
    if(sequence!==state.load) return;
    state.data=data;
    state.frame=preserveFrame ? Math.min(previousFrame,data.frames.length-1) : data.frames.length-1;
    state.stage=preserveFrame ? previousStage : 3;
    state.reference=null;
    state.buffers=new Map();
    if(data.representationAudit && !data.representationAudit.numbering && state.stage===3) state.stage=2;
    state.method=data.methods[data.defaultMethod] ? data.defaultMethod : data.representationAudit?.numbering ? "P2" : data.representationAudit ? (data.representationSheet==="routing" ? "V25S0" : "V24R2") : data.correspondenceActor ? "V23T5" : data.propagationActor ? "V22P6" : data.methods.E5 ? "E5" : data.methods.S6 ? "S6" : data.methods.F5 ? "F5" : (data.methods.P2 ? "P2" : "A1");
    state.selectedCluster=null;
    $("method").replaceChildren(...Object.keys(methodLabels).filter(k=>data.methods[k]).map(k=>{
      return Object.assign(document.createElement("option"),{value:k,textContent:methodLabels[k][0]});
    }));
    $("method").value=state.method;
    $("reconstruction-label").hidden=!choices;
    $("reconstruction").replaceChildren(...(choices || []).map(a=>new Option(configurations.labels[a],a)));
    $("reconstruction").value=selected ?? "";
    $("graph-toggle").hidden=!data.graph?.length;
    $("additive-toggle").hidden=data.additionsFrom==null;
    $("timeline").max=data.frames.length-1;
    $("case-id").textContent=id;
    $("usd-link").href="isaac-sim/"+id+".usd";
    $("cohort").textContent=cohorts[data.cohort]+" · "+number(data.frames.length)+" frames · "+data.lanes.length+" scan lanes";
    $("lanes").replaceChildren(...data.lanes.map(l=>{
      const i=document.createElement("i");
      i.style.flexGrow=l.through-l.from+1;
      i.title="Lane "+l.lane;
      return i;
    }));
    window.history.replaceState(null,"","#"+id);
    catalogList();
    reset();
    message("");
    update(true);
    updateIdentityAudit();
    updateFactorAudit();
    updateRepresentationAudit();
  } catch(error) {
    message("Unable to load case "+id+". If you opened the offline viewer, extract the entire ZIP first.");
    console.error(error);
  } finally {
    state.loading=false;
  }
}

function setStage(stage, automatic=false) {
  if(!state.data) return;
  if(!automatic) stop();
  state.stage=stage;
  if(stage>=2) state.frame=state.data.frames.length-1;
  if(stage===0 && state.frame===state.data.frames.length-1 && !automatic) state.frame=0;
  update(true);
}

function seek(frame) {
  if(!state.data) return;
  stop();
  state.frame=Math.max(0,Math.min(state.data.frames.length-1,frame));
  if(state.stage>=2&&state.frame<state.data.frames.length-1) state.stage=1;
  update(true);
}

function flipReference() {
  if(!state.data) return;
  if(state.reference){
    state.reference=null;
    update(true);
    updateIdentityAudit();
    updateFactorAudit();
    updateRepresentationAudit();
    return;
  }
  const data=state.data;
  $("reference").disabled=true;
  fileScript(data.referenceFile,"SONO_EVALUATION").then(ref=>{
    if(state.data!==data) return;
    if(ref.id!==data.id || ref.variant!==data.payloadVariant) throw new Error("Unexpected reference dataset");
    state.reference=typed(ref.owner,Uint8Array);
    if(data.jointIdentity && ref.jointIdentity){
      data.jointIdentityTruth=ref.jointIdentity;
      if(ref.sideRecovery?.G1){
        data.perfectSideGraph=ref.sideRecovery.G1;
        data.perfectSideGraph.segments=typed(data.perfectSideGraph.segments,Float32Array);
      }
      for(const entry of Object.values(data.jointIdentityTruth)) entry.error=typed(entry.error,Uint8Array);
    }
    if(data.representationAudit?.numbering && ref.numberingAudit){
      const q=ref.numberingAudit;
      if(q.case!==data.id) throw new Error("Unexpected numbered routing evaluation");
      q.owner=state.reference;
      q.qualified=typed(q.qualified,Uint8Array);
      q.lostMask=typed(q.lostMask,Uint8Array);
      data.representationTruth=q;
    }
    if(data.decisionAudit && state.method==="V28Preview"){
      const q=data.representationTruth;
      q.arms.V28Preview={...q.arms.P2,actual:q.decisionUtility[data.previewId??data.decisionAudit.selected]};
    }
    setStage(data.representationAudit && !data.representationAudit.numbering ? 2 : 3);
    updateIdentityAudit();
    updateFactorAudit();
    updateRepresentationAudit();
  }).catch(e=>{message("Unable to load the reference comparison."); console.error(e);})
    .finally(()=>{$("reference").disabled=false;});
}

async function updateIdentityAudit() {
  const panel=$("identity-audit"), data=state.data;
  if (!panel || !data) return;
  panel.hidden=!configurations?.identity?.[data.variant];
  const content=$("identity-audit-content");
  content.replaceChildren();
  if (panel.hidden || !panel.open) return;
  const source=configurations.identity[data.variant];
  const add=(name,text) => {
    const label=document.createElement("dt");
    const value=document.createElement("dd");
    label.textContent=name;
    value.textContent=text;
    content.append(label,value);
  };
  try {
    const get=(key,suffix,global) => data[key] ??= fileScript("cases/"+data.id+"/absolute-"+suffix+".js",global);
    const card=await get("identityActor","actor","SONO_ABSOLUTE_ACTOR");
    if (state.data!==data || !panel.open) return;
    const r=card[source];
    const format=v=>v==null ? "Unavailable" : Number(v).toFixed(2);
    content.replaceChildren();
    add("V18 decision",r.reason);
    add("Selected candidate",r.selected+" · S2 "+format(r.selectedScore)+" · "+r.selectedReason);
    add("Inspected alternative",r.alternative==null ? "No matched alternative" :
        r.alternative+" · S2 "+format(r.alternativeScore)+" · "+r.alternativeReason);
    add("Relative grouping",r.alternative==null ? r.groups+" archived groups" :
        (r.exact ? "Identical assigned clusters" : "Matched on "+Math.round(100*r.shared)+"% of measured support"));
    add("Absolute translation",r.shift==null ? r.legal+" legal, "+r.admitted+" under measured anchor" :
        (r.shift>0 ? "+" : "")+r.shift+" levels · "+r.admitted+" shifts under measured anchor");
    add("Measured Sacrum",r.sacrum==null ? "Unavailable" : "Anchor "+format(r.sacrum)+" mm · alternate margin "+format(r.sacrumMargin));
    add("L5–S1 evidence",r.C1+" · "+r.lanes+" corroborating lane centers · alternate margin "+format(r.C1Margin));
    add("Combined verification margin",format(r.combinedMargin));
    if (state.reference) {
      const evaluator=await get("identityEvaluator","evaluator","SONO_ABSOLUTE_EVALUATOR");
      if (state.data!==data || !state.reference || !panel.open) return;
      add("Evaluator-only candidate oracle",evaluator[source].candidate+" · "+
          number(evaluator[source].correct)+"/"+number(evaluator[source].qualified)+" correct native points");
    }
  } catch (error) {
    if (state.data===data) add("Absolute identity evidence","Audit data unavailable");
    console.error(error);
  }
}

$("identity-audit")?.addEventListener("toggle",updateIdentityAudit);

async function updateFactorAudit() {
  const data=state.data, panel=$("factor-audit");
  if (!panel || !data) return;
  const r=data.factorActor;
  panel.hidden=!r;
  const content=$("factor-audit-content");
  content.replaceChildren();
  if (!r || !panel.open) return;
  $("factor-group").parentElement.hidden=Boolean(data.assignmentActor || data.propagationActor);
  for(const id of ["factor-node","factor-edge"]) $(id).parentElement.hidden=Boolean(data.landmarkActor);
  $("factor-candidate").parentElement.firstChild.textContent=data.correspondenceActor ? "Association " : "Candidate ";
  if(data.correspondenceActor) return updateCorrespondenceAudit(data,panel,content);
  if(data.propagationActor) return updatePropagationAudit(data,panel,content);
  if(data.landmarkActor) return updateLandmarkAudit(data,panel,content);
  if (data.assignmentActor) return updateAssignmentAudit(data,panel,content);
  function options(id, pairs, initial) {
    const select=$(id);
    const retained=select.dataset.case===data.id ? select.value : initial;
    select.dataset.case=data.id;
    select.replaceChildren(...pairs.map(([k,label])=>new Option(label,k)));
    if(pairs.some(([k])=>String(k)===String(retained))) select.value=retained;
    return select.value;
  }
  const candidates=new Map();
  for(const [key,id] of [["Original",r.original],["Minimum energy",r.decision.proposed],["Emitted",r.decision.selected]]){
    candidates.set(id,[candidates.get(id),key].filter(Boolean).join(" · "));
  }
  const id=options("factor-candidate",[...candidates].map(([k,v])=>[k,`${k} · ${v}`]),r.decision.selected);
  const terms=r.details[id], changes=r.changes[id];
  const nodeOptions=Object.entries(r.nodes).map(([k,n])=>[k,`${k} · ${n.track || partNames[n.part]}`]);
  const picked=state.selectedCluster;
  if(picked!=null && r.nodes[picked]) $("factor-node").value=String(picked);
  const n=r.nodes[options("factor-node",nodeOptions,picked)];
  const edgeIndex=options("factor-edge",r.edges.map((e,k)=>[k,e.nodes.join(" ↔ ")]),0);
  const e=r.edges[edgeIndex], edgeCost=terms.edge_costs[edgeIndex];
  const groupKey=options("factor-group",Object.keys(terms.group_detail).map(k=>[k,"L"+k]),"5");
  const group=terms.group_detail[groupKey];
  function add(key,value) {
    const name=document.createElement("dt"), text=document.createElement("dd");
    name.textContent=key;
    text.textContent=value;
    content.append(name,text);
  }
  const fmt=v=>v==null ? "Unavailable" : Number(v).toFixed(3);
  const vector=v=>v.map(x=>fmt(x)).join(", ");
  add("Decision",r.decision.reason);
  add("Original / proposed / emitted",[r.original,r.decision.proposed,r.decision.selected].join(" / "));
  add("Candidate energy",fmt(terms.F4));
  add("Node / edge / order / group / anchor",vector(["node","edge","order","group","anchor"].map(k=>terms[k])));
  add("Candidate changes",changes.changes.length+" clusters · ΔE "+fmt(changes.delta.F4)+
      " · shared assigned support ΔE "+fmt(changes.common_support_delta));
  add("Measured Sacrum",terms.anchor_detail.chosen.map(i=>i ?? "unavailable").join(" / "));
  if(n) {
    add("Node",partNames[n.part]+" · "+number(n.points)+" points · confidence "+fmt(n.confidence)+" · reliability "+fmt(n.reliability));
    add("Instance coherence","Median embedding distance "+fmt(n.dispersion)+" · "+n.fragments+" spatial regions");
    add("Center / extent (mm)",vector(n.center)+" / "+vector(n.extent));
    add("Observation support",n.frames+" frames · "+n.lanes+" lanes · "+n.viewCells+" pose cells");
    add("Acoustic evidence","Median normalized local contrast "+fmt(n.acoustic.contrast.quantiles_10_50_90?.[1]));
  }
  if(e) {
    const most=e.probabilities.indexOf(Math.max(...e.probabilities))-4;
    add("Relative offsets −4 … +4",vector(e.probabilities));
    add("Relationship evidence","Assigned "+(edgeCost.offset ?? "unresolved")+" · mode "+most+
        " · weight "+fmt(e.legacy_weight)+" · cost "+fmt(edgeCost.cost)+
        (edgeCost.offset!=null && edgeCost.offset!==most ? " · modal disagreement" : ""));
  }
  if(group) {
    add("Group support",Object.entries(group.members).map(([family,ids])=>family+" ["+ids.join(", ")+"]").join(" · "));
    add("Group residuals",Object.entries(group.residuals).map(([family,x])=>family+" "+fmt(x)).join(" · ") ||
        "Insufficient overlapping families");
    add("Group consistency cost",fmt(group.cost));
  }
  if(state.reference) try {
    data.factorEvaluator ??= fileScript("cases/"+data.id+"/factor-evaluator.js","SONO_FACTOR_EVALUATOR");
    const truth=await data.factorEvaluator;
    if(state.data!==data || !state.reference || !panel.open || $("factor-candidate").value!==id) return;
    if(truth.case!==data.id) throw new Error("Unexpected factor evaluation dataset");
    add("Evaluator-only candidate oracle",truth.best+" · "+number(truth.native)+"/"+number(truth.eligible));
    add("Fixed lumbar gain / damage",truth.gain+" / "+truth.damage);
  } catch(error) { console.error(error); }
}

async function updateAssignmentAudit(data,panel,content) {
  const r=data.assignmentActor;
  function options(id, entries, initial) {
    const select=$(id);
    const retained=select.dataset.case===data.id ? select.value : initial;
    select.dataset.case=data.id;
    select.replaceChildren(...entries.map(([k,label])=>new Option(label,k)));
    if(entries.some(([k])=>String(k)===String(retained))) select.value=retained;
    return select.value;
  }
  const choices=new Map();
  for(const [label,key] of Object.entries(r.choices))
    choices.set(key,[choices.get(key),label].filter(Boolean).join(" · "));
  const candidate=options("factor-candidate",[...choices].map(([k,v])=>[k,k+" · "+v]),r.choices.emitted);
  if(state.selectedCluster!=null && r.nodes[state.selectedCluster]) $("factor-node").value=String(state.selectedCluster);
  const node=options("factor-node",Object.entries(r.nodes).map(([k,v])=>[k,k+" · "+(v.track || partNames[v.part])]),state.selectedCluster);
  const profile=r.profiles[candidate][node], measured=r.nodes[node], change=r.comparisons[candidate];
  const evt=change?.changes[node];
  const edge=options("factor-edge",profile.neighbor_ids.map(j=>[j,node+" ↔ "+j]),profile.neighbor_ids[0]);
  const graphEdge=edge!=="" && data.factorActor.edges.find(e=>e.nodes.includes(Number(node)) && e.nodes.includes(Number(edge)));
  $("factor-group").parentElement.hidden=true;
  function add(k,v) {
    const a=document.createElement("dt"), b=document.createElement("dd");
    a.textContent=k;
    b.textContent=v;
    content.append(a,b);
  }
  const f=x=>x==null ? "Unavailable" : Number(x).toFixed(3);
  const list=values=>values.map(f).join(" · ");
  add("V20 decision",r.reason);
  add("Baseline / minimum energy / emitted",r.choices.original+" / "+r.choices["minimum energy"]+" / "+r.choices.emitted);
  add("Assignment-aware energy",f(r.scores[candidate].N1));
  if(change) {
    const support=change.support;
    add("Common assigned support",number(support.unchanged.points+support.reassigned.points)+" points");
    add("Added / reassigned / removed points",["added","reassigned","removed"].map(k=>number(support[k].points)).join(" / "));
    add("Matched-support advantage",f(change.matched.advantage));
    add("Replacement evidence under perturbation",f(change.risk.robust_mean)+" · "+change.risk.reason);
  }
  add("Node",partNames[measured.part]+" · "+number(measured.points)+" points");
  add("Structure reliability",f(r.quality[node].N1)+" · single attenuation of anatomical evidence");
  add("Evidence provenance","Archived measured XYZ, normalized B-mode contrast and registered probe poses");
  add("Retained / diagnostic descriptors","Geometry + acoustic + acquisition · semantic, embedding and pooled neural descriptors used in ablations");
  add("Shared information","Signed edges, group geometry and Sacrum use overlapping measured geometry");
  add("Assigned level",profile.assigned ? "L"+profile.assigned : "Unresolved");
  add("Counterfactual L1–L5",list(profile.q));
  add("Best / ambiguity",profile.margin<=.08 ? "Ambiguous · margin "+f(profile.margin) : "L"+profile.best+" · margin "+f(profile.margin));
  add("Unresolved / L1–L5 costs",list(profile.cost));
  add("Relative evidence",list(profile.edge));
  add("Vertebral group evidence",profile.group.map((x,i)=>profile.group_available[i] ? f(x) : "Unavailable").join(" · "));
  add("Absolute anchor evidence",r.sharedAnchors.length ? list(profile.anchor) : "Unavailable");
  if(graphEdge) add("Selected relationship probabilities",list(graphEdge.probabilities));
  if(evt) add("Changed node evidence",evt.kind+" · range "+f(evt.lower)+" to "+f(evt.upper));
  if(state.reference) try {
    data.assignmentEvaluator ??= fileScript("cases/"+data.id+"/assignment-evaluator.js","SONO_ASSIGNMENT_EVALUATOR");
    const truth=await data.assignmentEvaluator;
    if(state.data!==data || !state.reference || !panel.open || $("factor-candidate").value!==candidate) return;
    if(truth.case!==data.id) throw new Error("Unexpected assignment evaluation data");
    add("Evaluator-only candidate oracle",truth.oracle+" · "+number(truth.correct)+" correct native points");
    add("Fixed lumbar gain / damage",truth.cases[candidate].gained+" / "+truth.cases[candidate].damaged);
  } catch(error) { console.error(error); }
}

async function updateLandmarkAudit(data,panel,content) {
  const a=data.landmarkActor;
  const choices=new Map();
  for(const [name,key] of Object.entries(a.selected))
    choices.set(key,[choices.get(key),name].filter(Boolean).join(" · "));
  const selector=$("factor-candidate");
  const chosen=selector.dataset.case===data.id ? selector.value : String(a.selected.E5);
  selector.dataset.case=data.id;
  selector.replaceChildren(...Array.from(choices,([k,name])=>new Option(k+" · "+name,k)));
  if(choices.has(Number(chosen))) selector.value=chosen;
  function add(k,v) {
    const name=document.createElement("dt"), value=document.createElement("dd");
    name.textContent=k;
    value.textContent=v;
    content.append(name,value);
  }
  const n=v=>v==null ? "Unavailable" : Number(v).toFixed(2);
  const vector=v=>v?.map(n).join(", ") ?? "Unavailable";
  const candidate=selector.value;
  const s=a.scores[candidate];
  add("Model C status",a.availability+" · "+a.scope);
  add("V21 decision",a.reason);
  add("Structured L5 / S1",a.endpoints ? a.endpoints.map(vector).join(" / ")+" mm" : "Unavailable");
  add("Lane center dispersion",vector(a.dispersion));
  add("Spatial modes",a.modes.map(m=>m.lanes+" lanes · "+vector(m.center)+" mm").join(" / ") || "Unavailable");
  add("Candidate landmark cost",n(s.cost));
  add("Robust gain over baseline",n(s.robust_gain));
  add("Associated L5 clusters",s.supported_l5.join(", ") || "Unavailable");
  add("S1 to measured Sacrum hypotheses",a.sacrum.map(q=>q.hypothesis+" · "+vector(q.s1_delta_mm)+" mm").join(" / ") || "Unavailable");
  add("Reliable paths to changed nodes",Object.entries(s.paths).map(([i,p])=>p ? p.join(" → ") : i+" unsupported").join(" / ") || "No changes");
  add("B-mode margins","C1 L5 orange · C1 S1 violet");
  if(state.reference){
    try {
      if(!data.landmarkTruth) data.landmarkTruth=await fileScript("cases/"+data.id+"/landmark-evaluator.js","SONO_LANDMARK_EVALUATOR");
      if(state.data!==data || !state.reference || !panel.open || $("factor-candidate").value!==candidate) return;
      const t=data.landmarkTruth;
      if(t.case!==data.id) throw new Error("Unexpected landmark evaluator data");
      add("Evaluator-only ideal L5 / S1",t.ideal?.map(vector).join(" / ") || "Unavailable");
      add("Evaluator-only echo-qualified L5 / S1",t.observed?.map(vector).join(" / ") || "Unavailable");
      add("Evaluator-only O2 / O3 / O4 lumbar",["O2","O3","O4"].map(k=>t.selected[k].lumbar).join(" / "));
      drawUltrasound();
      drawCloud();
    } catch(error) { console.error(error); }
  }
}

async function updatePropagationAudit(data,panel,content) {
  const a=data.propagationActor, graph=a.graph;
  $("factor-node").parentElement.hidden=false;
  function options(id,entries,fallback) {
    const select=$(id), key=data.id+":"+data.variant;
    const retained=select.dataset.case===key ? select.value : fallback;
    select.dataset.case=key;
    select.replaceChildren(...entries.map(([k,label])=>new Option(label,k)));
    if(entries.some(([k])=>String(k)===String(retained))) select.value=retained;
    return select.value;
  }
  const methods={P0:"R2 original",P1:"V21 joint",P2:"V21 guard",P3:"L5 association",
                 P4:"Single route",P5:"Multi-route diagnostic",P6:"V22 guarded"};
  const choices=new Map();
  for(const [arm,id] of Object.entries(a.selected))
    choices.set(id,[choices.get(id),methods[arm]].filter(Boolean).join(" · "));
  const candidate=options("factor-candidate",Array.from(choices,([k,label])=>[k,k+" · "+label]),a.selected.P6);
  const cluster=options("factor-node",graph.nodes.map(id=>[id,"C"+id+" · "+partNames[a.nodes[id].part]]),
                        graph.seed??graph.nodes[0]);
  if(state.selectedCluster!=null && a.nodes[state.selectedCluster]) $("factor-node").value=state.selectedCluster;
  const id=$("factor-node").value || cluster;
  const i=graph.nodes.indexOf(Number(id));
  const fixed=n=>Number(n).toFixed(3);
  function add(term,value){
    const t=document.createElement("dt"),d=document.createElement("dd");
    t.textContent=term; d.textContent=value; content.append(t,d);
  }
  function belief(values){
    return values.map((q,j)=>(j?"L"+j:"U")+" "+fixed(q)).join(" · ");
  }
  add("Model C status",a.landmark.availability+" · "+a.landmark.scope);
  add("V22 decision",a.reason);
  add("L5 / S1 margins",a.landmark.endpoints?.map(p=>p.map(fixed).join(", ")+" mm").join(" / ")??"Unavailable");
  add("Spatial modes",a.landmark.modes.map(m=>m.lanes+" lanes · "+m.center.map(fixed).join(", ")+" mm").join(" / ")||"Unavailable");
  add("Candidate-independent L5 associations",graph.hypotheses.map(h=>"C"+h.node+" · cost "+fixed(h.cost)+" · weight "+fixed(h.weight)).join(" / ")||"Unavailable");
  if(i>=0){
    const b=graph.belief.P5[i];
    add("Initial level beliefs",belief(graph.belief.P3[i]));
    add("Single-route level beliefs",belief(graph.belief.P4[i]));
    add("Propagated level beliefs",belief(b));
    add("Without Model C",belief(graph.null.P5[i]));
    add("Uncertainty",fixed(-b.reduce((n,p)=>n+(p>0?p*Math.log(p):0),0))+" nats");
    const route=graph.paths[id];
    add("Display route",route?.map(j=>"C"+j).join(" → ")??"Disconnected or no usable landmark");
    add("Distinct forest routes",graph.route_counts[id]);
    const signed=a.edges.filter(e=>e.nodes.includes(Number(id))).map(e=>{
      const p=e.distribution;
      return "C"+e.nodes.join(" → C")+" · offset "+(p.indexOf(Math.max(...p))-4)+" · "+fixed(Math.max(...p));
    });
    add("Measured signed relationships",signed.join(" / ")||"Unavailable");
  }
  const score=a.scores[candidate];
  add("Candidate evidence margin",fixed(score.score));
  for(const [kind,nodes] of Object.entries(score.support))
    add(kind[0].toUpperCase()+kind.slice(1)+" clusters",nodes.map(id=>"C"+id).join(", ")||"None");
  if(state.reference){
    try {
      if(!data.propagationTruth) data.propagationTruth=await fileScript("cases/"+data.id+"/propagation-evaluator.js","SONO_PROPAGATION_EVALUATOR");
      if(!data.landmarkTruth) data.landmarkTruth=await fileScript("cases/"+data.id+"/landmark-evaluator.js","SONO_LANDMARK_EVALUATOR");
      if(state.data!==data || !state.reference || !panel.open || $("factor-candidate").value!==candidate) return;
      if(data.propagationTruth.case!==data.id || data.landmarkTruth.case!==data.id) throw new Error("Unexpected evaluator dataset");
      add("Evaluator-only fixed lumbar correctness",Object.entries(data.propagationTruth.selected)
        .map(([key,v])=>key+" "+v.lumbar).join(" · "));
      add("Evaluator-only ideal / echo-qualified margins",(data.landmarkTruth.ideal?"Ideal available":"Ideal unavailable")+
        " · "+(data.landmarkTruth.observed?"Echo-qualified available":"Echo-qualified unavailable"));
      drawUltrasound();
      drawCloud();
    } catch(error) { console.error(error); }
  }
}

async function updateCorrespondenceAudit(data,panel,content) {
  const actor=data.correspondenceActor;
  $("factor-node").parentElement.hidden=false;
  function add(key,text) {
    const term=document.createElement("dt"), value=document.createElement("dd");
    term.textContent=key;
    value.textContent=text;
    content.append(term,value);
  }
  const views={...actor.views};
  if(state.reference){
    try {
      if(!data.correspondenceTruth)
        data.correspondenceTruth=await fileScript("cases/"+data.id+"/correspondence-evaluator.js","SONO_CORRESPONDENCE_EVALUATOR");
      if(!data.landmarkTruth)
        data.landmarkTruth=await fileScript("cases/"+data.id+"/landmark-evaluator.js","SONO_LANDMARK_EVALUATOR");
      if(state.data!==data || !state.reference || !panel.open) return;
      if(data.correspondenceTruth.case!==data.id || data.landmarkTruth.case!==data.id) throw new Error("Unexpected evaluator data");
      Object.assign(views,data.correspondenceTruth.views);
    } catch(error) { if(state.data===data) add("Reference","Evaluator layer unavailable"); console.error(error); }
  }
  if(state.data!==data || !panel.open) return;
  content.replaceChildren();
  function select(id,entries,initial,scope=data.id+":"+data.variant){
    const field=$(id);
    const retained=field.dataset.case===scope ? field.value : initial;
    field.dataset.case=scope;
    field.replaceChildren(...entries.map(([key,text])=>new Option(text,key)));
    if(entries.some(([key])=>String(key)===String(retained))) field.value=retained;
    return field.value;
  }
  const labels={J0:"V22 isolated nodes",J5:"V23 joint groups",
                O5:"Evaluator-only perfect group",O6:"Evaluator-only acquisition-compatible group"};
  const key=select("factor-candidate",Object.keys(views).map(k=>[k,labels[k]]),"J5");
  const view=views[key], fmt=n=>Number(n).toFixed(3);
  const groups=view.groups;
  $("factor-group").parentElement.hidden=groups.length===0;
  const g=select("factor-group",groups.map((h,i)=>[i,"Mode "+(h.mode+1)+" · "+h.members.map(m=>"C"+m).join(", ")]),0,data.id+key);
  const group=groups[Number(g)];
  const id=select("factor-node",view.nodes.map(i=>[i,"C"+i+" · "+partNames[actor.nodePart[i]]]),group?.node??view.nodes[0]);
  if(state.selectedCluster!=null && view.nodes.includes(state.selectedCluster)) $("factor-node").value=state.selectedCluster;
  const idx=view.nodes.indexOf(Number($("factor-node").value||id));
  const vector=v=>v.map((p,i)=>(i?"L"+i:"U")+" "+fmt(p)).join(" · ");
  add("Model C observed modes",data.landmarkActor.modes.map((m,i)=>"Mode "+(i+1)+" · "+m.lanes+" lanes").join(" / ")||data.landmarkActor.availability);
  if(data.landmarkActor.endpoints)
    add("Observed L5 / S1 margins",data.landmarkActor.endpoints.map(q=>q.map(fmt).join(", ")+" mm").join(" / "));
  add("V23 correspondence decision",actor.reason);
  add("V23 S1 corroboration",actor.audit.map(a=>"Mode "+(a.mode+1)+" · "+a.reason).join(" / ")||"Unavailable");
  if(group){
    add("Associated L5 structures",group.members.map(i=>"C"+i+" "+partNames[actor.nodePart[i]]).join(" · "));
    add("Measured Sacrum region",group.sacrum==null?"Unavailable":"Region "+group.sacrum);
    add("Joint correspondence cost / weight",fmt(group.cost)+" / "+fmt(group.weight));
    if(group.cost_l5!=null) add("L5 / S1 costs",fmt(group.cost_l5)+" / "+(group.cost_s1==null?"Unavailable":fmt(group.cost_s1)));
  } else add("Joint correspondence","Unavailable");
  if(idx>=0){
    add("Initial absolute-level evidence",vector(view.initial[idx]));
    add("Propagated level beliefs",vector(view.propagated[idx]));
    add("Without Model C",vector(view.counterfactual[idx]));
  }
  if(state.reference){
    const truth=data.correspondenceTruth;
    add("Evaluator-only verified mode identities",truth.modes.map(m=>"Mode "+(m.mode+1)+" · "+m.classification).join(" / ")||"Unavailable");
    add("Evaluator-only fixed lumbar bins",Object.entries(truth.oracleLumbar).map(([k,v])=>k+" "+v).join(" · "));
  }
  data.displayedCorrespondence={group,key};
  drawUltrasound();
  drawCloud();
}

function drawLandmarkOverlay(data,frame,trapezoid) {
  const ctx=scanOverlay.getContext("2d");
  const actor=data.landmarkActor?.frames[frame];
  const evaluator=state.reference ? data.landmarkTruth?.frames[frame] : null;
  function pair(points,colors){
    if(!points) return;
    points.forEach(([col,row],i)=>{
      const [left,span]=scanRow(row,scanOverlay.width,trapezoid);
      const x=left+(col+.5)*span/scanCalibration.width;
      ctx.beginPath();ctx.strokeStyle=colors[i];ctx.lineWidth=1.35;
      ctx.arc(x,row+.5,3.4,0,Math.PI*2);
      ctx.stroke();
    });
  }
  pair(actor?.uv,["#ffad68","#bda5ff"]);
  pair(evaluator,["#ffd66b","#8cffde"]);
  scanOverlay.dataset.landmarkMarks=Number(Boolean(actor))*2+Number(Boolean(evaluator))*2;
}

function drawWorldLandmarks(data,frame,stage,project,ctx){
  if(!data.landmarkActor) return;
  const actor=data.landmarkActor;
  const a=stage===0 ? actor.frames[frame]?.world : actor.endpoints;
  const truth=state.reference ? data.landmarkTruth : null;
  const groups=[[a,["#ffad68","#bda5ff"]],[truth?.ideal,["#ffea7f","#ffea7f"]],
                [truth?.observed,["#85ffc8","#85ffc8"]]];
  for(const [pair,colors] of groups)
    pair?.forEach((x,i)=>{
      const [u,v]=project(...x);
      ctx.beginPath();ctx.strokeStyle=colors[i];ctx.lineWidth=2;
      ctx.arc(u,v,5,0,Math.PI*2);ctx.stroke();
    });
  if(stage>=2 && data.correspondenceActor && $("factor-audit").open){
    const selected=data.displayedCorrespondence;
    const actorHypothesis=selected?.key==="J5";
    const oracleHypothesis=state.reference && selected?.key.startsWith("O");
    if(selected?.group && (actorHypothesis || oracleHypothesis)){
      const mode=data.correspondenceActor.audit.find(a=>a.mode===selected.group.mode);
      const region=mode?.regions.find(a=>a.id===selected.group.sacrum);
      const origin=oracleHypothesis ? (selected.key==="O5"?truth?.ideal?.[0]:truth?.observed?.[0]) :
        (actor.endpoints?.[0]??actor.modes[selected.group.mode]?.center);
      const clusters=new Map(data.methods.V23T5.clusters.map(c=>[c.id,c.point]));
      ctx.strokeStyle=oracleHypothesis?"#ffea7f":"#ffad68";
      ctx.lineWidth=1.5;
      if(origin) for(const id of selected.group.members){
        const p=clusters.get(id);
        if(!p) continue;
        ctx.beginPath();ctx.moveTo(...project(...origin).slice(0,2));ctx.lineTo(...project(...p).slice(0,2));ctx.stroke();
      }
      if(actorHypothesis) for(const p of region?.local??[]){
        const [x,y]=project(...p);
        ctx.beginPath();ctx.strokeStyle="#bda5ff";ctx.arc(x,y,4,0,Math.PI*2);ctx.stroke();
      }
    }
  } else if(stage>=2 && data.propagationActor && $("factor-audit").open){
    const id=state.selectedCluster??$("factor-node").value;
    const route=data.propagationActor.graph.paths[id];
    if(route?.length>=2){
      const byId=new Map(data.methods.V22P6.clusters.map(c=>[c.id,c.point]));
      if(route.every(n=>byId.get(n))){
        ctx.beginPath();ctx.strokeStyle="#ffb776";ctx.lineWidth=2;
        route.forEach((n,i)=>ctx[i===0?"moveTo":"lineTo"](...project(...byId.get(n)).slice(0,2)));
        ctx.stroke();
      }
    }
  }
  if(stage!==0)
    for(const mode of actor.modes){
      const [u,v]=project(...mode.center);
      ctx.beginPath();ctx.strokeStyle="#a9c4cf";ctx.lineWidth=1.2;
      ctx.arc(u,v,3,0,Math.PI*2);ctx.stroke();
    }
}

$("factor-audit")?.addEventListener("toggle",updateFactorAudit);
for(const id of ["factor-candidate","factor-node","factor-edge","factor-group"])
  $(id)?.addEventListener("change",()=>{
    if(id==="factor-node") state.selectedCluster=null;
    updateFactorAudit();
    if(state.data?.propagationActor) drawCloud();
  });


function loadScan(sheet) {
  const {data,buffers}=state;
  if(buffers.has(sheet)) return buffers.get(sheet);
  const img=new Image();
  const task=new Promise((resolve,reject)=>{
    img.onload=()=>resolve(img);
    img.onerror=()=>reject(new Error("Missing B-mode sheet "+sheet));
  });
  task.catch(()=>{});
  img.src="cases/"+data.id+"/scan-"+sheet+".webp";
  buffers.set(sheet,task);
  return task;
}

function drawUltrasound() {
  const {data,frame}=state;
  const sheet=Math.floor(frame/data.perSheet);
  const place=frame%data.perSheet;
  const trapezoid=$("trapezoid").checked;
  const shape=trapezoid ? "trapezoid" : "original";
  if(scanRaster.dataset.case!==data.id || Number(scanRaster.dataset.frame)!==frame) {
    scanRaster.hidden=scanOverlay.hidden=true;
  }
  loadScan(sheet).then(img=>{
    if(state.data!==data || state.frame!==frame || $("trapezoid").checked!==trapezoid) return;
    if(scanRaster.hidden || scanRaster.dataset.shape!==shape) {
      drawScanRaster(img,place%data.columns,Math.floor(place/data.columns),trapezoid);
      scanRaster.dataset.case=data.id;
      scanRaster.dataset.shape=shape;
      scanRaster.dataset.frame=frame;
      scanRaster.hidden=scanOverlay.hidden=false;
    }
    const current=data.frames[frame];
    drawScanOverlay(data.rawCol,data.rawRow,current.start,current.end,trapezoid,$("overlay").checked);
    drawLandmarkOverlay(data,current.sequence,trapezoid);
    if(sheet+1<Math.ceil(data.frames.length/data.perSheet)) loadScan(sheet+1);
  }).catch(err=>{
    if(state.data===data && state.frame===frame) message("Unable to load the B-mode image for this frame.");
    console.error(err);
  });
}

function representationColor(i,repr){
  const data=state.data;
  const mode=$("representation-color").value;
  const membership=repr.membership[i];
  const part=repr.semantic[i];
  const truth=state.reference ? data.representationTruth : null;
  if(data.jointIdentity){
    const j=data.jointIdentity;
    if(mode==="Restored side points" && data.jointIdentity.sideRecovery)
      return data.jointIdentity.sideRecovery.restored[state.method][i] ? "#95deff" : "#344654";
    if(mode==="Observation lanes" && j.observation){
      return ["#344654","#79c1ff","#77d4ab","#f0b266"][Math.min(3,j.observation.lanes[i])];
    }
    if(mode==="Geometric side"){
      const side=data.methods[state.method].side[i];
      return ["#79c1ff","#f0b266","#dde8cf"][side]??"#405065";
    }
    if(mode==="Superpoints") return groups[j.superpoint[i]%groups.length];
    if(mode==="Side uncertainty") return Math.abs(j.distance[i])<=j.uncertainty[i] ? "#f0b266" : "#344654";
    if(mode==="Fixed joint errors" && state.reference)
      return jointErrorColor(data.jointIdentityTruth?.[state.method]?.error[i]);
  }
  if(data.representationAudit.routingAudit){
    const arm=data.representationAudit.arms[state.method], base=data.representationAudit.arms.V25S0;
    if(mode==="New admission") return arm.admission[i]&&!base.admission[i] ? "#91da80" : "#344654";
    if(mode==="Context recovery") return arm.context[i] ? "#95deff" : "#344654";
    if(mode==="Confidence rejection") return data.representationAudit.routingAudit.routes[base.routing[i]]==="below confidence" ? "#ffb570" : "#344654";
    if(mode==="Uncertain region") return arm.region[i]===0&&membership<0 ? "#dfb4ff" : "#344654";
    if(mode==="Sacrum changes") return data.representations.V25S0.semantic[i]===3 ? (part===3 ? "#3b7184" : "#ff8d80") : "#344654";
  }
  if(data.representationAudit.numbering){
    if(mode==="Recovered support") return data.representationAudit.recovered[i] ? "#95deff" : "#344654";
    if(mode==="Lost strict support" && truth) return truth.lostMask[i] ? "#ff7384" : "#344654";
    if(mode==="Numbering") return part===3 ? semantics[3] : levels[data.methods[state.method].values[i]];
  }
  if(mode==="Unclustered") return membership<0&&part<3 ? "#ffb570" : "#344654";
  if(mode==="Semantic") return semantics[part]??semantics[4];
  if(mode==="Mixed levels" && truth) return truth.arms[state.method]?.clusters[membership]?.oracle_loss>0 ? "#ff7384" : "#344654";
  if(mode==="Qualified ownership" && truth) return truth.qualified[i] ? levels[truth.owner[i]] : "#344654";
  return part===3 ? semantics[3] : membership<0 ? semantics[4] : groups[membership%groups.length];
}

function previewDecisionCandidate(id){
  const d=state.data, item=d?.decisionAudit?.candidates[id];
  if(!item) return;
  d.previewId=item.id;
  const method=d.methods.V28Preview, r=d.representations[method.representation];
  method.values=Uint8Array.from(r.membership,k=>item.levels[k]??0);
  method.anchor=item.anchor;
  method.measuredAssigned=method.values.reduce((n,v)=>n+Number(v>0),0);
  method.clusters=clusterAssignments(d.xyz,method.values,r.membership,r.semantic);
  Object.assign(d.representationAudit.arms.V28Preview,
    {candidateId:item.id,rank:item.rank,score:item.score,reason:item.p2Reason});
  if(d.representationTruth){
    const reference=d.representationTruth;
    reference.arms.V28Preview={...reference.arms.P2,actual:reference.decisionUtility[item.id]};
  }
  state.method="V28Preview";
  $("method").value=state.method;
  state.buffers=new Map();
  state.selectedCluster=null;
  update(true);
  updateRepresentationAudit();
}
async function updateRepresentationAudit(){
  const data=state.data,panel=$("representation-audit");
  if(!panel) return;
  const record=data?.representationAudit;
  panel.hidden=!record;
  $("routing-vertex-label").hidden=!record?.routingAudit&&!data?.jointIdentity;
  $("template-variant-label").hidden=!record?.arms[state.method]?.registration?.length;
  const sideGraph=sideRecoveryGraph(data);
  const sideGraphSelect=$("evidence-graph");
  const measuredGraphs=Object.keys(data?.jointIdentity?.sideRecovery?.graphs??{});
  const graphChoices=[...measuredGraphs,...(state.reference && data?.perfectSideGraph ? ["G1"] : [])];
  $("evidence-graph-label").hidden=!measuredGraphs.length;
  if([...sideGraphSelect.options].map(o=>o.value).join()!==graphChoices.join()){
    const current=sideGraphSelect.value;
    const labels={G0:"G0 · Archived graph",G1:"G1 · Perfect side (reference)",G2:"G2 · Geometric side",
                  G3:"G3 · Local coordinates"};
    sideGraphSelect.replaceChildren(...graphChoices.map(k=>new Option(labels[k],k)));
    if(graphChoices.includes(current)) sideGraphSelect.value=current;
  }
  if($("decision-candidate-label")) $("decision-candidate-label").hidden=!data?.decisionAudit;
  if(data?.decisionAudit){
    const audit=data.decisionAudit, input=$("decision-candidate"), stamp=data.id+data.variant;
    if(input.dataset.view!==stamp){
      input.dataset.view=stamp;
      input.replaceChildren(...Object.values(audit.candidates).map(c=>new Option(
        "#"+c.id+(c.rank==null?"":" · S2 rank "+c.rank),c.id)));
    }
    input.value=String(state.method==="V28Preview" ? data.previewId??audit.selected : audit.selected);
  }
  if(!record || !panel.open) return;
  const key=state.method, method=data.methods[key], actor=record.arms[key];
  if(!actor) return;
  const repr=data.representations[method.representation];
  if(state.reference&&!data.representationTruth&&!record.numbering) {
    try {
      const q=await fileScript("cases/"+data.id+"/"+data.representationSheet+"-evaluator.js","SONO_REPRESENTATION_EVALUATOR");
      if(state.data!==data || !state.reference || key!==state.method) return;
      if(q.case!==data.id) throw new Error("Unexpected representation reference");
      q.owner=typed(q.owner,Uint8Array);
      q.qualified=typed(q.qualified,Uint8Array);
      data.representationTruth=q;
    } catch(error) { console.error(error); return; }
  }
  const truth=state.reference ? data.representationTruth?.arms[key] : null;
  const color=$("representation-color"), previous=color.value;
  const jointColors=data.jointIdentity ? ["Geometric side","Side uncertainty",
    data.jointIdentity.sideRecovery ? "Restored side points" : "Superpoints",
    ...(data.jointIdentity.observation ? ["Observation lanes"] : []),
    ...(state.reference ? ["Fixed joint errors"] : [])] : [];
  const colors=[...(record.numbering?["Numbering","Recovered support"]:[]),"Clusters","Semantic","Unclustered",...jointColors,...(record.routingAudit?["New admission","Context recovery","Confidence rejection","Uncertain region","Sacrum changes"]:[]),...(truth?["Mixed levels","Qualified ownership",...(record.numbering&&Array.isArray(truth.lostMatches)?["Lost strict support"]:[])]:[])];
  if([...color.options].map(o=>o.value).join(",")!==colors.join(",")){
    color.replaceChildren(...colors.map(v=>new Option(v,v)));
    if(colors.includes(previous) && color.dataset.variant===data.variant) color.value=previous;
    color.dataset.variant=data.variant;
  }
  const cluster=$("representation-cluster");
  const ids=Object.keys(actor.clusters);
  if(cluster.dataset.method!==data.id+key){
    cluster.dataset.method=data.id+key;
    cluster.replaceChildren(...ids.map(k=>new Option("C"+k+" · "+actor.clusters[k].count+" points",k)));
  }
  const selected=actor.clusters[cluster.value];
  const content=$("representation-audit-content");
  content.replaceChildren();
  function add(k,v){
    const term=document.createElement("dt"),value=document.createElement("dd");
    term.textContent=k;value.textContent=v;content.append(term,value);
  }
  add("Measured clusters",ids.length);
  if(actor.repairEvidence){
    const q=actor.repairEvidence;
    add("Readmitted measured vertices",q.readmitted);
    add("Semantic changes",q.semantic_changes);
    add("Splits / merges",q.splits+" / "+q.merges);
    add("Local level changes",q.local_assignments);
  }
  if(data.jointIdentity){
    const j=data.jointIdentity, input=$("routing-vertex"), select=$("template-variant");
    input.max=data.vertex.length-1;
    const i=Math.min(Number(input.max),Math.max(0,Math.trunc(input.valueAsNumber||0)));
    add("Local frame",j.frame.source);
    add("Signed lateral distance",j.distance[i].toFixed(1)+" mm");
    add("Side uncertainty",Number.isFinite(j.uncertainty[i]) ? j.uncertainty[i].toFixed(1)+" mm" : "Unavailable");
    const parts=["TP","SAP","SP","Sacrum"];
    const options=[j.alternatives[2*i],j.alternatives[2*i+1]];
    add("Semantic alternatives",options.map(k=>parts[k]+" "+j.probability[4*i+k].toFixed(2)).join(" / "));
    if(j.sideRecovery){
      const restored=j.sideRecovery.restored[key];
      add("Restored side points",restored.reduce((n,b)=>n+b,0));
      add("Selected vertex side",["Left","Right","Midline"][method.side[i]]??"Unresolved");
      if(sideGraph){
        add("Anatomical track",sideGraph.tracks[cluster.value]??"Unresolved");
        const s=sideGraph.positions[cluster.value];
        add("Axial track location",s==null?"Unavailable":s.toFixed(1)+" mm");
        add("Graph edges",sideGraph.edges.length);
      }
    } else add("Measured superpoint",j.superpoint[i]);
    add("Landmark evidence",j.landmark);
    if(j.observation){
      const o=j.observation;
      const frames=[...new Set(o.frames.subarray(o.ptr[i],o.ptr[i+1]))];
      add("Registered echo hits",o.repeats[i]+" hits · "+o.lanes[i]+" lanes");
      add("Observed frame IDs",frames.length ? frames.slice(0,10).join(", ")+(frames.length>10?" …":"") : "Unavailable");
      add("Raw-to-fused RMS",o.rms[i].toFixed(2)+" mm");
      add("View-direction diversity",o.diversity[i].toFixed(2));
      for(const [k,path] of o.sequence.entries()){
        add("Sweep "+(k+1)+" · lane "+path.lane,path.nodes.map(([node,level])=>"C"+node+" → L"+level).join(" · "));
      }
    }
    if(actor.registration?.length){
      const stamp=data.id+data.variant+key;
      if(select.dataset.view!==stamp){
        select.dataset.view=stamp;
        select.replaceChildren(...actor.registration.map(t=>new Option(
          (t.anchor==null?"Null landmark":"Sacrum "+t.anchor)+(t.mode==null?"":" · C1 mode "+t.mode)
          +" · "+t.energy.total.toFixed(2)+(t.selected?" · Selected":""),t.id)));
        select.value=String(actor.registration.find(t=>t.selected).id);
      }
      const proposal=actor.registration[Number(select.value)];
      add("Matched / missing template slots",proposal.slots.filter(x=>x.matched).length+" / "+proposal.slots.filter(x=>!x.matched).length);
      add("Template decision",actor.reason);
      add("Assignment energy",["semantic","geometry","topology","anchor","deformation","null"]
        .map(k=>k+" "+(proposal.energy[k]?.toFixed(2)??"unavailable")).join(" · "));
    }
    const q=state.reference ? data.jointIdentityTruth?.[key] : null;
    if(q){
      add("Fixed lumbar joint identity",q.joint+" / "+q.denominator);
      add("Correct part / level / side",[q.part,q.level,q.side].join(" / "));
      add("Evaluator-only joint unit ceiling",q.jointOracle+" / "+q.denominator);
    }
  }
  if(record.routingAudit){
    const input=$("routing-vertex"), routing=record.routingAudit, base=record.arms.V25S0;
    input.max=repr.membership.length-1;
    const i=Math.min(Number(input.max),Math.max(0,Math.trunc(input.valueAsNumber||0)));
    const format=(a,start,n)=>Array.from(a.subarray(start,start+n),x=>x.toFixed(3)).join(" / ");
    const desc=(r,representation)=>routing.routes[r.routing[i]]+" · "+(["TP","SAP","SP","Sacrum","Other"][representation.semantic[i]])
      +" · "+(representation.membership[i]<0 ? "no cluster" : "C"+representation.membership[i]);
    add("Original TP / SAP / SP / Sacrum",format(routing.probability,i*4,4));
    add("Lumbar / Sacrum support",routing.lumbar[i].toFixed(3)+" / "+routing.probability[i*4+3].toFixed(3));
    add("Conditional TP / SAP / SP",format(routing.conditional,i*3,3));
    add("Original route",desc(base,data.representations.V25S0));
    add("Current route",desc(actor,repr));
    add("Region status",["Uncertain","Lumbar","Sacrum"][actor.region[i]]);
    add("Cranial Sacrum edge", [actor.originalAnchorEdge,actor.anchorEdge].map(v=>v==null?"Unavailable":v.toFixed(1)+" mm").join(" → "));
    add("Measured Sacrum regions",actor.anchorRegions);
  }
  if(record.numbering){
    add("Selected candidate",actor.candidateId+" of "+actor.candidateCount+(actor.rank==null ? "" : " · S2 rank "+actor.rank));
    add("P2 decision",actor.reason);
    if(data.decisionAudit){
      const audit=data.decisionAudit, c=audit.candidates[actor.candidateId];
      add("Emitted candidate","#"+audit.selected);
      if(key==="V28Preview") add("Map shown","Candidate preview");
      add("Provenance families",c.families.join(" / "));
      add("Filled / reassigned / removed",Object.values(c.support).join(" / "));
      if(c.gates.S2_comparison!=null) add("A1 comparison score",c.gates.S2_comparison.toFixed(3));
      if(c.gates.anchor_status!=null) add("P2 anchor comparison",c.gates.anchor_status);
      const names={positive_S2:"Positive S2 difference",S2_margin:"Required S2 margin",
        reassignment_penalty:"After reassignment penalty",multiple_families:"Provenance families",
        absolute_anchor:"Absolute anchor improvement",relative_edges:"Relative edges"};
      for(const [k,pass] of Object.entries(c.gates.conditions??{}))
        add(names[k],pass==null?"Unavailable":pass?"Pass":"Fail");
      if(audit.guard)
        add("D1 decision",audit.guard.accepted?"Accepted":audit.guard.failed.join(" · ").replaceAll("_"," "));
      const correct=state.reference?data.representationTruth?.decisionUtility?.[c.id]:null;
      if(correct!=null) add("Evaluator-only candidate correct",correct);
    }
    if(data.jointAudit){
      const audit=data.jointAudit;
      add("S2 top before P2",audit.top);
      add("S2 score",actor.score==null?"Unavailable":actor.score.toFixed(3));
      add("Structured landmark",audit.landmarkStatus);
      if(audit.fallback) add("Archived fallback",audit.fallback);
      if(audit.trials.length) add("Structural trials",audit.trials.map(t=>"T"+(t.trial+1)+" "+t.admission).join(" · "));
      for(const [label,k] of [["Signed edge agreement","relative"],["Cross-track agreement","cross_track"],
                             ["Measured support","support"],["Sacrum compatibility","sacrum"],["Model C support","landmark"]]){
        const value=actor.actorEvidence?.[k];
        add(label,value==null?"Unavailable":k==="support"?String(value):value.toFixed(3));
      }
    }
    add("Measured Sacrum edge",actor.rawEdge==null?"Unavailable":actor.rawEdge.toFixed(1)+" mm");
    add("Selected Sacrum edge",actor.selectedEdge==null?"Unavailable":actor.selectedEdge.toFixed(1)+" mm"+(actor.selectedSource?" · "+actor.selectedSource:""));
    add("Measured Sacrum regions",actor.regionCount);
    add("Recovered measured vertices",record.recovered.reduce((n,v)=>n+v,0));
    if(truth){
      add("Evaluator-only actual / candidate oracle",truth.actual+" / "+truth.candidateOracle+" of "+truth.qualified);
      if(Array.isArray(truth.lostMatches)) add("Evaluator-only lost strict instances",truth.lostMatches.join(", ") || "None");
    }
  }
  if(selected){
    add("Cluster extent",selected.extent.map(v=>v.toFixed(1)).join(" × ")+" mm");
    add("Cluster center",selected.center.map(v=>v.toFixed(1)).join(", ")+" mm");
  }
  if(truth){
    add("Evaluator-only level oracle",truth.oracle+" / "+truth.qualified);
    add("Evaluator-only unclustered qualified points",truth.unclustered);
    const q=truth.clusters[cluster.value];
    if(q) add("Evaluator-only cluster loss",q.oracle_loss+" · "+q.counts.map((n,i)=>"L"+(i+1)+" "+n).join(" · "));
  }
  const conf=(data.representationConfidence??={});
  conf[actor.embedding]??=typed(record.confidence[actor.embedding],Float32Array);
  if(selected){
    let sum=0;
    for(let i=0;i<repr.membership.length;i++) if(repr.membership[i]===Number(cluster.value)) sum+=conf[actor.embedding][i];
    add("Mean semantic confidence",(sum/selected.count).toFixed(3));
  }
  const canvas=$("representation-embedding");
  const feature=record.features[actor.embedding];
  canvas.hidden=!feature;
  if(!feature) return;
  const e=(data.representationPlots??={});
  e[actor.embedding]??=typed(feature,Float32Array);
  add("Embedding view","Two case-local axes");
  const ctx=canvas.getContext("2d"), xy=e[actor.embedding];
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  for(let i=0;i<xy.length;i+=2){x0=Math.min(x0,xy[i]);x1=Math.max(x1,xy[i]);y0=Math.min(y0,xy[i+1]);y1=Math.max(y1,xy[i+1]);}
  ctx.fillStyle="#101923";ctx.fillRect(0,0,canvas.width,canvas.height);
  for(let i=0;i<xy.length;i+=2){
    const k=i/2;
    ctx.fillStyle=representationColor(k,repr);
    const m=repr.membership[k]===Number(cluster.value) ? 3 : 1.8;
    ctx.fillRect(8+(canvas.width-16)*(xy[i]-x0)/Math.max(1e-9,x1-x0),8+(canvas.height-16)*(y1-xy[i+1])/Math.max(1e-9,y1-y0),m,m);
  }
  canvas.dataset.points=String(xy.length/2);
  drawCloud();
}
$("representation-audit")?.addEventListener("toggle",updateRepresentationAudit);
for(const id of ["representation-color","representation-cluster","routing-vertex","template-variant","evidence-graph"]) $(id)?.addEventListener("change",updateRepresentationAudit);

const jointErrorColor=code=>["#405065","#5ddeac","#ff7384","#ffbd77","#c497f3"][code]??"#405065";
function colorFor(i,repr,method) {
  if(state.reference && state.data.jointIdentityTruth && state.stage===3 &&
      !$("representation-audit").open)
    return jointErrorColor(state.data.jointIdentityTruth[state.method]?.error[i]);
  if(state.data.representationAudit && state.stage>=2 && state.data.representationAudit.arms[state.method] &&
      (!state.data.representationAudit.numbering || ($("representation-audit").open && $("representation-color").value!=="Numbering")))
    return representationColor(i,repr);
  if(state.stage===2){
    if(repr.semantic[i]===3) return semantics[3];
    const member=repr.membership[i];
    return member<0 ? semantics[4] : groups[member%groups.length];
  }
  if(state.reference){
    const actual=state.reference[i];
    return actual===0 ? "#405065" : method.values[i]===actual ? "#5ddeac" : method.values[i]===0 ? "#d6c070" : "#ff7384";
  }
  if(repr.semantic[i]===3) return semantics[3];
  return levels[method.values[i]];
}

function clusterAssignments(xyz, assignments, membership, semantic) {
  const clusters=new Map();
  for(let i=0;i<membership.length;i++){
    const id=membership[i];
    if(id<0) continue;
    if(!clusters.has(id)) clusters.set(id,{id,part:semantic[i],level:assignments[i],sum:[0,0,0],count:0});
    const cluster=clusters.get(id), point=3*i;
    if(cluster.level!==assignments[i]) cluster.level=null;
    if(cluster.part!==semantic[i]) cluster.part=null;
    for(let axis=0;axis<3;axis++) cluster.sum[axis]+=xyz[point+axis];
    cluster.count++;
  }
  for(const cluster of clusters.values()){
    cluster.center=cluster.sum.map(v=>v/cluster.count);
    cluster.distance=Infinity;
  }
  for(let i=0;i<membership.length;i++){
    const cluster=clusters.get(membership[i]);
    if(!cluster) continue;
    const point=3*i;
    const distance=cluster.center.reduce((n,v,axis)=>n+(v-xyz[point+axis])**2,0);
    if(distance<cluster.distance){
      cluster.distance=distance;
      cluster.point=xyz.slice(point,point+3);
    }
  }
  return [...clusters.values()].sort((a,b)=>a.id-b.id);
}

const clusterLevel=cluster=>cluster.level===null ? "Mixed" : cluster.level===0 ? "Unassigned" : "L"+cluster.level;
const clusterColor=cluster=>levels[cluster.level]??levels[0];
let controlsMethod=null;
const clusterTags=new Map();
const clusterRows=new Map();

function selectCluster(id) {
  state.selectedCluster=state.selectedCluster===id ? null : id;
  for(const [key,row] of clusterRows) row.setAttribute("aria-pressed",key===state.selectedCluster);
  drawCloud();
  updateFactorAudit();
}

function updateClusterControls(method) {
  $("cluster-assignments").hidden=state.stage!==3;
  if(controlsMethod===method) return;
  controlsMethod=method;
  clusterTags.clear();
  clusterRows.clear();
  $("cluster-tags").replaceChildren();
  $("cluster-list").replaceChildren();
  const numbered=method.clusters.filter(cluster=>cluster.level>0).length;
  $("cluster-summary").textContent="Cluster assignments · "+numbered+" of "+method.clusters.length+" numbered";
  for(const cluster of method.clusters){
    const part=partNames[cluster.part]??"Mixed parts";
    const text=part+" · "+clusterLevel(cluster);
    const detail=(fullPartNames[cluster.part]??part)+" · Cluster C"+cluster.id+" · "+number(cluster.count)+" measured points";
    const row=button(text,()=>selectCluster(cluster.id));
    row.className="cluster-row";
    row.dataset.cluster=cluster.id;
    row.dataset.part=part;
    row.title=detail;
    row.dataset.level=clusterLevel(cluster);
    row.style.setProperty("--cluster-color",clusterColor(cluster));
    row.setAttribute("aria-pressed","false");
    const count=document.createElement("small");
    count.textContent="C"+cluster.id+" · "+number(cluster.count)+" pts";
    row.append(count);
    $("cluster-list").append(row);
    clusterRows.set(cluster.id,row);
    const tag=button(text,()=>selectCluster(cluster.id));
    tag.className="cluster-tag";
    tag.dataset.cluster=cluster.id;
    tag.dataset.part=part;
    tag.dataset.level=clusterLevel(cluster);
    tag.title=detail;
    tag.style.setProperty("--cluster-color",clusterColor(cluster));
    tag.hidden=true;
    $("cluster-tags").append(tag);
    clusterTags.set(cluster.id,tag);
  }
}

function drawClusterLabels(ctx,project,method,box) {
  for(const tag of clusterTags.values()) tag.hidden=true;
  if(state.stage!==3||controlsMethod!==method||!$("show-levels").checked) return;
  const projected=method.clusters
    .filter(cluster=>cluster.level>0||cluster.id===state.selectedCluster)
    .map(cluster=>({...cluster,screen:project(...cluster.point)}))
    .filter(({screen:[x,y]})=>x>=0&&y>=0&&x<=box.width&&y<=box.height)
    .sort((a,b)=>Number(b.id===state.selectedCluster)-Number(a.id===state.selectedCluster)||b.count-a.count);
  const width=92, inset=8, top=37, bottom=box.height-32, gap=23;
  const outer=[inset,box.width-inset-width];
  const columns=box.width>=700 ? [...outer,inset+width+6,box.width-inset-(width*2+6)] : outer;
  const slots=[];
  for(const x of columns) for(let y=top;y<=bottom;y+=gap) slots.push({x,y});
  const placed=[];
  for(const cluster of projected){
    if(!slots.length) break;
    const [px,py]=cluster.screen;
    const distance=({x,y})=>Math.abs(y-py)+.40*Math.abs(x+width/2-px);
    let slot=0;
    for(let i=1;i<slots.length;i++) if(distance(slots[i])<distance(slots[slot])) slot=i;
    placed.push({cluster,...slots.splice(slot,1)[0]});
  }
  placed.sort((a,b)=>Number(a.cluster.id===state.selectedCluster)-Number(b.cluster.id===state.selectedCluster));
  for(const {cluster,x,y} of placed){
    const [px,py]=cluster.screen, selected=cluster.id===state.selectedCluster;
    const farSide=x+width/2<px;
    ctx.globalAlpha=selected ? 1 : .65;
    ctx.strokeStyle=clusterColor(cluster);
    ctx.lineWidth=selected ? 2 : .85;
    ctx.beginPath();
    ctx.moveTo(px,py);
    ctx.lineTo(farSide ? x+width : x,y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(px,py,selected ? 3.8 : 2.1,0,Math.PI*2);
    ctx.fillStyle=clusterColor(cluster);
    ctx.fill();
    const tag=clusterTags.get(cluster.id);
    tag.style.left=x+"px";
    tag.style.top=y+"px";
    tag.setAttribute("aria-pressed",selected);
    tag.hidden=false;
  }
  ctx.globalAlpha=1;
}

function sideRecoveryGraph(data) {
  const g=data?.jointIdentity?.sideRecovery?.graphs;
  if(!g || !Object.keys(g).length) return null;
  const key=$("evidence-graph").value;
  if(key==="G1" && state.reference && data.perfectSideGraph) return data.perfectSideGraph;
  return g[key]??g.G0;
}

function drawCloud() {
  if(!state.data) return;
  const {data,frame,stage,camera}=state;
  const canvas=$("cloud"), box=canvas.getBoundingClientRect();
  if(!box.width||!box.height) return;
  const dpr=Math.min(2,window.devicePixelRatio||1);
  const width=Math.round(box.width*dpr),height=Math.round(box.height*dpr);
  if(canvas.width!==width||canvas.height!==height) {canvas.width=width;canvas.height=height;}
  const ctx=canvas.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,box.width,box.height);
  const [x0,y0,z0]=data.middle;
  const ca=Math.cos(camera.yaw),sa=Math.sin(camera.yaw),cb=Math.cos(camera.pitch),sb=Math.sin(camera.pitch);
  const scale=camera.zoom*Math.min(box.width*.87,box.height*.86)/data.span;
  const project=(x,y,z)=>{
    const dx=y-y0,dy=x0-x,dz=z-z0;
    const a=ca*dx-sa*dz,b=sa*dx+ca*dz;
    return [box.width*.5+a*scale,box.height*.50-(cb*dy-sb*b)*scale,sb*dy+cb*b];
  };
  const visual=new Map();
  const add=(xyz,idx,color)=>{
    const i=3*idx;
    const pt=project(xyz[i],xyz[i+1],xyz[i+2]);
    if(pt[0]<0||pt[0]>box.width||pt[1]<0||pt[1]>box.height) return;
    if(!visual.has(color)) visual.set(color,[]);
    visual.get(color).push(pt);
  };
  const method=data.methods[state.method], repr=data.representations[method.representation];
  const current=data.frames[frame];
  const additions=data.additionsFrom!=null && $("show-additions").checked;
  const isAdded=i=>additions && i>=data.additionsFrom;
  let visible=0;
  if(stage<=1){
    if(stage===1 && frame===data.frames.length-1){
      visible=data.pointCount;
      for(let i=0;i<visible;i++) add(data.xyz,i,isAdded(i)?"#ffd078":"#76bacc");
    } else {
      const picked=data.fusion.seek(current.end);
      for(const i of picked) if(i>=0){visible++;add(data.rawXYZ,i,isAdded(data.rawVoxel[i])?"#ffd078":stage===0?"#4e8593":"#83bfd0");}
    }
  } else {
    visible=data.pointCount;
    const showSelected=stage===3&&state.selectedCluster!==null;
    for(let i=0;i<visible;i++){
      const color=showSelected&&repr.membership[i]!==state.selectedCluster ? "#344654" : colorFor(i,repr,method);
      add(data.xyz,i,isAdded(i) ? "#ffd078" : color);
    }
  }
  for(const [color,pixels] of visual){
    ctx.beginPath();
    ctx.fillStyle=color;
    for(const [x,y,depth] of pixels){
      const size=depth>0 ? 2.2 : 1.5;
      ctx.rect(x,y,size,size);
    }
    ctx.fill();
  }
  if(data.jointIdentity && stage>=2 && $("show-graph").checked){
    const j=data.jointIdentity, line=(a,b,color)=>{
      ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.5;
      const [x,y]=project(...a),[u,v]=project(...b);ctx.moveTo(x,y);ctx.lineTo(u,v);ctx.stroke();
    };
    j.frame.points.forEach((p,i)=>{
      if(i) line(j.frame.points[i-1],p,"#7ceae1");
      if(i%4===0){
        line(p,p.map((x,k)=>x+9*j.frame.right[i][k]),"#ffbc78");
        line(p,p.map((x,k)=>x-9*j.frame.right[i][k]),"#79c1ff");
      }
    });
    const arm=data.representationAudit.arms[state.method], opts=arm?.registration;
    const variant=opts?.[Number($("template-variant").value)]??opts?.find(t=>t.selected);
    for(const slot of variant?.slots??[]){
      const [x,y]=project(...slot.center);
      ctx.beginPath();ctx.arc(x,y,slot.matched?3.8:2.4,0,2*Math.PI);
      ctx.strokeStyle="#e2da99";ctx.fillStyle="#e2da99";
      if(slot.matched) ctx.fill(); else ctx.stroke();
    }
    for(const pair of j.margins){
      pair.forEach((p,i)=>{
        const [x,y]=project(...p);
        ctx.fillStyle=i===0?"#78d8ff":"#ffb570";ctx.fillRect(x-2,y-2,4,4);
      });
    }
  }
  if(data.jointAudit?.margins.length && stage>=2 && $("show-graph").checked){
    for(const pair of data.jointAudit.margins){
      for(const [index,point] of pair.entries()){
        const [x,y]=project(...point);
        ctx.fillStyle=index===0?"#78d8ff":"#ffb570";
        ctx.beginPath();ctx.arc(x,y,4,0,2*Math.PI);ctx.fill();
        ctx.fillText(index===0?"L5":"S1",x+6,y-5);
      }
    }
  }
  const graph=sideRecoveryGraph(data)?.segments??data.graph;
  if(graph?.length && stage>=2 && $("show-graph").checked){
    ctx.strokeStyle="#b0dfb899";
    ctx.lineWidth=1;
    ctx.beginPath();
    for(let i=0;i<graph.length;i+=6){
      const [x0,y0]=project(graph[i],graph[i+1],graph[i+2]);
      const [x1,y1]=project(graph[i+3],graph[i+4],graph[i+5]);
      ctx.moveTo(x0,y0); ctx.lineTo(x1,y1);
    }
    ctx.stroke();
  }
  if(stage===0){
    ctx.strokeStyle="#5fb4c7aa";
    ctx.lineWidth=1;
    ctx.beginPath();
    for(let k=0;k<=frame;k++){
      const point=project(...data.frames[k].contact);
      if(k===0||data.frames[k-1].lane!==data.frames[k].lane) ctx.moveTo(point[0],point[1]);
      else ctx.lineTo(point[0],point[1]);
    }
    ctx.stroke();
    const plane=current.plane.map(p=>project(...p));
    ctx.beginPath();
    plane.forEach(([x,y],i)=>i===0 ? ctx.moveTo(x,y) : ctx.lineTo(x,y));
    ctx.closePath();
    ctx.fillStyle="#68e9d617";
    ctx.strokeStyle="#6ae1cbaa";
    ctx.fill(); ctx.stroke();
    ctx.fillStyle="#a6ffe7";
    for(let i=current.start;i<current.end;i++){
      const j=3*i,[x,y]=project(data.rawXYZ[j],data.rawXYZ[j+1],data.rawXYZ[j+2]);
      ctx.fillRect(x,y,3,3);
    }
    const [px,py]=project(...current.contact);
    ctx.fillStyle="#e0fff5"; ctx.beginPath();ctx.arc(px,py,4,0,Math.PI*2);ctx.fill();
  }
  if(stage===3&&!state.reference&&method.anchor?.length===3){
    const [x,y]=project(...method.anchor);
    ctx.beginPath();ctx.strokeStyle="#fff6b1";ctx.lineWidth=1.4;ctx.arc(x,y,5,0,Math.PI*2);ctx.stroke();
  }
  drawWorldLandmarks(data,data.frames[frame].sequence,stage,project,ctx);
  drawClusterLabels(ctx,project,method,box);
  ctx.font="11px Segoe UI, sans-serif";
  ctx.fillStyle="#a8bbc8";
  const x=13,y=box.height-14;
  ctx.fillRect(x,y-7,Math.min(100,20*scale),1);
  ctx.fillText("20 mm",x,y+7);
  $("model-tag").textContent=number(visible)+" 3D points"+(stage===2?" · "+number(repr.clusters)+" clusters":"");
  canvas.dataset.pointCount=visible;
}

function setLegend() {
  let list;
  if(state.stage===0) list=[["#83efd2","Image plane and current-frame points"],["#4e8593","Previously observed points"]];
  else if(state.stage===1) list=[["#83bfd0","Representative point per 1.5 mm voxel"]];
  else if(state.stage===2) list=[["#7ba7ff","Anatomical clusters"],[semantics[3],"Sacrum"],[semantics[4],"Unclustered"]];
  else if(state.reference && state.data.jointIdentity)
    list=[["#5ddeac","Jointly correct"],["#ff7384","Level mismatch"],["#ffbd77","Side mismatch"],["#c497f3","Part mismatch"],["#405065","Outside matched fixed support"]];
  else if(state.reference) list=[["#5ddeac","Correct"],["#ff7384","Wrong level"],["#d6c070","Unassigned"],["#405065","Outside evaluation domain"]];
  else list=[...levels.slice(1).map((c,i)=>[c,"L"+(i+1)]),[levels[0],"Unassigned"],[semantics[3],"Sacrum"]];
  $("legend").replaceChildren(...list.map(([color,text])=>{
    const x=document.createElement("span"), dot=document.createElement("i");
    dot.className="dot";dot.style.background=color;
    x.append(dot,document.createTextNode(text));
    return x;
  }));
}

function update(full=false) {
  if(!state.data) return;
  const {data,frame,stage}=state;
  const shot=data.frames[frame];
  $("timeline").value=frame;
  $("progress").textContent=number(frame+1)+" / "+number(data.frames.length);
  $("frame-id").textContent="Frame "+shot.sequence+" · Station "+shot.station;
  $("frame-time").textContent=shot.time.toFixed(2)+" s simulation time";
  $("frame-lane").textContent="Lane "+shot.lane;
  $("back").disabled=frame===0;
  $("forward").disabled=frame===data.frames.length-1;
  const lane=data.lanes.findIndex(l=>frame>=l.from&&frame<=l.through);
  Array.from($("lanes").children).forEach((e,i)=>e.classList.toggle("current",i===lane));
  if(full){
    $("cloud-title").textContent=stageTitles[stage];
    $("level-toggle").hidden=stage!==3;
    updateClusterControls(data.methods[state.method]);
    Array.from($("stages").children).forEach((b,i)=>b.setAttribute("aria-pressed",i===stage));
    $("reference").setAttribute("aria-pressed",Boolean(state.reference));
    $("reference").textContent=state.reference?"Hide reference":"Reference";
    $("stage-note").textContent=notes[stage]+(stage>=2?" "+methodLabels[state.method][1]+".":"");
    const d=data.methods[state.method];
    let stats=[[number(d.correct)+" / "+number(d.qualified),"Correct / eligible points"],
                 [percent(d.correct,d.qualified),"Overall accuracy"],[percent(d.correct,d.assigned),"Assigned-only accuracy"],
                 [percent(d.assigned,d.qualified),"Assignment coverage"]];
    if(d.measuredTotal!=null) stats=[[number(d.measuredAssigned)+" / "+number(d.measuredTotal),"Measured points assigned"],
                                    [percent(d.measuredAssigned,d.measuredTotal),"Measured assignment coverage"]];
    $("stats").replaceChildren(...stats.map(([v,caption])=>{
      const item=document.createElement("div"),b=document.createElement("b"),span=document.createElement("span");
      item.className="stat";b.textContent=v;span.textContent=caption;item.append(b,span);return item;
    }));
    setLegend();
  }
  drawUltrasound(); drawCloud();
}

function stop() {
  cancelAnimationFrame(state.animation);
  state.playing=false;
  state.stageEnd=0;
  $("play").textContent="▶ Play full replay";
}

function animate(now) {
  if(!state.playing||!state.data) return;
  if(!state.lastTime) state.lastTime=now;
  const elapsed=now-state.lastTime;
  if(state.stage===0){
    const stride=Math.floor(elapsed*Number($("speed").value)/1000);
    if(stride>0){
      state.lastTime=now;
      const end=state.data.frames.length-1;
      state.frame=Math.min(end,state.frame+stride);
      update();
      if(state.frame===end){state.stageEnd=now+1300;setStage(1,true);}
    }
  } else if(now>=state.stageEnd){
    if(state.stage===1){state.stageEnd=now+1450;setStage(2,true);}
    else {setStage(3,true); stop();return;}
  }
  state.animation=requestAnimationFrame(animate);
}

function reset(){
  state.camera={yaw:-.30,pitch:.19,zoom:1};
  drawCloud();
}

for(const [key,name] of Object.entries({all:"All cases",...cohorts})){
  const b=button(name,()=>{state.group=key;catalogList();});
  b.dataset.cohort=key;
  $("filter").append(b);
}
names.forEach((name,index)=>{
  const b=button(name,()=>setStage(index)), s=document.createElement("span");
  s.textContent=index+1;b.prepend(s);b.className="stage";$("stages").append(b);
});
$("total").textContent=catalog.cases.length+" cases · "+number(catalog.frameCount)+" ultrasound frames";
$("search").addEventListener("input",catalogList);
$("reconstruction").addEventListener("change",e=>state.data && loadCase(state.data.id,e.target.value));
$("show-graph").addEventListener("change",drawCloud);
$("show-additions").addEventListener("change",drawCloud);
$("decision-candidate")?.addEventListener("change",e=>previewDecisionCandidate(e.target.value));
$("method").addEventListener("change",e=>{state.method=e.target.value;state.selectedCluster=null;update(true);updateRepresentationAudit();});
$("reference").addEventListener("click",flipReference);
$("timeline").addEventListener("input",e=>seek(Number(e.target.value)));
$("back").addEventListener("click",()=>seek(state.frame-1));
$("forward").addEventListener("click",()=>seek(state.frame+1));
$("show-depth").addEventListener("change",e=>{$("depth-ruler").hidden=!e.target.checked;});
$("trapezoid").addEventListener("change",()=>state.data && drawUltrasound());
$("overlay").addEventListener("change",()=>state.data && drawUltrasound());
$("reset").addEventListener("click",reset);
$("show-levels").addEventListener("change",drawCloud);
$("play").addEventListener("click",()=>{
  if(!state.data) return;
  if(state.playing) {stop();return;}
  if(state.stage>=2||state.frame===state.data.frames.length-1) state.frame=0;
  state.stage=0;state.lastTime=0;state.playing=true;
  $("play").textContent="Ⅱ Pause";
  update(true);
  state.animation=requestAnimationFrame(animate);
});
const cloud=$("cloud");
let drag=null;
cloud.addEventListener("pointerdown",e=>{drag=[e.clientX,e.clientY];cloud.setPointerCapture(e.pointerId);});
cloud.addEventListener("pointermove",e=>{
  if(!drag) return;
  state.camera.yaw+=(e.clientX-drag[0])*.009;
  state.camera.pitch=Math.max(-1.5,Math.min(1.5,state.camera.pitch+(e.clientY-drag[1])*.009));
  drag=[e.clientX,e.clientY];drawCloud();
});
for(const event of ["pointerup","pointercancel"]) cloud.addEventListener(event,()=>{drag=null;});
cloud.addEventListener("wheel",e=>{
  e.preventDefault();state.camera.zoom=Math.max(.55,Math.min(4.5,state.camera.zoom*Math.exp(-e.deltaY*.0016)));
  drawCloud();
},{passive:false});
new ResizeObserver(drawCloud).observe(cloud);
window.addEventListener("hashchange",()=>{
  const next=location.hash.slice(1);
  if(catalog.cases.some(r=>r.id===next)) loadCase(next);
});
const initial=location.hash.slice(1);
catalogList();
loadCase(catalog.cases.find(r=>r.id===initial)?.id??"s0703");
