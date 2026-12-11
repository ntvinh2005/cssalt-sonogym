"use strict";

const $ = id => document.getElementById(id);
const palette = ["#536575", "#73afff", "#6fd2aa", "#f5c760", "#f292af", "#be9aff"];
const partColors = ["#72ccf0", "#eba256", "#9bdd9e", "#aa9de1", "#586679"];
const parts = ["TP", "SAP", "SP", "Sacrum", "Other"];
const canvas = $("cloud");
const ctx = canvas.getContext("2d");
let actor, evaluation, selected = null, ticket = 0, hits = [];
let yaw = -.40, pitch = .14, zoom = 1, drag = null;
let middle = [0, 0, 0], span = 1;

function loadFile(file, name) {
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = file;
    script.onload = () => {
      const payload = window[name];
      delete window[name];
      script.remove();
      payload ? resolve(payload) : reject(new Error(file));
    };
    script.onerror = () => {
      script.remove();
      reject(new Error(file));
    };
    document.head.append(script);
  });
}

async function selectCase(id) {
  const request = ++ticket;
  $("status").textContent = "Loading " + id + "…";
  $("open-evaluator").checked = false;
  $("eval").hidden = true;
  $("oracle").value = "";
  evaluation = null;
  try {
    const data = await loadFile(`cases/${id}-actor.js`, "SONO_ACTOR");
    if (request !== ticket) return;
    if (data.id !== id) throw new Error("case ID");
    actor = data;
    selected = null;
    const rows = [new Option("All clusters", "")];
    for (const c of actor.clusters) {
      rows.push(new Option(`${parts[c.part]} · ${c.level ? "L"+c.level : "unassigned"} · #${c.id}`, c.id));
    }
    $("cluster").replaceChildren(...rows);
    $("status").textContent = `${id} · ${data.cohort} · ${data.vertex.length.toLocaleString()} measured vertices`;
    middle = data.center;
    span = data.span;
    history.replaceState(null, "", "#"+id);
    reset();
    detail();
  } catch (error) {
    $("status").textContent = "Case files unavailable. Extract the complete ZIP and reopen this page.";
    console.error(error);
  }
}

async function loadEvaluator() {
  $("eval").hidden = true;
  evaluation = null;
  if (!$("open-evaluator").checked || !actor) { detail(); paint(); return; }
  const id = actor.id;
  try {
    const data = await loadFile(`cases/${id}-evaluator.js`, "SONO_EVALUATOR");
    if (!$("open-evaluator").checked || actor.id !== id || data.id !== id) return;
    evaluation = data;
    $("eval").hidden = false;
    detail();
    paint();
  } catch (error) {
    $("open-evaluator").checked = false;
    $("status").textContent = "Evaluator data are unavailable for "+id;
    console.error(error);
  }
}

function pick(id) {
  selected = id;
  $("cluster").value = id === null ? "" : String(id);
  detail();
  paint();
}

function detail() {
  const list = $("details");
  list.replaceChildren();
  const row = actor?.clusters.find(c => c.id === selected);
  if (!row) return;
  const info = [["ID", row.id], ["Part", parts[row.part]], ["A1 level", row.level ? "L"+row.level : "Unassigned"],
    ["Geometric side", row.side || "Unresolved"], ["Measured points", row.point_count],
    ["E0 / E1 / E2 degree", row.degree.join(" / ")]];
  const ref = evaluation?.clusters[row.id];
  const percent = x => x == null ? "Unavailable" : (100*x).toFixed(1)+"%";
  const mm = x => x == null ? "Unavailable" : x.toFixed(2)+" mm";
  if (ref) {
    info.push(["Reference", ref.association || "Unresolved"], ["Purity", percent(ref.purity)],
      ["Coverage", percent(ref.coverage)], ["Center displacement", mm(ref.geometry?.position_error_mm)],
      ["Longitudinal bias", mm(ref.geometry?.displacement[0])], ["Lateral bias", mm(ref.geometry?.displacement[1])],
      ["Posterior-depth bias", mm(ref.geometry?.displacement[2])], ["Substantial fragments", ref.fragment_count ?? "Unavailable"],
      ["Owner qualification", ref.qualified.replaceAll("_", " ")]);
  }
  for (const [term,value] of info) {
    const dt = document.createElement("dt"), dd = document.createElement("dd");
    dt.textContent = term;
    dd.textContent = value;
    list.append(dt, dd);
  }
}

function idColor(i) { return i < 0 ? "#506471" : `hsl(${i*137.508%360} 72% 67%)`; }
function reset() { yaw = -.40; pitch = .14; zoom = 1; paint(); }

function paint() {
  if (!actor) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(width*dpr) || canvas.height !== Math.round(height*dpr)) {
    canvas.width = Math.round(width*dpr);
    canvas.height = Math.round(height*dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const size = Math.min(width, height)*.84/span*zoom;
  const ca = Math.cos(yaw), sa = Math.sin(yaw), cb = Math.cos(pitch), sb = Math.sin(pitch);
  function project(x,y,z) {
    const dx = y-middle[1], dy = middle[0]-x, dz = z-middle[2];
    const a = ca*dx-sa*dz, b = sa*dx+ca*dz;
    return [width*.5+size*a, height*.5-size*(cb*dy-sb*b)];
  }
  const bins = new Map();
  function dots(flat, colors, radius) {
    bins.clear();
    for (let j=0; j<flat.length; j+=3) {
      const color = colors(j/3);
      if (!color) continue;
      const p = project(flat[j], flat[j+1], flat[j+2]);
      if (!bins.has(color)) bins.set(color, []);
      bins.get(color).push(p);
    }
    for (const [color, locations] of bins) {
      ctx.fillStyle = color;
      ctx.beginPath();
      for (const [x,y] of locations) ctx.rect(x,y,radius,radius);
      ctx.fill();
    }
  }
  function line(a,b,color,width=1) {
    ctx.strokeStyle=color;
    ctx.lineWidth=width;
    ctx.beginPath();
    ctx.moveTo(...project(...a));
    ctx.lineTo(...project(...b));
    ctx.stroke();
  }
  function box(bounds, color) {
    const corners = Array.from({length:8}, (_,i) => bounds[0].map((_,j) => bounds[(i>>j)&1][j]));
    for (let i=0; i<8; i++) for (let j=0; j<3; j++) if (!(i&(1<<j))) line(corners[i],corners[i|(1<<j)],color,1.25);
  }

  const ref = evaluation;
  if (ref && $("full").checked) dots(ref.full, () => "#3c5868", 1.45);
  if (ref && $("visible").checked) dots(ref.visible, () => "#6a9c9c", 1.55);
  const mode = $("colors").value;
  if ($("cloud-on").checked) dots(actor.xyz, i => {
    if (selected !== null && actor.membership[i] !== selected) return "#374a55";
    if (mode === "A1") return palette[actor.level[i]];
    if (mode === "semantic") return partColors[actor.semantic[i]];
    if (mode === "membership") return idColor(actor.membership[i]);
    return "#8db7c5";
  }, 1.9);

  const overlay = ref && $("oracle").value;
  if (overlay === "correctness") dots(actor.xyz, i => {
    if (actor.membership[i] < 0 || (selected !== null && actor.membership[i] !== selected) || ref.agreement[i] < 0) return;
    return ref.agreement[i] ? "#35dca1" : "#ff8177";
  }, 2.3);
  else if (overlay) {
    dots(actor.xyz, i => {
      if (selected !== null && actor.membership[i] !== selected) return;
      return overlay === "groups" ? idColor(ref.maps.groups[i]) : palette[ref.maps[overlay][i]];
    }, 2.3);
  }
  const byId = new Map(actor.clusters.map(c => [c.id, c]));
  const chosen = byId.get(selected);
  const diagnostic = chosen && ref?.clusters[selected];
  if (ref && $("ref").checked) dots(actor.xyz, i => ref.truth[i] >= 0 ? idColor(ref.truth[i]) : undefined, 2.0);
  if (diagnostic && $("missing").checked) {
    dots(actor.xyz, i => ref.truth[i] === diagnostic.reference_index && actor.membership[i] !== selected ? "#ffde96" : undefined, 3.0);
  }
  if ($("graph").value) {
    for (const [i,j] of actor.edges[$("graph").value]) {
      const highlighted = i === selected || j === selected;
      line(byId.get(i).world, byId.get(j).world, highlighted ? "#c0f5de" : "#53748588", highlighted ? 1.8 : .75);
    }
  }
  if (diagnostic?.geometry) {
    const g = diagnostic.geometry;
    if ($("bias").checked) {
      line(chosen.world,g.reference_world,"#ffd99b",2.2);
      const [x,y] = project(...g.reference_world);
      ctx.fillStyle = "#ffd99b";
      ctx.fillRect(x-3,y-3,6,6);
    }
    if ($("extents").checked) {
      box(g.world_extent, "#a1e5ff");
      box(g.reference_world_extent, "#ffd99b");
    }
  }
  hits = actor.clusters.map(c => [c, project(...c.world)]);
  if ($("centers").checked) for (const [c,[x,y]] of hits) {
    ctx.fillStyle = c.id === selected ? "#fff7d0" : partColors[c.part];
    ctx.beginPath();
    ctx.arc(x,y,c.id === selected ? 5 : 2.7,0,2*Math.PI);
    ctx.fill();
    if (c.id === selected) {
      ctx.font = "bold 13px system-ui";
      ctx.fillText(`${parts[c.part]} · ${c.level ? "L"+c.level : "unassigned"} · #${c.id}`, x+8,y-5);
    }
  }
  const legend = $("legend");
  legend.replaceChildren();
  const entries = overlay === "correctness" ? [["Agrees", "#35dca1"], ["Disagrees", "#ff8177"]] :
    (overlay === "groups" || mode === "membership" && !overlay) ? [["Colors identify separate groups", "#91d4df"]] :
    mode === "semantic" && !overlay ? parts.map((p,i) => [p,partColors[i]]) :
    palette.map((c,i) => [i ? "L"+i : "Unassigned",c]);
  for (const [name,color] of entries) {
    const tag = document.createElement("span");
    tag.textContent = "● "+name;
    tag.style.color = color;
    legend.append(tag);
  }
}
$('case').addEventListener("change", e => selectCase(e.target.value));
$('cluster').addEventListener("change", e => pick(e.target.value === "" ? null : Number(e.target.value)));
$('open-evaluator').addEventListener("change", loadEvaluator);
$('reset').addEventListener("click", reset);
for (const id of ["cloud-on","colors","centers","graph","full","visible","ref","missing","bias","extents","oracle"]) $(id).addEventListener("change",paint);
canvas.addEventListener("pointerdown", e => {canvas.setPointerCapture(e.pointerId); drag=[e.offsetX,e.offsetY,yaw,pitch];});
canvas.addEventListener("pointermove", e => {
  if (!drag) return;
  yaw=drag[2]+(e.offsetX-drag[0])*.009;
  pitch=Math.max(-1.5,Math.min(1.5,drag[3]+(e.offsetY-drag[1])*.009));
  paint();
});
canvas.addEventListener("pointerup", e => {
  if (!drag) return;
  if (Math.hypot(e.offsetX-drag[0],e.offsetY-drag[1])<4) {
    let closest = 14, id = null;
    for (const [c,[x,y]] of hits) {
      const d=Math.hypot(e.offsetX-x,e.offsetY-y);
      if (d<closest) {closest=d; id=c.id;}
    }
    pick(id);
  }
  drag=null;
});
canvas.addEventListener("pointercancel", () => {drag=null;});
canvas.addEventListener("wheel", e => {e.preventDefault();zoom=Math.max(.35,Math.min(6,zoom*Math.exp(-e.deltaY*.001)));paint();},{passive:false});
new ResizeObserver(paint).observe(canvas);
for (const c of SONO_CASES) $("case").append(new Option(`${c.id} · ${c.cohort}`, c.id));
const initial = location.hash.slice(1);
$("case").value = SONO_CASES.some(c=>c.id===initial) ? initial : "s1405";
selectCase($("case").value);
