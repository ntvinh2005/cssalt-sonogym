"use strict";
(() => {
  const data = window.SONO_V34_COUNTING;
  const get = key => document.querySelector("#v34-" + key);
  const dialog = get("counting");
  const cases = get("case");
  const arms = get("arm");
  const model = get("model");
  const slider = get("frame");
  const overlay = get("overlay");
  const reference = get("reference");
  let evalData = null;
  let loadVersion = 0;

  const options = (element, items) => {
    element.replaceChildren(...items.map(([id, title]) => new Option(title, id)));
  };
  const title = {robot: "Executed transverse sweep", transverse: "Virtual transverse sweep",
                 longitudinal: "Virtual longitudinal control", dense: "Virtual high-density transverse sweep"};

  const current = () => data[cases.value]?.[arms.value];
  function trajectory(scan, i, tracks) {
    const canvas = get("path");
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const extent = scan.frames.map(row => [-row.pose[0], row.pose[1]]);
    const min = [Math.min(...extent.map(p => p[0])), Math.min(...extent.map(p => p[1]))];
    const max = [Math.max(...extent.map(p => p[0])), Math.max(...extent.map(p => p[1]))];
    const scale = (s, a, b) => (s-a) / Math.max(b-a, 4);
    const xy = p => [24 + 403 * scale(p[0],min[0],max[0]), 175 - 150 * scale(p[1],min[1],max[1])];
    for (const [k,p] of extent.entries()) {
      const [x,y] = xy(p);
      const prior = extent[k-1];
      if (prior && scan.frames[k].lane === scan.frames[k-1].lane && Math.abs(p[0]-prior[0]) <= 7.5) {
        ctx.strokeStyle = "#5a879b";
        ctx.beginPath();
        ctx.moveTo(...xy(prior));
        ctx.lineTo(x,y);
        ctx.stroke();
      }
      ctx.fillStyle = k === i ? "#f0f7ff" : "#77bad0";
      ctx.fillRect(x-2,y-2,k===i?7:4,k===i?7:4);
    }
    for (const t of tracks) {
      ctx.fillStyle = reference.checked ? "#f7b969" : "#6fe3aa";
      for (const pos of t.frames) {
        if (pos >= extent.length) continue;
        const [x,y] = xy(extent[pos]);
        ctx.beginPath();
        ctx.arc(x,y,5,0,Math.PI*2);
        ctx.fill();
      }
    }
    ctx.fillStyle = "#cbdde5";
    ctx.fillText("Caudal",18,193);
    ctx.fillText("Cranial",391,193);
  }

  function draw() {
    const scan = current();
    if (!scan) return;
    const i = Number(slider.value);
    const frame = scan.frames[i];
    const selected = scan.models[model.value];
    const predicted = selected?.predictions[i];
    const caseEntry = reference.checked ? evalData : null;
    const oracle = caseEntry?.oracle?.O3;
    const truth = caseEntry?.frames[i];
    const t = selected?.tracks.find(track => track.frames.includes(i));
    const n = selected?.assignments[i];
    get("image").src = frame.image;
    get("index").value = (i + 1) + " / " + scan.frames.length;
    get("pose").textContent = "Registered image origin " + frame.pose.map(v=>v.toFixed(1)).join(", ")
      + " mm · pass " + (frame.lane + 1) + " · measured image plane " + frame.plane.toFixed(1) + "°";
    get("classifier").textContent = predicted ? ["Sacrum","Gap","Bone"].map((k,p)=> k + " "
      + (100*predicted[p]).toFixed(1) + "%").join(" · ") : "No C3 prediction for this observation";
    const countLabels = ["","L5–S1","L4–L5","L3–L4","L2–L3","L1–L2"];
    const countStatus = n ? countLabels[n] : "absolute count unresolved";
    const alternatives = t?.ordinal_hypotheses.map(k => countLabels[k]).filter(Boolean);
    get("count").textContent = t ? ("Gap track " + t.relative_track + " · " + countStatus
      + " · " + (t.frames.length-1) + " additional observations"
      + (n ? "" : " · " + t.absolute_reason.replaceAll("_"," ")
         + (alternatives.length ? " · possible " + alternatives.join(", ") : ""))) :
      (n ? "Sequential count " + countLabels[n] : "No emitted gap count");
    get("qualified").hidden = !truth;
    if (truth) {
      get("qualified").textContent = "Evaluator event " + truth.label + " · visible first-interface columns "
        + truth.first_hit_columns + " · verified-anchor oracle count " + (oracle?.assignments[i] || "unresolved");
    }
    overlay.hidden = !truth;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0,0,150,200);
    ctx.strokeStyle = "#ffc570";
    for (const [row,col] of truth?.windows || []) {
      ctx.beginPath();
      ctx.arc(col,row,4,0,Math.PI*2);
      ctx.stroke();
    }
    trajectory(scan,i,caseEntry && oracle ? oracle.tracks : selected?.tracks || []);
  }

  function changeArm() {
    const scan = current();
    if (!scan) return;
    options(model, Object.keys(scan.models).map(key => [key,key]).concat(
      Object.keys(scan.models).length?[]:[["","Acquisition only"]]));
    slider.max = scan.frames.length - 1;
    slider.value = 0;
    changeReference();
  }
  function changeCase() {
    options(arms,Object.keys(data[cases.value]).map(key => [key,title[key]]));
    changeArm();
  }
  function changeReference() {
    evalData = null;
    const version = ++loadVersion;
    if (reference.checked && current()?.evaluation) {
      const script = document.createElement("script");
      script.src = current().evaluation;
      script.addEventListener("load",() => {
        if (version === loadVersion) { evalData = window.SONO_V34_EVALUATION; draw(); }
        script.remove();
      });
      document.head.append(script);
    }
    draw();
  }

  get("open").addEventListener("click",() => {
    const selectedCase = window.location.hash.slice(1).split(/[/?]/)[0];
    if (data[selectedCase]) { cases.value = selectedCase; changeCase(); }
    dialog.showModal();
  });
  get("repair").addEventListener("click",async () => {
    dialog.close();
    await loadCase(cases.value, "V34-Repair");
    const selected = document.querySelector("#method");
    if ([...selected.options].some(o => o.value === "V34-C3-Supported")) {
      selected.value = "V34-C3-Supported";
      selected.dispatchEvent(new Event("change"));
    }
  });
  for (const [element, event, fn] of [[cases,"change",changeCase],[arms,"change",changeArm],
    [model,"change",draw],[slider,"input",draw],[reference,"change",changeReference]]) {
    element.addEventListener(event,fn);
  }
  options(cases,Object.keys(data).sort().map(key => [key,key]));
  if (cases.options.length) changeCase();
  else get("open").hidden = true;
})();
