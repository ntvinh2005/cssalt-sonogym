"use strict";

(() => {
  const base = window.SONO_GRAPH;
  const panel = document.createElement("fieldset");
  panel.innerHTML = `<legend>V16.3 anatomical optimization</legend>
    <label>Numbering <select id="v163-map"></select></label>
    <label>Relative solution <select id="v163-relative"></select></label>
    <label><input type="checkbox" id="v163-groups"> Color by relative component and slot</label>
    <label>Relationships <select id="v163-edges">
      <option value="">Off</option><option value="all">E2 · signed offset and confidence</option>
      <option value="status">Active and inactive</option><option value="inversions">Original ordering violations</option>
    </select></label>
    <label><input type="checkbox" id="v163-sacrum"> Measured Sacrum support</label>
    <label>Component <select id="v163-component"></select></label>
    <p id="v163-solver"></p><dl id="v163-component-detail"></dl><dl id="v163-node"></dl>
    <p id="v163-edge-status"></p>`;
  $("v162-map").closest("fieldset").before(panel);
  const evaluator = document.createElement("label");
  evaluator.innerHTML = `V16.3 overlay <select id="v163-oracle"><option value="">Off</option>
    <option value="damage">A1 → H4 gained and damaged</option>
    <option value="preserved">Preserved A1-correct points</option>
    <option value="ideal">Ideal translation of selected relative solution</option></select>`;
  $("eval").append(evaluator);
  const names = {
    "V163-H0": "A1", "V163-H1-R3": "V16.2 R3 · graph",
    "V163-H1-R4": "V16.2 R4 · final", "V163-H2": "V16.3 H2 · hard ordering",
    "V163-H3": "V16.3 H3 · selective edges", "V163-H4": "V16.3 H4 · final"
  };
  const key = (i,j) => i < j ? `${i},${j}` : `${j},${i}`;
  const source = () => actor?.v163?.constrained[$("v163-relative").value];
  const options = (element, values, desired) => {
    element.replaceChildren(...values.map(([value,label]) => new Option(label,value)));
    if (values.some(([value]) => value === desired)) element.value = desired;
  };
  const info = (element, rows) => {
    element.replaceChildren();
    for (const [label,value] of rows) {
      const term = document.createElement("dt"), detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = value;
      element.append(term,detail);
    }
  };

  function describe() {
    const r = source(), data = actor?.v163;
    if (!r || !data) return;
    const component = r.components[Number($("v163-component").value)-1];
    const solved = r.solver.certified && (r.solver.incumbent_admissible ?? true);
    const gaps = r.solver.gap === null ? "" : ` · gap ${(100*Math.max(0,r.solver.gap)).toFixed(2)}%`;
    $("v163-solver").textContent = `${r.solver.decoder} · ${solved ? "certified admissible optimum" :
      r.solver.incumbent_admissible ? "admissible principal incumbent" : "principal incumbent unavailable or rejected"}${gaps}
      · H4 uses ${data.selected_graph} · ${data.outcome}`;
    info($("v163-component-detail"), component ? [
      ["Nodes and active edges",`${Object.keys(component.nodes).length} · ${component.active_edges.length}`],
      ["Span and occupied slots",`${component.span} · ${component.slots.join(", ")}`],
      ["Legal starts",component.starts.map(a=>`L${a.start}`).join(", ")],
      ["Admissible measured starts",component.starts.filter(a=>a.passed.length).map(a=>`L${a.start}`).join(", ") || "None"],
      ["Chosen measured start",component.selected ? `L${component.selected}` : "Abstained"],
      ["Measured support",`${component.point_support} points · ${component.bridges.length} bridge edges`],
      ["Residuals by start",component.starts.map(a=>`L${a.start} [${a.residuals.map(x=>x===null?"—":x.toFixed(2)).join(", ")}]`).join(" · ")]
    ] : []);
    const row = selected === null ? null : data.nodes[selected];
    if (row) {
      const i = r.components.findIndex(c=>Object.hasOwn(c.nodes,selected));
      const value = (data.maps[$("v163-map").value] || data.maps["V163-H4"])[actor.membership.indexOf(selected)];
      info($("v163-node"), [
        ["Measured track",row.track || "Unknown"],["Corrected longitudinal position",row.s_common.toFixed(2)+" mm"],
        ["Reliability and support",row.reliability.toFixed(3)+" · "+row.point_count+" points"],
        ["Relative assignment",i<0 ? "Unresolved" : `Component ${i+1} · slot ${r.components[i].nodes[selected]}`],
        ["Displayed level",value ? `L${value}` : "Unassigned"]
      ]);
    } else $("v163-node").replaceChildren();
    const edge = $("v162-edge").value;
    if (edge!=="") {
      const [i,j] = actor.v162.edges[edge];
      const location = [i,j].map(n=>r.components.findIndex(c=>Object.hasOwn(c.nodes,n)));
      const active = r.active_edges.some(([a,b])=>key(a,b)===key(i,j));
      const removed = r.removed_edges.some(([a,b])=>key(a,b)===key(i,j));
      const p = actor.v162.predictions.learned[edge];
      $("v163-edge-status").textContent = `#${i} → #${j} · ${active ? "active" : removed ? "deactivated" : "inactive"}
        · components ${location.map(n=>n<0?"unresolved":n+1).join(" / ")}
        · offset ${p.indexOf(Math.max(...p))-4} at ${(100*Math.max(...p)).toFixed(1)}%`;
    } else $("v163-edge-status").textContent = "";
  }

  function refreshGroups() {
    options($("v163-component"), [["","Whole graph"],...(source()?.components || []).map((c,i)=>
      [String(i+1),`Component ${i+1} · ${Object.keys(c.nodes).length} nodes`])], "");
  }

  window.SONO_GRAPH = {
    caseChanged() {
      base.caseChanged();
      const d = actor.v163;
      options($("v163-map"),Object.keys(d.maps).map(a=>[a,names[a]]),"V163-H4");
      options($("v163-relative"),Object.keys(d.constrained).map(a=>[a,names[a]]),d.selected_graph);
      $("v162-map").value = "";
      $("v163-oracle").value = "";
      refreshGroups();
      describe();
      paint();
    },
    nodeChanged(row) { base.nodeChanged(row); describe(); },
    draw(api) {
      base.draw(api);
      const d = actor?.v163, r = source();
      if (!r || !d) return;
      const {line,dots,ctx} = api;
      const byId = new Map(actor.clusters.map(c=>[c.id,c.world]));
      const chosen = $("v163-component").value;
      const slots = new Map(r.components.flatMap((c,k)=>Object.entries(c.nodes).map(([id,slot])=>[+id,[k+1,slot]])));
      const mode = $("v163-edges").value;
      const point = d.maps[$("v163-map").value] || d.maps["V163-H4"];
      const only = id => (selected===null || id===selected) && (!chosen || slots.get(id)?.[0]===+chosen);
      if ($("cloud-on").checked && $("v162-map").value==="") {
        dots(actor.xyz,i=>{
          const id = actor.membership[i], relative = slots.get(id);
          if (!only(id)) return undefined;
          return $("v163-groups").checked ?
            idColor(relative ? 5*relative[0]+relative[1] : -1) : palette[point[i]];
        },2);
      }
      const active = new Set(r.active_edges.map(e=>key(...e)));
      if (mode==="inversions") {
        for (const v of d.original_violations) {
          for (let k=1;k<v.path.length;k++) line(byId.get(v.path[k-1]),byId.get(v.path[k]),"#ff8c75",1.4);
          line(...v.nodes.map(i=>byId.get(i)),"#ffe28a",2.1);
        }
      } else if (mode) {
        actor.v162.edges.forEach(([i,j],k)=>{
          if (chosen && ![i,j].some(n=>slots.get(n)?.[0]===+chosen)) return;
          const p = actor.v162.predictions.learned[k];
          const confidence = Math.max(...p), offset = p.indexOf(confidence)-4;
          const kept = active.has(key(i,j));
          ctx.globalAlpha = Math.max(.22,confidence*.8);
          const color = offset===0 ? "#6bd7ad" : offset<0 ? "#85afff" : "#ffc480";
          line(byId.get(i),byId.get(j),mode==="status" ? (kept ? "#6be6be" : "#d88073") : color,kept?1.8:1);
          ctx.globalAlpha = 1;
        });
      }
      if ($("v163-sacrum").checked) {
        const indices = new Set(actor.v162.anchors.filter(a=>a.valid).flatMap(a=>a.vertices));
        dots(actor.xyz,i=>indices.has(i)?"#ffca69":undefined,2.5);
      }
      const ref = evaluation?.v163, truth = $("v163-oracle").value;
      if (ref && truth==="damage") dots(actor.xyz,i=>ref.gained[i]?"#69f1b6":ref.damaged[i]?"#ff665f":undefined,3);
      if (ref && truth==="preserved") dots(actor.xyz,i=>ref.preserved[i]?"#69f1b6":undefined,3);
      const levels = ref?.ideal[$("v163-relative").value];
      if (truth==="ideal" && levels) dots(actor.xyz,i=>only(actor.membership[i])?palette[levels[i]]:undefined,2.5);
      describe();
    }
  };
  $("v163-relative").addEventListener("change",()=>{ refreshGroups(); paint(); });
  $("v163-map").addEventListener("change",()=>{ $("v162-map").value = ""; paint(); });
  for (const id of ["v163-component","v163-groups","v163-edges","v163-sacrum","v163-oracle"]) {
    $(id).addEventListener("change",paint);
  }
  if (actor?.v163) window.SONO_GRAPH.caseChanged();
})();
