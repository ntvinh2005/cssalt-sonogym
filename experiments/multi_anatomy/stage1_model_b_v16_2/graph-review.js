"use strict";

(() => {
  const panel=document.createElement("fieldset");
  panel.innerHTML=`<legend>V16.2 graph</legend>
    <label>Point map <select id="v162-map"><option value="">A1</option>
      <option value="V162-R1">R1 geometric forest</option><option value="V162-R2">R2 learned forest</option>
      <option value="V162-R3">R3 global</option><option value="V162-R4" selected>R4 final</option>
      <option value="relative">R3 relative components and slots</option></select></label>
    <label>Learned edges <select id="v162-edges"><option value="">Off</option>
      <option value="signed">Signed offset and confidence</option><option value="forest">Forest disposition</option></select></label>
    <label><input type="checkbox" id="v162-sacrum"> Measured Sacrum support</label>
    <label>Inspect edge <select id="v162-edge"></select></label>
    <p id="v162-result"></p><p id="v162-anchor-status"></p><dl id="v162-node"></dl><dl id="v162-edge-detail"></dl>
    <details id="v162-feature-list" hidden><summary>Measured edge features</summary><dl id="v162-features"></dl></details>`;
  $("open-evaluator").parentElement.before(panel);
  const oracle=document.createElement("label");
  oracle.innerHTML=`V16.2 overlay <select id="v162-oracle"><option value="">Off</option>
    <option value="damage">A1 → R4 gained and damaged points</option>
    <option value="reference">Reference levels</option><option value="ideal">R3 ideal translations</option></select>`;
  $("eval").append(oracle);
  const info=(target, rows) => {
    target.replaceChildren();
    for (const [name,value] of rows) {
      const dt=document.createElement("dt"), dd=document.createElement("dd");
      dt.textContent=name;
      dd.textContent=value;
      target.append(dt,dd);
    }
  };
  const signed=d=>d>0 ? "+"+d : String(d);
  const pct=p=>(p*100).toFixed(1)+"%";
  const prediction=p=>p.indexOf(Math.max(...p))-4;
  const color=d=>d===0 ? "#6bd7ad" : d<0 ? "#85afff" : "#ffc480";
  function edgeChanged() {
    const index=$("v162-edge").value;
    const data=actor?.v162;
    $("v162-feature-list").hidden=!data || index==="";
    if (!data || index==="") {
      $("v162-edge-detail").replaceChildren();
      $("v162-features").replaceChildren();
      return;
    }
    const g=data.predictions.geometric[index], p=data.predictions.learned[index];
    const [i,j]=data.edges[index];
    const slots=data.relative["V162-R3"];
    const a=slots[i],b=slots[j];
    const global=a && b && a[0]===b[0] ? signed(b[1]-a[1]) : "Unresolved";
    const rows=[["Geometric offset",signed(prediction(g))+" · "+pct(Math.max(...g))],
                ["Learned offset",signed(prediction(p))+" · "+pct(Math.max(...p))],
                ["Forest",data.rejection[index]],["Global offset",global]];
    if (evaluation?.v162) {
      const d=evaluation.v162.offsets[index];
      rows.push(["Reference (evaluator)",d===null?"Unavailable":signed(d)]);
    }
    for (let k=0;k<9;k++) rows.push(["P("+signed(k-4)+") · geometric / learned",pct(g[k])+" / "+pct(p[k])]);
    info($("v162-edge-detail"),rows);
    info($("v162-features"),data.features[index].map((v,k)=>[data.feature_names[k],Number(v).toFixed(3)]));
  }

  window.SONO_GRAPH={
    caseChanged() {
      const data=actor.v162;
      $("v162-edge").replaceChildren(new Option("Select edge",""),
         ...data.edges.map(([a,b],i)=>new Option(`#${a} → #${b}`,i)));
      $("v162-oracle").value="";
      $("v162-result").textContent=`${data.solver.decoder} · solver status ${data.solver.status} · ${data.outcome}`;
      const valid=data.anchors.filter(a=>a.valid);
      $("v162-anchor-status").textContent=valid.length ?
        "Sacrum edge positions "+valid.map(a=>Number(a.s).toFixed(1)+" mm").join(", ") :
        "No valid measured Sacrum anchor";
      edgeChanged();
      paint();
    },
    nodeChanged(row) {
      const data=actor?.v162;
      if (!data || !row) { $("v162-node").replaceChildren(); return; }
      const slot=data.relative["V162-R3"][row.id];
      const first=actor.membership.indexOf(row.id);
      const level=data.levels["V162-R4"][first];
      const rel=slot ? "Component "+(slot[0]+1)+", slot "+slot[1] : "Unresolved";
      const edge=data.edges.findIndex(([i,j])=>i===row.id||j===row.id);
      const relFeatures=edge<0 ? null : data.features[edge];
      const reliability=edge<0 ? "Unavailable" : relFeatures[data.edges[edge][0]===row.id ? 24 : 25].toFixed(3);
      info($("v162-node"),[["Measured reliability",reliability],["R3 relative",rel],
                          ["R4 level",level ? "L"+level : "Unassigned"],
                          ["R3 source",data.solver.decoder],
                          ["MILP optimum",data.solver.certified ? "Certified" : "Uncertified"]]);
    },
    draw({line,dots,ctx,project}) {
      const data=actor?.v162;
      if (!data) return;
      const inspected=$("v162-edge").value;
      const map=$("v162-map").value;
      const edges=$("v162-edges").value;
      const byId=new Map(actor.clusters.map(c=>[c.id,c]));
      const only=i=>selected===null||actor.membership[i]===selected;
      if ($("cloud-on").checked && map==="relative") {
        const relative=data.relative["V162-R3"];
        dots(actor.xyz,i=>{
          const r=relative[actor.membership[i]];
          return only(i) ? idColor(r ? 5*r[0]+r[1] : -1) : undefined;
        },2);
      } else if ($("cloud-on").checked && data.levels[map]) {
        dots(actor.xyz,i=>only(i)?palette[data.levels[map][i]]:undefined,2);
      }
      if (edges || inspected!=="") for (let k=0;k<data.edges.length;k++) {
        const [i,j]=data.edges[k];
        const active=String(k)===inspected;
        if (!edges&&!active) continue;
        const p=data.predictions.learned[k];
        const status=data.rejection[k];
        const tint=edges==="forest" && status!=="accepted" ? "#d7756e" : color(prediction(p));
        ctx.globalAlpha=active?1:Math.max(.18,Math.max(...p)*.68);
        line(byId.get(i).world,byId.get(j).world,tint,active?3.:1.);
        ctx.globalAlpha=1.;
      }
      if ($("v162-sacrum").checked) {
        const support=new Set(data.anchors.filter(a=>a.valid).flatMap(a=>a.vertices));
        dots(actor.xyz,i=>support.has(i)?"#ffca69":undefined,2.5);
      }
      const ref=evaluation?.v162;
      const mode=$("v162-oracle").value;
      if (ref&&mode==="damage") {
        dots(actor.xyz,i=>ref.gained[i]?"#69f1b6":ref.damaged[i]?"#ff665f":undefined,3);
      } else if (ref&&mode==="reference") {
        dots(actor.xyz,i=>only(i)?palette[ref.reference_level[i]]:undefined,2.4);
      } else if (ref&&mode==="ideal") {
        dots(actor.xyz,i=>only(i)?palette[ref.ideal["V162-R3"][i]]:undefined,2.4);
      }
      if (inspected!=="") {
        const [i,j]=data.edges[Number(inspected)];
        const a=project(...byId.get(i).world),b=project(...byId.get(j).world);
        ctx.fillStyle="#ffe7b4";
        ctx.font="bold 12px system-ui";
        ctx.fillText(signed(prediction(data.predictions.learned[inspected])),(a[0]+b[0])/2,(a[1]+b[1])/2-5);
      }
      edgeChanged();
    }
  };
  for (const id of ["v162-map","v162-edges","v162-sacrum","v162-edge","v162-oracle"]) $(id).addEventListener("change",paint);
  if (actor?.v162) window.SONO_GRAPH.caseChanged();
})();
