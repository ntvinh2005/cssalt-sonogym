"use strict";
(() => {
  const base=window.SONO_GRAPH, panel=document.createElement("fieldset");
  panel.innerHTML=`<legend>V16.4 candidate selection</legend>
    <label>Measured map <select id="v164-map"></select></label>
    <label>Candidate <select id="v164-candidate"></select></label>
    <dl id="v164-detail"></dl>`;
  $("v163-map").closest("fieldset").before(panel);
  const evaluator=document.createElement("label");
  evaluator.innerHTML=`V16.4 evaluator <select id="v164-evaluator">
    <option value="">Off</option><option value="candidate">Actual gain and damage</option>
    <option value="ref">Reference levels</option><option value="0">Zero-damage oracle</option>
    <option value="100">99% preservation oracle</option>
    <option value="unconstrained">Unconstrained candidate oracle</option>
    </select></label>`;
  $("eval").append(evaluator);
  const names={"V164-P0":"P0 · exact A1","V164-P1a":"P1a · S2 top candidate",
    "V164-P1b":"P1b · archived replacement","V164-P2":"P2 · conservative acceptance"};
  const fmt = v=>v===null || v===undefined ? "Unavailable" : Number(v).toFixed(3);
  const view = () => {
    const d=actor?.v164;
    return d?.candidates.find(v=>v.identity===Number($("v164-candidate").value));
  };
  function details() {
    const c=view(), d=actor?.v164;
    if (!c || !d) return;
    const ids=[...new Set(c.provenance.map(p=>p.family))];
    const source=c.provenance.map(p=>p.source).filter(Boolean);
    const solvers=[...new Set(c.provenance.filter(p=>p.solver).map(p=>
      `${p.family} · ${p.solver.decoder} · ${p.solver.certified ? "certified" : "uncertified"}`))];
    const risk=d.p2[c.identity], ml=c.comparison, selected=Object.entries(d.decisions)
      .filter(([,x])=>x.id===c.identity).map(([key,x])=>`${names[key]} (${x.why})`);
    const rows=[
      ["Candidate origin",ids.join(", ") + (source.length ? " · "+[...new Set(source)].join(", ") : "")],
      ["H3 availability",d.h3_available?"Available":"Unavailable"],
      ["Solver",solvers.join(" / ") || "Archived A1"],
      ["S2 rank and score",`${c.rank ?? "—"} · ${fmt(c.score)}`],
      ["Changed measured vertices",c.changed],
      ["Previously assigned changed",c.reassigned],
      ["Previously unresolved filled",c.filled],
      ["Anchor gain on shared support",ml?.anchor_gains.map(fmt).join(", ") || "Unavailable"],
      ["Change in mean signed relation probability",fmt(ml?.mean_edge_probability_change)],
      ["Estimated gain","No fitted estimator"],
      ["Measured damage upper bound",risk?.damage_upper_bound_measured ?? "Unavailable"],
      ["P2 acceptance score",fmt(risk?.score)],
      ["P2 evidence assessment",risk?.reason || "Unavailable"],
      ["Selected by",selected.join(" / ") || "No measured policy"]
    ];
    const ref=evaluation?.v164, v=$("v164-evaluator").value;
    if (ref) {
      const score=ref.utilities[c.identity];
      rows.push(["Actual gain and damage",`${score.gained} gained · ${score.damaged} damaged`]);
      if (Object.hasOwn(ref.oracle,v)) rows.push(["Oracle selection",`Candidate ${ref.oracle[v]}`]);
    }
    const el=$("v164-detail");
    el.replaceChildren();
    for (const [k,v] of rows) {
      const dt=document.createElement("dt"),dd=document.createElement("dd");
      dt.textContent=k;dd.textContent=v;el.append(dt,dd);
    }
  }

  window.SONO_GRAPH={
    caseChanged() {
      base.caseChanged();
      const d=actor.v164;
      $("v164-map").replaceChildren(new Option("V16.3 controls",""),
        ...Object.keys(d.maps).map(a=>new Option(names[a],a)),new Option("Inspected candidate","candidate"));
      $("v164-candidate").replaceChildren(...d.candidates.map(c=>new Option(
        c.identity===0 ? "0 · Exact archived A1" : `${c.identity} · S2 rank ${c.rank}`,c.identity)));
      $("v164-evaluator").value="";
      $("v164-map").value=d.maps[d.retained] ? d.retained : "";
      paint();
    },
    nodeChanged(row) { base.nodeChanged(row); },
    draw(api) {
      base.draw(api);
      const d=actor?.v164, c=view();
      if (!d || !c) return;
      const {dots}=api, mode=$("v164-map").value, ev=$("v164-evaluator").value;
      const ref=evaluation?.v164, lookup=(candidate,i)=>candidate.completed[actor.membership[i]] || 0;
      const only=i=>selected===null || actor.membership[i]===selected;
      let level=mode==="candidate" ? i=>lookup(c,i) : mode && d.maps[mode] ? i=>d.maps[mode][i] : null;
      if (ref && ev==="ref") level=i=>ref.reference_levels[i];
      if (ref && Object.hasOwn(ref.oracle,ev)) {
        const exact=d.candidates.find(x=>x.identity===ref.oracle[ev]);
        level=i=>lookup(exact,i);
      }
      if (level && $("cloud-on").checked) dots(actor.xyz,i=>only(i)?palette[level(i)]:undefined,2);
      if (ref && ev==="candidate") dots(actor.xyz,i=>{
        const y=ref.reference_levels[i], before=actor.level[i], after=lookup(c,i);
        if (!y || before===after || !only(i)) return undefined;
        return after===y ? "#69f1b6" : before===y ? "#ff665f" : undefined;
      },3);
      details();
    }
  };
  $("v164-candidate").addEventListener("change",()=>{ $("v164-map").value="candidate"; paint(); });
  for (const id of ["v164-map","v164-evaluator"]) $(id).addEventListener("change",paint);
  for (const id of ["v163-map","v163-relative","v162-map"]) $(id).addEventListener("change",()=>{
    $("v164-map").value=""; paint();
  });
  if (actor?.v164) window.SONO_GRAPH.caseChanged();
})();
