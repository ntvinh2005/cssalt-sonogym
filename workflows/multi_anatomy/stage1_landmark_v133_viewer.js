(() => {
const methodMenu = document.querySelector('#v131NumberingArm');
const variantMenu = document.querySelector('#v131Family');
const controls = document.querySelector('#v132Evidence').parentElement;
options(methodMenu, [
  ['B0','B0 · Archived V13.2 B4'], ['B3','V13.2 B3 · Before propagation'],
  ['Anchor','V13.1 · Anchor correction'], ['C1','C1 · 3D association'],
  ['C2','C2 · Absolute start'], ['C3','C3 · 3D association and absolute start'],
  ['C4','C4 · Confidence-aware propagation']
]);
const priorModes = document.querySelector('#v132Association');
colors.querySelector('[value=v131SacrumOriginal]').textContent = 'Original predicted Sacrum support';
colors.querySelector('[value=v131SacrumImproved]').textContent = 'Corrected S1 Sacrum support';

function control(id, title, choices) {
  const label = document.createElement('label');
  const select = document.createElement('select');
  label.htmlFor = select.id = id;
  label.textContent = title;
  options(select, choices);
  controls.append(label,select);
  return select;
}
const mode = control('v133Association','3D associations',[
  ['','Off'],['accepted','Accepted edges'],['rejected','Rejected candidates'],
  ['groups','Alternative position groups'],['baseline','Archived V13.2 consensus']
]);
const edge = control('v133Edge','Association edge',[['','Overview']]);
const group = control('v133Group','Alternate position group',[['','Overview']]);
const evidence = document.createElement('div');
evidence.id = 'v133Evidence';
evidence.style.whiteSpace = 'pre-line';
evidence.setAttribute('aria-live','polite');
controls.append(evidence);

const variantNames = {
  best:'Best-estimate map', calibrated:'Calibrated margin', longitudinal:'Longitudinal only', lateral:'Longitudinal and lateral',
  '3d':'Full 3D displacement', extent:'Full 3D with extent', neighbor:'Full 3D with nearby track evidence',
};
const format = value => Number.isFinite(value) ? value.toFixed(2) : 'unavailable';
const vector = values => Array.isArray(values) ? values.map(format).join(', ')+' mm' : 'unavailable';
const words = value => String(value ?? 'unavailable').replaceAll('_',' ');
let association = {edges:[],groups:[]};

function refreshEvidence() {
  const e = edge.value==='' ? undefined : association.edges[Number(edge.value)];
  const g = group.value==='' ? undefined : association.groups[Number(group.value)];
  if (e) {
    const families = e.ids.map(id=>currentMap.regions.find(r=>r.instance_id===id)?.numbering?.part);
    const names = families.map(p=>parts[p] ?? 'Unknown').join(' – ');
    evidence.textContent = [
      e.ids.join(' – ')+' · '+names+' · '+words(e.relation),
      'Displacement (longitudinal, lateral, posterior) '+vector(e.delta_mm),
      'Expected same-level displacement '+vector(e.expected_same_mm),
      'Expected adjacent-level displacement '+vector(e.expected_adjacent_mm),
      'Same-level cost '+format(e.same_cost)+' · Adjacent-level cost '+format(e.adjacent_cost),
      'Association score '+format(e.score)+' · '+(e.accepted?'Accepted':'Rejected')+' · '+words(e.reason)
    ].join('\n');
  } else if (g) {
    const members = new Set(g.members);
    const comparisons = association.edges.filter(e=>e.ids.every(id=>members.has(id)));
    evidence.textContent = [
      'Clusters '+g.members.join(', ')+' · '+(g.accepted?'Selected measured position':'Alternate candidate'),
      'Tracks '+g.tracks.join(', ')+' · support '+format(g.support)+' · position score '+format(g.reward),
      ...comparisons.map(e=>e.ids.join(' – ')+' · '+words(e.relation)+' · same-level cost '+format(e.same_cost)+
          ' · adjacent-level cost '+format(e.adjacent_cost)+' · association score '+format(e.score))
    ].join('\n');
  } else if (association.edges.length && association.edge_count>association.edges.length) {
    evidence.textContent = association.edges.length+' of '+association.edge_count+' candidate edges shown';
  } else {
    evidence.textContent = '';
  }
}

const chooseBase = chooseAtlasMethod;
chooseAtlasMethod = function() {
  chooseBase();
  const [arm, method, variant=''] = atlas.atlasMethod.value.split('/');
  const prefix = arm+'/'+method+'/';
  const available = Object.keys(item.v7.views).filter(k=>k.startsWith(prefix)).map(k=>k.slice(prefix.length));
  options(variantMenu, [['',method==='C4'?'Conservative map':'Method default'],
    ...available.map(k=>[k,variantNames[k]??k])]);
  variantMenu.disabled = available.length===0;
  variantMenu.value = variant;
  association = currentMap.labeling.association;
  options(edge,[['','Overview'],...association.edges.map((e,i)=>[
    i,e.ids.join(' – ')+' · '+(e.accepted?'Accepted':'Rejected')
  ])]);
  options(group,[['','Overview'],...association.groups.map((g,i)=>[i,g.members.join(' · ')])]);
  edge.disabled = !association.edges.length;
  group.disabled = !association.groups.length;
  refreshEvidence();
};
edge.onchange = () => {
  group.value = '';
  refreshEvidence();
  draw();
};
group.onchange = () => {
  edge.value = '';
  refreshEvidence();
  draw();
};
mode.onchange = () => { priorModes.value=''; refreshEvidence(); draw(); };

const renderBase = renderAtlas;
renderAtlas = function(width,height) {
  renderBase(width,height);
  if (blinded() || !active.A_fused?.check.checked || (!mode.value && edge.value==='' && group.value==='')) return;
  const svg = regionSvg('svg',{width:'100%',height:'100%','data-association':'v133','aria-hidden':'true'});
  overlay.append(svg);
  function link(a,b,color,thickness=2) {
    const [x1,y1] = projectPoint(a), [x2,y2] = projectPoint(b);
    svg.append(regionSvg('line',{x1,y1,x2,y2,stroke:color,'stroke-width':thickness}));
  }
  function drawEdge(e,color,thickness) {
    link(e.vertices[0],e.vertices[1],color,thickness);
  }
  function drawGroup(g,color) {
    if (!g.vertices.length) return;
    const center = [0,1,2].map(axis=>g.vertices.reduce((sum,v)=>sum+v[axis],0)/g.vertices.length);
    for (const vertex of g.vertices) link(center,vertex,color,1.1);
    const [cx,cy] = projectPoint(center);
    svg.append(regionSvg('circle',{cx,cy,r:4,fill:color}));
  }
  if (['accepted','rejected'].includes(mode.value)) {
    for (const e of association.edges) {
      if (e.accepted === (mode.value==='accepted')) drawEdge(e,e.accepted?'#7fe2c4':'#ec7b82',1.4);
    }
  }
  if (mode.value==='groups') {
    for (const g of association.groups) drawGroup(g,'#859ea8');
  }
  if (mode.value==='baseline') {
    const arm = atlas.atlasMethod.value.split('/')[0];
    const prior = item.v7.views[arm+'/B0'].labeling.consensus.positions;
    for (const g of prior) drawGroup(g,'#89bcfc');
  }
  if (edge.value!=='') drawEdge(association.edges[Number(edge.value)],'#ffd677',3);
  if (group.value!=='') drawGroup(association.groups[Number(group.value)],'#ffd677');
};
})();
