(() => {
const modes = {
  v131Level: 'Absolute vertebral level',
  v131Relative: 'Relative vertebral position',
  v131SacrumOriginal: 'Original Sacrum support',
  v131SacrumImproved: 'Improved Sacrum support',
  v131TP: 'Independent TP chain',
  v131SAP: 'Independent SAP chain',
  v131SP: 'SP supporting observations',
  v131Primary: 'Selected primary chain',
  v131Flags: 'Duplicates and outliers',
  v131Unresolved: 'Unresolved vertebral levels'
};
for (const [value, title] of Object.entries(modes)) addInstanceColorOption(value, title);
const offlinePage = Object.values(data).some(q => q.v7.offline);
if (offlinePage) {
  for (const [value, title] of Object.entries({
    v131Expected: 'Qualified reference levels · evaluator',
    v131Error: 'Absolute level errors · evaluator',
    v131Oracle: 'Oracle comparison · evaluator'
  })) {
    offline.add(value);
    addInstanceColorOption(value, title);
  }
}

const controls = document.createElement('div');
function menu(id, title, items) {
  const label = document.createElement('label');
  const select = document.createElement('select');
  select.id = id;
  label.htmlFor = id;
  label.textContent = title;
  options(select, items);
  controls.append(label, select);
  return select;
}
function toggle(id, title) {
  const label = document.createElement('label');
  const input = document.createElement('input');
  input.id = id;
  input.type = 'checkbox';
  label.append(input, title);
  controls.append(label);
  return input;
}
const clusterArm = menu('v131ClusterArm', 'Clustering input', [['A0','A0'],['J0','J0'],['JH','JH'],['R2','R2']]);
const numberingArm = menu('v131NumberingArm', 'Numbering method',
  [['B0','B0 · V13'],['B1','B1 · Improved anchor'],['B2','B2 · Joint sequence'],['B3','B3 · Improved anchor and joint sequence']]);
const family = menu('v131Family', 'Sequence evidence',
  [['','Method default'],['TP','TP only'],['SAP','SAP only'],['TP-SAP','TP and SAP'],['TP-SAP-SP','TP, SAP and SP']]);
const level = menu('v131LevelFilter', 'Vertebral level',
  [['','All levels'],[1,'L1'],[2,'L2'],[3,'L3'],[4,'L4'],[5,'L5'],[6,'Sacrum']]);
const anchorMenu = menu('v131Anchor', 'Sacrum edge', [['','Selected edge']]);
const hypothesis = menu('v131Hypothesis', 'Numbering hypotheses', [['','Selected assignments']]);
const hideFlags = toggle('v131HideFlags', ' Hide flagged clusters');
const hideUnknown = toggle('v131HideUnknown', ' Hide unresolved levels');
const oracleMenu = offlinePage ? menu('v131Oracle', 'Oracle', []) : null;
atlas.atlasMethod.before(controls);
atlas.atlasMethod.hidden = true;
document.querySelector('label[for="atlasMethod"]').hidden = true;

const palette = [grayV8,[.34,.72,.98],[.99,.59,.23],[.40,.77,.49],[.94,.38,.53],[.91,.81,.39],[.69,.43,.88]];
let decodedNumbering, selectedAnchor, originalIndices, expected, numberingErrors;
function hypothesisMetric(h) {
  if (Number.isFinite(h.score)) return 'score '+h.score.toFixed(2);
  if (Number.isFinite(h.cost)) return 'cost '+h.cost.toFixed(2);
  return '';
}
const previousChoose = chooseAtlasMethod;
chooseAtlasMethod = function() {
  previousChoose();
  const [arm, method, currentFamily = ''] = atlas.atlasMethod.value.split('/');
  clusterArm.value = arm;
  numberingArm.value = method;
  family.value = currentFamily;
  family.disabled = method !== 'B3';
  const information = currentMap.labeling;
  decodedNumbering = Object.fromEntries(Object.entries(information.bins).map(([k,v]) => [k,decode(v,Uint8Array)]));
  originalIndices = decode(item.vertexIndex, Int32Array);
  expected = decode(item.v7.offline?.owner, Uint8Array);
  numberingErrors = decode(currentMap.offline?.level_error, Uint8Array);
  const anchors = [['','Selected edge'],['original','Original edge'],['improved','Improved edge']];
  for (const [i, a] of information.anchor_candidates.entries()) {
    anchors.push([i, (a.source ?? 'Candidate')+' · '+(a.edge==null?'unknown':a.edge.toFixed(1)+' mm')]);
  }
  options(anchorMenu, anchors);
  selectedAnchor = information.anchor;
  options(hypothesis, [['','Selected assignments'], ...information.hypotheses.map((h,i) => [
    i, h.first_level == null ? 'Abstain' : 'Start L'+h.first_level+' · '+hypothesisMetric(h)
  ])]);
  if (oracleMenu) options(oracleMenu, Object.keys(currentMap.offline?.oracle_levels ?? {}).map(k => [
    k, ({A:'Anchor',C:'Instances',AC:'Anchor and instances',Start:'First represented level',
         AC_start:'Anchor, instances and start'})[k] ?? k
  ]));
};
function switchArm() {
  const key = clusterArm.value+'/'+numberingArm.value;
  const candidate = family.value ? key+'/'+family.value : key;
  atlas.atlasMethod.value = item.v7.views[candidate] ? candidate : key;
  atlas.atlasMethod.dispatchEvent(new Event('change'));
}
clusterArm.onchange = numberingArm.onchange = family.onchange = switchArm;
level.onchange = hideFlags.onchange = hideUnknown.onchange = resetColors;
if (oracleMenu) oracleMenu.onchange = resetColors;
anchorMenu.onchange = () => {
  const view = currentMap.labeling;
  selectedAnchor = ({'':view.anchor,original:view.original_anchor,improved:view.improved_anchor})[anchorMenu.value]
                ?? view.anchor_candidates[Number(anchorMenu.value)];
  showAtlasRegion();
  draw();
};
hypothesis.onchange = () => { showAtlasRegion(); draw(); };

const previousAppearance = v7Appearance;
v7Appearance = function(layer, mode) {
  const base = previousAppearance(layer, mode);
  if (!base) return base;
  const a = decodedNumbering;
  const primary = currentMap.labeling.primary;
  const oracleLevels = oracleMenu && evaluator()
    ? decode(currentMap.offline?.oracle_levels?.[oracleMenu.value], Uint8Array) : [];
  for (let i=0; i<a.absolute.length; i++) {
    const v = decoded.part[i] === 3 ? 6 : a.absolute[i];
    if ((level.value && Number(level.value)!==v) || (hideFlags.checked && (a.flags[i]&3)) ||
        (hideUnknown.checked && v===0)) v7Visible[i]=0;
  }
  return i => {
    const sacrum = decoded.part[i] === 3;
    const absolute = sacrum ? 6 : a.absolute[i];
    const relative = sacrum ? 6 : a.relative[i];
    if (mode==='v131Level') return palette[absolute] ?? grayV8;
    if (mode==='v131Relative') return palette[relative] ?? grayV8;
    if (mode==='v131SacrumOriginal') return a.original_sacrum[i] ? [.95,.68,.33] : grayV8;
    if (mode==='v131SacrumImproved') return a.improved_sacrum[i] ? [.88,.58,.97] : grayV8;
    if (mode==='v131TP') return a.family[i]&1 ? palette[relative||1] : grayV8;
    if (mode==='v131SAP') return a.family[i]&2 ? palette[relative||2] : grayV8;
    if (mode==='v131SP') return a.family[i]&4 ? palette[relative||3] : grayV8;
    if (mode==='v131Primary') return primary != null && a.family[i]&(1<<primary) ? palette[relative||1] : grayV8;
    if (mode==='v131Flags') return (a.flags[i]&3)===1 ? [1,.71,.27] : (a.flags[i]&3) ? [.94,.38,.35] : grayV8;
    if (mode==='v131Unresolved') return absolute ? grayV8 : [.94,.72,.27];
    if (mode==='v131Expected' && evaluator()) return palette[expected[i]] ?? grayV8;
    if (mode==='v131Error' && evaluator()) return [grayV8,[.32,.78,.55],[.94,.38,.35],[.94,.72,.27]][numberingErrors[i]];
    if (mode==='v131Oracle' && evaluator()) return palette[oracleLevels[i]] ?? grayV8;
    return base(i);
  };
};

const previousReadout = showAtlasRegion;
showAtlasRegion = function(vertex) {
  previousReadout(vertex);
  if (blinded()) return;
  const region = currentMap.regions[Number(atlas.atlasRegion.value)]?.numbering;
  if (region) {
    atlas.atlasDetail.textContent += '\nOriginal cluster ID '+region.id+
      ' · '+(region.level ? 'L'+region.level : 'UNKNOWN_LEVEL')+
      ' · relative position '+(region.relative ?? '—')+' · evidence '+Number(region.evidence).toFixed(2)+
      '\nSupporting chains '+(region.families.map(k => parts[k]).join(', ') || 'none')+
      '\nAlternative levels '+(region.alternative_levels.filter(k => k>=1 && k<=5).map(k => 'L'+k).join(', ') || 'none')+
      '\n'+region.reason+(region.duplicate ? ' · suspected duplicate' : '')+(region.outlier?' · outlier':'');
  }
  if (vertex !== undefined) atlas.atlasDetail.textContent += '\nOriginal vertex index '+originalIndices[vertex];
  atlas.atlasReadout.textContent = atlas.atlasDetail.textContent;
  const info = currentMap.labeling;
  const counts = Object.entries(info.chains).map(([k,v]) => k+' '+v.length).join(' · ');
  const missing = info.positions.flatMap((p,i) => i && p.slot > info.positions[i-1].slot+1
    ? ['between '+(info.positions[i-1].slot+1)+' and '+(p.slot+1)] : []);
  const edge = selectedAnchor?.edge;
  const interval = selectedAnchor?.interval?.map(v => v.toFixed(1)).join(' to ');
  const uncertainty = selectedAnchor?.uncertainty_mm;
  const best = hypothesis.value==='' ? undefined : info.hypotheses[Number(hypothesis.value)];
  const discrepancy = evaluator() ? currentMap.offline?.anchor_error_mm : null;
  atlas.atlasSequence.textContent += '\n'+counts+(info.primary == null ? '' : ' · primary '+parts[info.primary])+
    ' · '+info.reason+(edge==null ? '' : ' · '+(selectedAnchor.source ?? 'sacral')+' edge '+edge.toFixed(1)+' mm')+
    (interval ? ' · interval '+interval+' mm' : '')+
    (uncertainty!=null ? ' · scale '+uncertainty.toFixed(1)+' mm' : '')+(selectedAnchor?.reason ? ' · '+selectedAnchor.reason : '')+
    (discrepancy==null ? '' : ' · selected numbering edge error '+discrepancy.toFixed(1)+' mm')+
    (missing.length ? '\nUnsupported relative positions '+missing.join(', ') : '')+
    (best ? '\nHypothesis '+(best.first_level ? 'starts at L'+best.first_level : 'abstains')+
      (best.observed_levels?.length ? ' · L'+best.observed_levels.join(', L') : '')+
      (best.spacing_mm ? ' · spacing '+best.spacing_mm.toFixed(1)+' mm' : '')+
      (best.anchor ? ' · anchor '+best.anchor : '')+' · '+hypothesisMetric(best) : '');
};

const previousOverlay = renderAtlas;
renderAtlas = function(width,height) {
  previousOverlay(width,height);
  if (blinded() || !active.A_fused?.check.checked) return;
  const mode = colors.value;
  const info = currentMap.labeling;
  const svg = regionSvg('svg',{width:'100%',height:'100%','aria-hidden':'true'});
  overlay.append(svg);
  const pin = (point, label, color) => {
    const [cx,cy] = projectPoint(point);
    const text = regionSvg('text',{x:cx+6,y:cy-5,fill:color,'font-size':11});
    text.textContent = label;
    svg.append(regionSvg('circle',{cx,cy,r:4,fill:color}),text);
  };
  const connect = (a,b,color,width=2) => {
    const [x1,y1] = projectPoint(a), [x2,y2] = projectPoint(b);
    svg.append(regionSvg('line',{x1,y1,x2,y2,stroke:color,'stroke-width':width}));
  };
  if (mode.startsWith('v131Sacrum')) {
    const a = anchorMenu.value!=='' ? selectedAnchor :
      (mode==='v131SacrumOriginal' ? info.original_anchor : info.improved_anchor);
    if (a?.markers[0]) pin(a.markers[0],a.source ?? 'Observed edge','#f3bbff');
    if (a?.markers[1] && a?.markers[2]) {
      connect(a.markers[1],a.markers[2],'#f3bbff',3);
      for (const point of a.markers.slice(1)) pin(point,'','#f3bbff');
    }
    const edge = currentMap.offline?.reference_edge;
    if (evaluator() && edge!=null && a?.markers[0]) {
      pin([-edge-active.A_fused.origin[0],...a.markers[0].slice(1)],'Reference edge','#99d8a2');
    }
  }
  const key = ({v131TP:'TP',v131SAP:'SAP',v131SP:'SP',v131Primary:parts[info.primary]})[mode];
  const track = mode==='v131Relative' ? info.positions : info.chains[key];
  if (track) {
    const points = track.filter(p => p.vertices.length);
    const center = p => [0,1,2].map(a => p.vertices.reduce((v,x) => v+x[a],0)/p.vertices.length);
    for (const [i,p] of points.entries()) {
      const position = center(p);
      if (i) connect(center(points[i-1]),position,'#85d3ed');
      pin(position,(key ? key+' · ' : 'Position ')+(p.slot+1),'#85d3ed');
    }
  }
  if (hypothesis.value!=='') {
    const h = info.hypotheses[Number(hypothesis.value)];
    if (h?.root_mm!=null && h.spacing_mm!=null) {
      const offset = active.A_fused.origin[0], lateral = selectedAnchor?.markers[0]?.[1] ?? 0;
      for (const l of h.observed_levels ?? []) {
        pin([-h.root_mm-(5-l)*h.spacing_mm-offset,lateral,0],'Hypothesis L'+l,'#f8d379');
      }
    }
  }
};

const previousLegend = atlasLegend;
atlasLegend = function() {
  previousLegend();
  if (colors.value==='v131Level' || colors.value==='v131Expected' || colors.value==='v131Oracle') {
    for (const [i,name] of ['Unresolved','L1','L2','L3','L4','L5','Sacrum'].entries()) {
      const span = document.createElement('span');
      span.style.color = "rgb(" + palette[i].map(c => Math.round(c*255)).join(",") + ")";
      span.textContent = ' ■ '+name;
      legend.append(span);
    }
  } else if (colors.value==='v131Error') {
    legend.append(' · green correct · red wrong level · amber abstained');
  }
};
const previousUpdate = updateAtlas;
updateAtlas = function() {
  previousUpdate();
  if (oracleMenu) {
    oracleMenu.hidden = !evaluator();
    oracleMenu.previousElementSibling.hidden = !evaluator();
  }
};
colors.value = 'v131Level';
})();
