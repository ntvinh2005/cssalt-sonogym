(() => {
const methodMenu = document.querySelector('#v131NumberingArm');
const variantMenu = document.querySelector('#v131Family');
options(methodMenu, [
  ['Anchor','V13.1 · Anchor correction'],
  ['B0','B0 · Archived V13.2 consensus'],
  ['C4','V13.3 · Anatomy-aware association'],
  ['B1','B1 · Independent track sequence'],
  ['B2','B2 · Cross-track ordinal alignment'],
  ['B3','B3 · Soft 3D compatibility'],
  ['B4','B4 · Common hypothesis verification'],
  ['B5','B5 · Confidence-aware propagation']
]);
const variants = {
  best:'Best-estimate map', ordinary:'Ordinary votes', longitudinal:'Longitudinal compatibility',
  TP:'TP only', SAP:'SAP only', SP:'SP only', 'TP-SAP':'TP and SAP', 'no-ordinal':'Without ordinal alignment',
  'ordinary-propagation':'Without propagation confidence'
};
const trackNames = ['TP-A','TP-B','SAP-A','SAP-B','SP'];
const controls = document.createElement('div');
function menu(id, title, choices) {
  const label = document.createElement('label');
  const select = document.createElement('select');
  label.htmlFor = select.id = id;
  label.textContent = title;
  options(select, choices);
  controls.append(label, select);
  return select;
}
const track = menu('v134aTrack','Independent ordinal hypothesis',[['','Off'],...trackNames.map(k=>[k,k])]);
const direction = menu('v134aDirection','Track direction',[['forward','Caudal to cranial'],['backward','Cranial to caudal']]);
const sequence = menu('v134aSequence','Track alternative',[]);
const detail = document.createElement('div');
detail.id = 'v134aEvidence';
detail.style.whiteSpace = 'pre-line';
detail.setAttribute('aria-live','polite');
controls.append(detail);
document.querySelector('#v133Evidence').parentElement.after(controls);

const maskMode = 'v134aOracleMask';
const hasMasks = Object.values(data).some(q => q.v7.offline?.oracle_conditioned);
if (hasMasks) {
  offline.add(maskMode);
  addInstanceColorOption(maskMode,'Perfect Oracle support · evaluator');
}

const textValue = value => Number.isFinite(value) ? value.toFixed(2) : 'unavailable';
function hypothesisRows() {
  return currentMap.labeling.ordinal[track.value]?.[direction.value] ?? [];
}
function chosen() {
  const index = Number(sequence.value);
  return sequence.value === '' ? undefined : hypothesisRows()[index];
}
function refresh() {
  const h = chosen();
  const globalMenu = document.querySelector('#v131Hypothesis');
  const global = globalMenu.value === '' ? null :
    currentMap.labeling.hypotheses[Number(globalMenu.value)];
  const entries = [];
  if (h) {
    const missing = h.missing_slots.map(i=>i+1);
    entries.push(
      'Independent '+track.value+' · score '+textValue(h.score),
      h.positions.map(p=>'position '+(p.slot+1)+' ['+p.members.join(', ')+']').join(' → '),
      'Missing ordinal slots '+(missing.join(', ')||'none')+' · '+h.transitions.length+' transitions',
      'Duplicate candidates '+(h.duplicates.join(', ')||'none')+
      ' · rejected observations '+(h.rejected.join(', ')||'none')
    );
    for (const e of h.transitions) {
      entries.push(e.from+' → '+e.to+' · '+e.kind+' · '+textValue(e.delta_mm)+' mm'+
        (Number.isFinite(e.cost) ? ' · cost '+textValue(e.cost) : ''));
    }
  } else if (track.value) {
    entries.push('No retained independent sequence for this track and direction.');
  }
  if (currentMap.labeling.candidate_count) {
    entries.push(currentMap.labeling.candidate_count+' distinct candidate hypotheses');
  }
  if (global) {
    if (global.source) entries.push('Generator '+global.source);
    if (global.evidence) entries.push(Object.entries(global.evidence)
      .filter(([,v])=>Number.isFinite(v)).map(([k,v])=>k.replaceAll('_',' ')+' '+textValue(v)).join(' · '));
  }
  const mask = evaluator() ? item.v7.offline?.oracle_conditioned?.[document.querySelector('#v131ClusterArm').value] : null;
  if (mask) entries.push('Perfect Oracle correct vertices '+mask.correct.toLocaleString()+' / '+mask.qualified.toLocaleString());
  detail.textContent = entries.filter(Boolean).join('\n');
}
function updateSequences() {
  const rows = hypothesisRows();
  options(sequence, rows.length ? rows.map((h,i)=>[i,'Alternative '+(i+1)+' · score '+textValue(h.score)]) :
    [['','No alternate sequence']]);
  sequence.disabled = !rows.length;
  direction.disabled = !track.value;
  refresh();
}
const chooseBase = chooseAtlasMethod;
chooseAtlasMethod = function() {
  chooseBase();
  const [arm, method, variant=''] = atlas.atlasMethod.value.split('/');
  const prefix = arm+'/'+method+'/';
  const available = Object.keys(item.v7.views).filter(k=>k.startsWith(prefix)).map(k=>k.slice(prefix.length));
  options(variantMenu,[['',method==='B5'?'Conservative map':'Method default'],
    ...available.map(k=>[k,variants[k]??k])]);
  variantMenu.value = variant;
  updateSequences();
};
track.onchange = direction.onchange = () => { updateSequences(); draw(); };
sequence.onchange = () => { refresh(); draw(); };
const updateBase = updateAtlas;
updateAtlas = function() {
  updateBase();
  controls.hidden = blinded();
  if (!blinded()) refresh();
};
const hypothesisMenu = document.querySelector('#v131Hypothesis');
hypothesisMenu.addEventListener('change',refresh);

const showBase = showAtlasRegion;
showAtlasRegion = function(vertex) {
  showBase(vertex);
  if (blinded()) return;
  const r = currentMap.regions[Number(atlas.atlasRegion.value)]?.numbering;
  if (r && Number.isFinite(r.cluster_confidence)) {
    atlas.atlasDetail.textContent += '\nCluster support '+textValue(r.cluster_confidence)+
      ' · relative association '+textValue(r.relative_confidence)+
      ' · absolute numbering '+textValue(r.absolute_confidence);
    atlas.atlasReadout.textContent = atlas.atlasDetail.textContent;
  }
};

const renderBase = renderAtlas;
renderAtlas = function(width,height) {
  renderBase(width,height);
  if (blinded() || !active.A_fused?.check.checked) return;
  const h = chosen();
  const global = hypothesisMenu.value === '' ? null :
    currentMap.labeling.hypotheses[Number(hypothesisMenu.value)];
  if (!h && !global?.labels) return;
  const svg = regionSvg('svg',{width:'100%',height:'100%','aria-hidden':'true','data-association':'v134a'});
  overlay.append(svg);
  if (h) {
    let previous = null;
    for (const p of h.positions) {
      if (!p.vertices.length) continue;
      const center = [0,1,2].map(i=>p.vertices.reduce((sum,v)=>sum+v[i],0)/p.vertices.length);
      const [x,y] = projectPoint(center);
      if (previous) {
        const line = {x1:previous.x,y1:previous.y,x2:x,y2:y,stroke:'#71e4d0','stroke-width':2};
        if (Math.abs(p.slot-previous.slot)>1) line['stroke-dasharray'] = '4 3';
        svg.append(regionSvg('line',line));
      }
      const text = regionSvg('text',{x:x+5,y:y-5,fill:'#71e4d0','font-size':11});
      text.textContent = track.value+' position '+(p.slot+1);
      svg.append(regionSvg('circle',{cx:x,cy:y,r:4,fill:'#71e4d0'}),text);
      previous = {x,y,slot:p.slot};
    }
  }
  if (global?.labels) {
    for (const r of currentMap.regions) {
      const level = global.labels[r.instance_id];
      if (!level) continue;
      const [x,y] = projectPoint(r.anchor_view_mm);
      const text = regionSvg('text',{x:x+5,y:y-5,fill:'#f9d578','font-size':11});
      text.textContent = 'L'+level;
      svg.append(text);
    }
  }
};
const appearanceBase = v7Appearance;
v7Appearance = function(layer,mode) {
  const appearance = appearanceBase(layer,mode);
  if (!appearance || mode!==maskMode || !evaluator()) return appearance;
  const arm = document.querySelector('#v131ClusterArm').value;
  const mask = item.v7.offline.oracle_conditioned[arm];
  const correct = decode(mask.correct_mask,Uint8Array), qualified = decode(mask.qualified_mask,Uint8Array);
  return i => correct[i] ? [.30,.83,.65] : qualified[i] ? [.93,.69,.34] : grayV8;
};
const legendBase = atlasLegend;
atlasLegend = function() {
  legendBase();
  if (colors.value===maskMode && evaluator()) legend.append(' · teal correctly representable · amber outside the Oracle mask');
};
})();
