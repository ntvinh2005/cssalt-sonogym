(() => {
const trackNames = ['TP-A', 'TP-B', 'SAP-A', 'SAP-B', 'SP'];
const trackColors = ['#65c7ee', '#77b3ee', '#f2b063', '#de8a76', '#86d4a1'];
const trackRgb = trackColors.map(c=>c.slice(1).match(/../g).map(x=>parseInt(x,16)/255));
const methods = [
  ['B0','B0 · Anchor correction'], ['V13.1','V13.1 · Archived joint method'],
  ['B1','B1 · Gap-aware sequence'], ['B2','B2 · Weighted consensus'],
  ['B3','B3 · Forward and backward'], ['B4','B4 · Spatial propagation']
];
const variants = {
  best:'Best-estimate map', unbounded:'Without five-level constraint', ordinary:'Ordinary voting',
  TP:'TP only', SAP:'SAP only', 'TP-SAP':'TP and SAP'
};
const modes = {
  v132Confidence:'Numbering confidence', v132Support:'Consensus support', v132Propagated:'Propagated labels',
  v132Outside:'Unresolved and outside numbering scope', v132Tracks:'Five geometric tracks'
};
for (const [name,title] of Object.entries(modes)) addInstanceColorOption(name,title);

const methodMenu = document.querySelector('#v131NumberingArm');
const variantMenu = document.querySelector('#v131Family');
options(methodMenu, methods);
colors.querySelector('[value=v131SacrumOriginal]').textContent = 'Archived S1 Sacrum support';
colors.querySelector('[value=v131SacrumImproved]').textContent = 'S1 support and residual interval';
variantMenu.previousElementSibling.textContent = 'Map and evidence';
const positionTools = document.createElement('div');
function control(id, title, choices) {
  const label = document.createElement('label');
  label.htmlFor = id;
  label.textContent = title;
  const select = document.createElement('select');
  select.id = id;
  options(select, choices);
  positionTools.append(label, select);
  return select;
}
const association = control('v132Association','Association overlay',[
  ['','Off'],['tracks','Five tracks'], ...trackNames.map(k=>[k,k]),
  ['consensus','Consensus positions'],['forward','Caudal to cranial'],['backward','Cranial to caudal']
]);
const position = control('v132Position','Vertebral position',[['','Overview']]);
const evidence = document.createElement('div');
evidence.id = 'v132Evidence';
evidence.style.whiteSpace = 'pre-line';
evidence.setAttribute('aria-live', 'polite');
positionTools.append(evidence);
atlas.atlasSequence.parentElement.before(positionTools);

let bins = {}, plottedPositions = [], positionMethod;
const chooseBase = chooseAtlasMethod;
chooseAtlasMethod = function() {
  chooseBase();
  const [arm, method, variant=''] = atlas.atlasMethod.value.split('/');
  const prefix = arm+'/'+method+'/';
  const available = Object.keys(item.v7.views).filter(k=>k.startsWith(prefix)).map(k=>k.slice(prefix.length));
  options(variantMenu, [['',method==='B4'?'Conservative map':'Method default'],
    ...available.map(k=>[k,variants[k]??k])]);
  variantMenu.disabled = available.length===0;
  variantMenu.value = variant;
  const data = currentMap.labeling;
  bins = Object.fromEntries(['confidence','consensus','tracks','flags','absolute'].map(k=>[k,decode(data.bins[k],Uint8Array)]));
  plottedPositions = [
    ...data.consensus.positions.map(p=>({...p, latent:false})),
    ...data.consensus.latent.map(p=>({...p, latent:true}))
  ];
  const previouslySelected = positionMethod===atlas.atlasMethod.value ? position.value : '';
  options(position,[['','Overview'], ...plottedPositions.map((p,i)=>[
    i, (p.latent?'Missing slot ':'Position ')+(p.slot+1)+(p.level?' · L'+p.level:'')
  ])]);
  if (previouslySelected!=='' && Number(previouslySelected)<plottedPositions.length) position.value = previouslySelected;
  positionMethod = atlas.atlasMethod.value;
  updateEvidence();
};

function printWords(value) {
  return String(value ?? 'unavailable').replaceAll('_',' ');
}
function names(values) {
  if (Array.isArray(values)) return values.join(', ') || 'none';
  return Object.entries(values ?? {}).map(([key,value])=>key+' '+value).join(', ') || 'none';
}
function updateEvidence() {
  if (!currentMap?.labeling) return;
  const map = currentMap.labeling;
  const c = map.consensus;
  const p = position.value==='' ? null : plottedPositions[Number(position.value)];
  const entries = [
    trackNames.map(k=>k+' '+c.tracks[k].length).join(' · '),
    c.positions.length+' observed positions · '+c.latent.length+' missing hypotheses'
  ];
  if (p) {
    entries.push(p.latent ? 'Missing position hypothesis'+(p.level?' · L'+p.level:'') :
      'Position '+(p.slot+1)+(p.level?' · L'+p.level:' · absolute level unresolved'));
    if (p.latent) entries.push(printWords(p.reason ?? 'No measured support'));
    else {
      entries.push('Supporting tracks '+names(p.tracks) + (Number.isFinite(p.support)?' · weight '+p.support.toFixed(2):''));
      entries.push('Missing or unobserved tracks '+names(p.missing_tracks));
      const possible = [...new Set(map.hypotheses.flatMap(h=>p.members.map(id=>h.labels?.[id]).filter(Boolean)))].sort();
      if (possible.length>1) entries.push('Competing levels L'+possible.join(', L'));
      if (p.contradictory.length) entries.push('Conflicting track evidence '+names(p.contradictory));
      entries.push('Contributing clusters '+names(p.members)+' · suspected duplicates '+names(p.duplicate_ids));
    }
    if (evaluator()) {
      const t = item.v7.offline?.observability?.[p.level]?.tracks;
      if (t) {
        entries.push('Offline observation audit for reference L'+p.level);
        for (const name of trackNames) {
          const track = t[name];
          if (!track) continue;
          const statuses = Object.entries(track.stages ?? {}).map(([k,v])=>printWords(k)+' '+printWords(v));
          entries.push(name+' · '+printWords(track.primary_reason)+(statuses.length?' · '+statuses.join(', '):''));
        }
      }
    }
  } else if (evaluator() && item.v7.offline?.observability) {
    entries.push('Select a numbered position to inspect the offline observation audit.');
  }
  evidence.textContent = entries.join('\n');
}
const updateBase = updateAtlas;
updateAtlas = function() {
  updateBase();
  positionTools.hidden = blinded();
  if (!blinded()) updateEvidence();
};
position.onchange = association.onchange = () => { updateEvidence(); draw(); };

const appearanceBase = v7Appearance;
v7Appearance = function(layer, mode) {
  const base = appearanceBase(layer,mode);
  if (!base || !(mode in modes)) return base;
  return i => {
    const flags = bins.flags[i];
    if (mode==='v132Propagated') return flags&4 ? [.42,.84,.64] : grayV8;
    if (mode==='v132Outside') return flags&8 ? [.78,.43,.63] : !bins.absolute[i] && decoded.part[i]<3 ? [.93,.71,.28] : grayV8;
    if (mode==='v132Tracks') {
      const index = trackNames.findIndex((_,j)=>bins.tracks[i]&(1<<j));
      return index<0 ? grayV8 : trackRgb[index];
    }
    const value = bins[mode==='v132Support'?'consensus':'confidence'][i]/255;
    return value>0 ? [.87-.53*value,.54+.29*value,.26+.38*value] : grayV8;
  };
};
const detailBase = showAtlasRegion;
showAtlasRegion = function(vertex) {
  detailBase(vertex);
  if (blinded()) return;
  const r = currentMap.regions[Number(atlas.atlasRegion.value)]?.numbering;
  if (r) {
    const scope = r.outside_scope ? 'Outside numbering scope' : 'Within the reviewed scope';
    const supported = r.propagated ? 'Spatially propagated' : r.level ? 'Sequence-associated' : 'Unresolved';
    const confidence = Number.isFinite(r.confidence) ? ' · evidence '+r.confidence.toFixed(2):'';
    const variant = atlas.atlasMethod.value.endsWith('/best') ?
      (r.level && r.uncertain ? ' · uncertain best estimate' : ' · best-estimate map') : '';
    atlas.atlasDetail.textContent += '\n'+scope+' · '+supported+confidence+variant+
      (r.track?' · '+r.track:'')+(r.reason_code?' · '+printWords(r.reason_code):'');
    atlas.atlasReadout.textContent = atlas.atlasDetail.textContent;
  }
};

function projected(p) {
  if (!p?.vertices?.length) return null;
  return projectPoint([0,1,2].map(axis=>p.vertices.reduce((sum,v)=>sum+v[axis],0)/p.vertices.length));
}
const renderBase = renderAtlas;
renderAtlas = function(width,height) {
  renderBase(width,height);
  if (blinded() || !active.A_fused?.check.checked) return;
  const c = currentMap.labeling.consensus;
  const mode = association.value || (colors.value==='v132Tracks'?'tracks':'');
  const selected = position.value==='' ? null : plottedPositions[Number(position.value)];
  if (!mode && !selected) return;
  const svg = regionSvg('svg',{width:'100%',height:'100%','aria-hidden':'true','data-association':'v132'});
  overlay.append(svg);
  function trace(positions, color, label, emphasized=false) {
    let previous = null;
    for (const p of positions) {
      const point = projected(p);
      if (!point) continue;
      const [x,y] = point;
      if (previous) {
        const gap = Math.abs(p.slot-previous.slot)>1;
        const line = {x1:previous.point[0],y1:previous.point[1],x2:x,y2:y,stroke:color,'stroke-width':1.7};
        if (gap) line['stroke-dasharray']='4 3';
        svg.append(regionSvg('line',line));
      }
      const mark = regionSvg('circle',{cx:x,cy:y,r:emphasized?7:3,fill:emphasized?'none':color,
                                      stroke:color,'stroke-width':1.8});
      const caption = regionSvg('text',{x:x+5,y:y-5,fill:color,'font-size':11});
      caption.textContent = (label?label+' ':'')+(p.level?'L'+p.level:'position '+(p.slot+1));
      svg.append(mark,caption);
      previous = {point,slot:p.slot};
    }
  }
  if (mode==='tracks' || trackNames.includes(mode)) {
    for (const [i,key] of trackNames.entries()) {
      if (mode==='tracks'||mode===key) trace(c.tracks[key],trackColors[i],key);
    }
  } else if (mode==='consensus') trace(c.positions,'#7fe2c4','Consensus');
  else if (mode==='forward'||mode==='backward') trace(c[mode],'#8ed4ef',mode==='forward'?'Forward':'Backward');
  if (selected && !selected.latent) trace([selected],'#f7e082','Selected',true);
};
const legendBase = atlasLegend;
atlasLegend = function() {
  legendBase();
  if (colors.value==='v132Confidence') legend.append(' · amber weaker evidence · green stronger evidence');
  if (colors.value==='v132Support') legend.append(' · capped positive track support');
  if (colors.value==='v132Propagated') legend.append(' · green assigned by propagation');
  if (colors.value==='v132Outside') legend.append(' · amber unresolved · rose outside numbering scope');
};
})();
