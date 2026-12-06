const byId=id=>document.getElementById(id);
const atlas={};
for(const id of ['atlasControls','atlasPart','atlasSide','atlasRegion','atlasUnknown','atlasLabels',
                 'atlasLines','atlasLane','atlasFrame','atlasMethod','atlasDetail','atlasSequence','atlasReadout'])atlas[id]=byId(id);
byId('atlasColorTop').append(document.querySelector('label[for="colors"]'),colors);
const parts=['TP','SAP','SP','Sacrum'];
const sides=['Uncertain','Left','Right','Midline'];
const partColorsV8=[[.22,.67,.96],[1,.53,.24],[.24,.74,.42],[.68,.40,.89]];
const grayV8=[.24,.29,.34];
const choices=[['atlasRaw','Raw measured geometry'],['atlasPartColor','Frozen R2 semantic classes'],
  ['atlasOriginal','Original 4 mm components'],['atlasIdentity','Anonymous anatomical clusters'],
  ['atlasSplit','Split decisions'],['atlasMerge','Merge decisions'],
  ['atlasConfidence','Cluster evidence and uncertainty'],['atlasUnknownColor','Unresolved measurements'],
  ['atlasReference','Reference anatomical instances · evaluator'],['atlasErrors','Clustering errors · evaluator']];
const options=(el, entries)=>{
  el.replaceChildren();
  for(const [value,label] of entries){
    const o=document.createElement('option');o.value=value;o.textContent=label;el.append(o);
  }
};
const offline=new Set(['atlasReference','atlasErrors']);
options(colors,choices.filter(([k])=>!offline.has(k)||Object.values(data).some(q=>q.v7.offline)));
options(atlas.atlasPart,[['','All anatomical parts'],...parts.map((v,i)=>[i,v])]);
options(atlas.atlasSide,[['','All sides'],...sides.map((v,i)=>[i-1,v])]);
let decoded, currentMap, v7Visible=null;
function chooseAtlasMethod(){
  const m=currentMap=item.v7.views[atlas.atlasMethod.value], a=m.arrays;
  decoded={part:decode(a.part,Uint8Array),original:decode(a.original,Uint16Array),
    current:decode(a.current,Uint16Array),side:decode(a.side,Int8Array),
    split:decode(a.split,Uint16Array),merge:decode(a.merge,Uint16Array),evidence:decode(a.confidence,Uint8Array),
    reference:decode(item.v7.offline?.identity,Uint16Array),error:decode(m.offline?.error,Uint8Array)};
  options(atlas.atlasRegion,[[-1,'All measured points'],...m.regions.map(q=>[q.id,q.identity])]);
}
function initializeAtlas(){
  options(atlas.atlasMethod,Object.keys(item.v7.views).map(k=>[k,k===item.v7.method?k+' · calibration selected':k]));
  atlas.atlasMethod.value=item.v7.method;
  chooseAtlasMethod();
  options(atlas.atlasLane,[['','All scan lanes'],...Object.keys(item.v7.lanes).map(v=>[v,'Lane '+v])]);
  for(const id of ['atlasPart','atlasSide','atlasFrame'])atlas[id].value='';
  atlas.atlasUnknown.checked=true;
}
function updateAtlas(){
  atlas.atlasControls.hidden=blinded();
  for(const o of colors.options)o.hidden=offline.has(o.value)&&!evaluator();
  if(colors.selectedOptions[0]?.hidden||blinded())colors.value='atlasRaw';
  showAtlasRegion();
}
function showAtlasRegion(vertex){
  const q=currentMap.regions[Number(atlas.atlasRegion.value)];
  const items=[];
  if(vertex!==undefined)items.push('Measured vertex '+vertex);
  if(q){
    items.push(q.identity,parts[q.part]+' · '+sides[q.side+1],
      q.count+' measured vertices · '+q.frames+' frames · '+q.lanes+' lanes',
      'Source components '+q.sources.map(i=>'C'+(i+1)).join(', '),
      'Mean frozen class probability '+q.confidence.toFixed(2));
    for(const e of q.events)items.push(e.reason);
    for(const a of q.alternatives.slice(0,5))items.push(a);
    if(evaluator()&&q.reference){
      const r=q.reference;
      items.push('Dominant verified identity '+(r.dominant||'unresolved'),
        'Qualified vertices '+r.qualified+' · unlabelled '+r.unlabelled,
        'Purity '+(r.purity===null?'—':(100*r.purity).toFixed(1)+'%')+
          ' · coverage '+(r.coverage===null?'—':(100*r.coverage).toFixed(1)+'%'),
        'Verified membership '+Object.entries(r.identities).map(([k,n])=>k+' '+n).join(', '),
        r.merged?'Substantial mixed membership':'No substantial mixing',
        r.fragmented?'Referenced structure is fragmented':'No substantial fragmentation recorded');
    }
  }else items.push(vertex===undefined?currentMap.regions.length+' anonymous clusters':
    (decoded.part[vertex]===3?'Sacrum · separate semantic structure':'Unresolved anatomical cluster'));
  atlas.atlasDetail.textContent=items.join('\n');
  atlas.atlasReadout.textContent=atlas.atlasDetail.textContent;
  atlas.atlasReadout.hidden=blinded()||(!q&&vertex===undefined);
  atlas.atlasSequence.textContent=atlas.atlasMethod.value+' · '+currentMap.regions.length+
    ' clusters · '+currentMap.unresolved+' unresolved measured vertices';
}
function v7Appearance(l,mode){
  if(l!==active.A_fused||blinded()){
    v7Visible=null;
    return null;
  }
  const v=item.v7, a=decoded, part=atlas.atlasPart.value, side=atlas.atlasSide.value;
  const c=Number(atlas.atlasRegion.value), showUnknown=atlas.atlasUnknown.checked;
  const population=(sets,key)=>{
    if(key==='')return null;
    const mask=new Uint8Array(l.count);
    for(const i of decode(sets[key],Uint16Array))mask[i]=1;
    return mask;
  };
  const frame=population(v.frames,atlas.atlasFrame.value),lane=population(v.lanes,atlas.atlasLane.value);
  v7Visible=Float32Array.from(a.part,(k,i)=>Number((!frame||frame[i])&&(!lane||lane[i])&&
      (part===''||Number(part)===k)&&(side===''||Number(side)===a.side[i])&&
      (c<0||a.current[i]===c+1)&&(showUnknown||a.current[i]||k===3)));
  return i=>{
    const semantic=partColorsV8[a.part[i]];
    if(mode==='atlasRaw')return [.71,.75,.79];
    if(mode==='atlasPartColor')return semantic;
    if(mode==='atlasOriginal')return a.part[i]===3?semantic:instanceColor(a.original[i]);
    if(mode==='atlasSplit')return a.split[i]?instanceColor(a.split[i]):grayV8;
    if(mode==='atlasMerge')return a.merge[i]?instanceColor(a.merge[i]):grayV8;
    if(mode==='atlasConfidence')return a.current[i]?[.9-.58*a.evidence[i]/255,.35+.45*a.evidence[i]/255,.24]:grayV8;
    if(mode==='atlasUnknownColor')return a.current[i]||a.part[i]===3?grayV8:[.96,.69,.28];
    if(evaluator()&&mode==='atlasReference')return a.reference[i]?instanceColor(a.reference[i]):grayV8;
    if(evaluator()&&mode==='atlasErrors')return [grayV8,[.32,.78,.55],[.94,.38,.35],[.94,.72,.27]][a.error[i]];
    return a.part[i]===3?semantic:instanceColor(a.current[i]);
  };
}
function atlasLegend(){
  const choice=colors.selectedOptions[0]?.textContent;
  const description=colors.value==='atlasErrors'?' · Green matched · red other cluster · amber unresolved':
    colors.value==='atlasPartColor'?' · TP blue · SAP orange · SP green · Sacrum purple':'';
  legend.append(' · '+choice+description);
}
function renderAtlas(width,height){
  if(blinded()||!atlas.atlasLabels.checked||!active.A_fused?.check.checked)return;
  const pick=Number(atlas.atlasRegion.value), occupied=[];
  const svg=regionSvg('svg',{});
  overlay.append(svg);
  for(const q of currentMap.regions){
    if((pick>=0&&q.id!==pick)||!q.vertices.some(i=>!v7Visible||v7Visible[i]))continue;
    const [a,b]=projectPoint(q.anchor_view_mm);
    const x=Math.max(48,Math.min(width-52,a+14)), y=Math.max(15,Math.min(height-16,b-11));
    if(occupied.some(([u,v])=>Math.abs(x-u)<80&&Math.abs(y-v)<21))continue;
    occupied.push([x,y]);
    if(atlas.atlasLines.checked)svg.append(regionSvg('line',{x1:a,y1:b,x2:x,y2:y,stroke:'#b8cad6','stroke-width':1.2}));
    const label=document.createElement('button');
    label.className='lmPin';label.textContent=q.identity;
    label.style.left=x+'px';label.style.top=y+'px';
    label.onclick=()=>{atlas.atlasRegion.value=String(q.id);showAtlasRegion();resetColors();};
    overlay.append(label);
  }
}
function selectAtlasVertex(i){
  atlas.atlasRegion.value=String(decoded.current[i]-1);
  showAtlasRegion(i);resetColors();
}
for(const id of ['atlasPart','atlasSide','atlasFrame','atlasLane','atlasUnknown'])atlas[id].onchange=resetColors;
atlas.atlasMethod.onchange=()=>{chooseAtlasMethod();showAtlasRegion();resetColors();};
atlas.atlasRegion.onchange=()=>{showAtlasRegion();resetColors();};
atlas.atlasLabels.onchange=atlas.atlasLines.onchange=draw;
colors.value='atlasIdentity';
