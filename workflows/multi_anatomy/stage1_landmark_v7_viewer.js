const byId=id=>document.getElementById(id);
const atlas={};
for(const id of ['atlasControls','atlasPart','atlasLevel','atlasSide','atlasRegion','atlasUnknown','atlasLabels',
                 'atlasLines','atlasEvidence','atlasLane','atlasFrame','atlasDetail','atlasSequence','atlasReadout'])atlas[id]=byId(id);
byId('atlasColorTop').append(document.querySelector('label[for="colors"]'),colors);
const parts=['Unknown','TP','SAP','SP','Sacrum','Other'];
const sideLabels=['Unknown','Left','Right','Midline'];
const partColor=[[.24,.29,.34],[.22,.67,.96],[1,.53,.24],[.24,.74,.42],[.68,.40,.89],[.66,.70,.74]];
const levelColor=[[.24,.29,.34],[.93,.37,.43],[.94,.72,.25],[.47,.78,.45],[.31,.70,.96],[.24,.84,.78]];
const sideColor=[[.24,.29,.34],[.28,.73,.96],[.97,.47,.64],[.91,.81,.30]];
const choices=[
  ['atlasPartColor','Predicted anatomical part'],['atlasLevelColor','Absolute vertebral level'],
  ['atlasSideColor','Anatomical side'],['atlasIdentity','Joint anatomical identity'],
  ['atlasConfidence','Assignment evidence'],['atlasUnknownColor','Unresolved measurements'],
  ['atlasReference','Measured anatomical reference · evaluator'],['atlasErrors','Joint identity errors · evaluator']
];
if(Object.values(data).some(x=>x.v7.recovery))choices.push(
  ['atlasRelative','Observed relative position (V1, V2, …)'],
  ['atlasAnchorSupport','Sacral support and excluded returns'],
  ['atlasV7Regions','Original V7 regions'],['atlasRecoveredRegions','Repaired anatomical observations'],
  ['atlasV7Levels','Original V7 absolute numbers'],['atlasComparator','Calibration-selected ablation numbers'],
  ['atlasWidthNumbers','New numbers on previously wide regions']);
const primaryCounting=Object.values(data).some(x=>x.v7.recovery?.counting);
if(primaryCounting){
  choices.push(['atlasCaudal','Caudal observations excluded or withheld']);
  choices.find(([value])=>value==='atlasComparator')[1]='A3 legacy alignment · robust E1 and whole regions';
}
const repairedComparison=Object.values(data).find(x=>x.v7.recovery?.previous_method)?.v7.recovery.previous_method;
if(repairedComparison){
  choices.find(([value])=>value==='atlasV7Regions')[1]=repairedComparison+' anatomical observations';
  choices.find(([value])=>value==='atlasV7Levels')[1]=repairedComparison+' absolute numbers';
  choices.push(['atlasNewIdentity','Changed complete identities'],['atlasCombined','Combined repair · absolute numbers']);
}
for(const [value,label] of choices){
  if(data[Object.keys(data)[0]].v7.offline||!['atlasReference','atlasErrors'].includes(value)){
    const option=document.createElement('option');
    option.value=value;option.textContent=label;colors.append(option);
  }
}
const options=(select,fields)=>{
  select.replaceChildren();
  for(const [value,label] of fields){
    const opt=document.createElement('option');
    opt.value=String(value);opt.textContent=label;select.append(opt);
  }
};
options(atlas.atlasPart,[['','All anatomical parts'],...[1,2,3,4,5,0].map(i=>[i,parts[i]])]);
options(atlas.atlasLevel,[['','All levels'],...[1,2,3,4,5,0].map(i=>[i,i?'L'+i:'Unresolved / sacral'])]);
options(atlas.atlasSide,[['','All sides'],...[1,2,3,0].map(i=>[i,sideLabels[i]])]);
const shortId=s=>s.replace(/^LEVEL_UNKNOWN_/,'? ').replace(/_SIDE_UNKNOWN$/,' · side ?')
                  .replaceAll('_',' ').replace(/^SACRUM$/,'Sacrum');
let v7Decoded=null, v7Visible=null;
function initializeAtlas(){
  const k=item.v7, u=k.arrays;
  v7Decoded={part:decode(u.part,Uint8Array),level:decode(u.level,Uint8Array),side:decode(u.side,Uint8Array),
             region:decode(u.region,Uint16Array),confidence:decode(u.confidence,Uint8Array),
             known:decode(u.known,Uint8Array),
             ref:decode(k.offline?.identity,Uint16Array),error:decode(k.offline?.error,Uint8Array)};
  options(atlas.atlasRegion,[[-1,'All measured regions'],...k.regions.map(r=>[r.id,'R'+(r.id+1)+' · '+shortId(r.identity)])]);
  options(atlas.atlasLane,[['','All scan lanes'],...Object.keys(k.lanes).map(x=>[x,'Lane '+x])]);
  atlas.atlasFrame.value='';
  for(const key of ['atlasPart','atlasLevel','atlasSide'])atlas[key].value='';
  atlas.atlasUnknown.checked=true;
}
function updateAtlas(){
  atlas.atlasControls.hidden=blinded();
  for(const opt of colors.options){
    if(opt.value.startsWith('atlas'))opt.hidden=blinded()||(['atlasReference','atlasErrors'].includes(opt.value)&&!evaluator());
  }
  if(colors.selectedOptions[0]?.hidden)colors.value='layer';
  showAtlasRegion();
}
function showAtlasRegion(vertex){
  if(blinded()){atlas.atlasReadout.hidden=true;return;}
  const selected=Number(atlas.atlasRegion.value),r=item.v7.regions[selected];
  const anchor=item.v7.anchor;
  const items=[];
  if(vertex!==undefined)items.push('Measured vertex '+vertex+' · '+item.pointSources[vertex].slice(0,2).join(' / ')+' frame / lane');
  if(r){
    items.push('Region R'+(r.id+1)+' · '+r.identity,'Part '+parts[r.part+1]+' · level '+(r.level?'L'+r.level:'unresolved')+' · '+sideLabels[r.side+1],
      r.count+' measured vertices · '+r.frames+' source frames · '+r.lanes+' lanes',
      'Semantic '+r.confidence.toFixed(2)+' · level evidence '+r.level_confidence.toFixed(2)+' · side evidence '+r.side_confidence.toFixed(2),
      r.status+(r.sequence?' · '+r.sequence:'')+' · position '+r.sacrum_relative_mm.toFixed(1)+' mm',
      'Alternatives '+(r.alternatives.join(' / ')||'none'));
    if(item.v7.recovery){
      const companions=item.v7.regions.filter(q=>q.id!==r.id&&q.relative>0&&q.relative===r.relative);
      items.push('Relative position '+(r.relative?'V'+r.relative:'unresolved')+
       ' · V7 region R'+(r.source_region+1)+(r.subdivided?' · subdivided':' · kept whole'),
       'Supporting observations '+(companions.map(q=>'R'+(q.id+1)+' '+parts[q.part+1]).join(', ')||'none'),
       'Consolidated fragments '+((r.sequence_fragment||[]).length>1?r.sequence_fragment.map(i=>'R'+(i+1)).join(', '):'none'));
    }
    if(r.combined)items.push('Q-All comparison · '+r.combined.identity+
      (r.combined.relative?' · V'+r.combined.relative:' · no relative match')+
      ' · '+r.combined.status);
    if(r.filter_reason)items.push('Sacral support assessment · '+r.filter_reason);
    if(evaluator()&&r.reference)items.push('Measured reference '+r.reference);
  }else{
    items.push(vertex!==undefined?'No supported region at this measured vertex':
      item.v7.regions.length+' measured regions · '+item.v7.numbered+' numbered vertices');
  }
  atlas.atlasDetail.textContent=items.join('\n');
  atlas.atlasReadout.hidden=!r&&vertex===undefined;
  atlas.atlasReadout.textContent=atlas.atlasDetail.textContent;
  atlas.atlasSequence.replaceChildren();
  const line=text=>{const p=document.createElement('p');p.textContent=text;atlas.atlasSequence.append(p);};
  line('Sacral edge · '+anchor.reason+(anchor.s!==undefined?' · '+anchor.edge_vertices+' cranial-edge vertices':''));
  line('Cranial −X · '+(item.v7.transition?'L5 transition evidence present':'L5 transition unresolved')+
       ' · primary '+(item.v7.primary||'none'));
  if(item.v7.recovery){
    const u=item.v7.recovery;
    line(u.transition_reason+' · observed positions '+u.relative_centers.length);
    line('Comparison '+u.comparison+' · separate absolute color mode.');
    if(u.counting){
      const t=u.counting;
      const points=values=>values.map(x=>x.toFixed(1)).join(', ')||'none';
      const regions=ids=>ids.map(i=>'R'+(i+1)).join(', ')||'none';
      line('Primary sequence '+(t.primary||'unresolved')+' · initial '+t.initial_positions_mm.length+
           ' positions at '+points(t.initial_positions_mm)+' mm');
      line((u.previous_method||'V7.1 B4')+' positions · '+points(u.previous_positions)+' mm');
      line('Complementary matches '+t.complementary_matches+' · added positions '+t.insertions.length);
      for(const added of t.insertions)line('Inserted '+added.position_mm.toFixed(1)+' mm · '+added.source+
        ' · '+regions(added.regions)+' · '+added.reason);
      for(const dup of t.duplicate_observations)line('Duplicate rejected · '+regions(dup.regions)+
        ' near V'+dup.near_position+' · '+dup.reason);
      if(t.duplicate_primary_regions.length)line('Competing primary fragments · '+regions(t.duplicate_primary_regions.flat()));
      line('Caudal exclusions · '+regions(t.excluded_regions)+' · caudal withheld · '+regions(t.unresolved_caudal_regions));
      for(const q of u.independent_support||[]){
        line('Exclusive evidence V'+q.position+' · '+q.sources.map(x=>x.sequence+' '+regions(x.regions)).join(' / '));
      }
      for(const start of u.starts){
        line('Start V'+start.relative+(start.selected?' · selected':'')+
          ' · '+(start.votes.join(', ')||'no independent votes')+' · '+start.reason);
      }
    }
    for(const h of u.numberings.slice(0,3)){
      line('Numbering hypothesis '+h.levels.map((k,i)=>'V'+(i+(h.relative_start||1))+'→'+(k?'L'+k:'?')).join(' · ')+
        ' · score '+h.score.toFixed(2));
    }
    if(u.alignments.length>1)line('Alternative primary sequences '+u.alignments.slice(1).map(x=>x.primary+' ('+x.score.toFixed(2)+')').join(', '));
  }
  if(item.v7.refinements.length)line('Cross-sequence updates '+item.v7.refinements.map(m=>'L'+m.level+' ('+m.support.map(x=>x[0]).join(' + ')+')').join(', '));
  for(const [name,seq] of Object.entries(item.v7.sequences)){
    line(name+' · '+seq.observations.map(o=>(o.accepted_level?'L'+o.accepted_level:o.relative?'V'+o.relative:'?')+
         ' ['+o.regions.map(i=>'R'+(i+1)).join('+')+']').join(' → ')+
         (seq.missing_at_supported_levels.length?' · missing '+seq.missing_at_supported_levels.map(x=>'L'+x).join(', '):''));
  }
}
function v7Appearance(l,chosen){
  if(!v7Enabled||l!==active.A_fused||blinded()){
    if(v7Enabled&&l===active.A_fused)v7Visible=null;
    return null;
  }
  const v=item.v7, a=v7Decoded;
  const frame=atlas.atlasFrame.value, lane=atlas.atlasLane.value;
  const population=(field,key)=>{
    if(key==='')return null;
    const mask=new Uint8Array(l.count);
    for(const i of decode(field[key],Uint16Array))mask[i]=1;
    return mask;
  };
  const byFrame=population(v.frames,frame),byLane=population(v.lanes,lane);
  const lv=atlas.atlasLevel.value, side=atlas.atlasSide.value, part=atlas.atlasPart.value;
  const regionPick=Number(atlas.atlasRegion.value),showUnknown=atlas.atlasUnknown.checked;
  v7Visible=Float32Array.from(a.part,(k,i)=>Number(
    (!byFrame||byFrame[i])&&(!byLane||byLane[i])&&(lv===''||Number(lv)===a.level[i])&&
    (side===''||Number(side)===a.side[i])&&(part===''||Number(part)===k)&&
    (regionPick<0||a.region[i]===regionPick+1)&&(showUnknown||a.known[i])));
  const q=v.recovery;
  const rel=q&&chosen==='atlasRelative'?decode(q.relative,Uint16Array):null;
  const prev=q&&chosen==='atlasV7Regions'?decode(q.baseline_regions,Uint16Array):null;
  const supported=q&&chosen==='atlasAnchorSupport'?decode(q.support,Uint8Array):null;
  const oldLv=q&&chosen==='atlasV7Levels'?decode(q.baseline_level,Uint8Array):null;
  const comparison=q&&chosen==='atlasComparator'?decode(q.comparison_level,Uint8Array):null;
  const newly=q&&chosen==='atlasWidthNumbers'?decode(q.numbered_after_width_repair,Uint8Array):null;
  const caudal=q?.counting&&chosen==='atlasCaudal'?decode(q.caudal,Uint8Array):null;
  const changed=q?.recovered_identity&&chosen==='atlasNewIdentity'?decode(q.recovered_identity,Uint8Array):null;
  const combined=q?.combined_level&&chosen==='atlasCombined'?decode(q.combined_level,Uint8Array):null;
  return i=>{
    if(combined)return a.part[i]===4?partColor[4]:levelColor[combined[i]];
    if(changed)return changed[i]?[.31,.85,.66]:[.23,.29,.35];
    if(caudal)return [[.23,.29,.35],[.97,.39,.28],[.95,.72,.28]][caudal[i]];
    if(rel)return rel[i]?instanceColor(rel[i]):a.part[i]===4?partColor[4]:partColor[0];
    if(prev)return instanceColor(prev[i]);
    if(supported)return [[.23,.29,.35],[.30,.81,.64],[1,.57,.29]][supported[i]];
    if(comparison)return a.part[i]===4?partColor[4]:levelColor[comparison[i]];
    if(oldLv)return a.part[i]===4?partColor[4]:levelColor[oldLv[i]];
    if(newly)return newly[i]?[.95,.65,.27]:[.21,.27,.36];
    if(chosen==='atlasRecoveredRegions')return instanceColor(a.region[i]);
    if(chosen==='atlasPartColor')return partColor[a.part[i]];
    if(chosen==='atlasLevelColor')return a.part[i]===4?partColor[4]:levelColor[a.level[i]];
    if(chosen==='atlasSideColor')return sideColor[a.side[i]];
    if(chosen==='atlasIdentity')return a.known[i]?instanceColor(a.level[i]*31+a.part[i]*5+a.side[i]):partColor[a.part[i]].map(c=>c*.58);
    if(chosen==='atlasConfidence'){
      const e=a.confidence[i]/255;
      return [.19+.72*e,.29+.63*e,.56-.31*e];
    }
    if(chosen==='atlasUnknownColor')return a.known[i]?[.25,.32,.39]:[.97,.71,.29];
    if(evaluator()&&chosen==='atlasReference'&&a.ref.length)return a.ref[i]?instanceColor(a.ref[i]):[.19,.24,.28];
    if(evaluator()&&chosen==='atlasErrors'&&a.error.length)return [[.24,.29,.34],[.27,.78,.48],[.94,.35,.29],[.94,.73,.24]][a.error[i]];
    return null;
  };
}
function atlasLegend(){
  const rgb=c=>'rgb('+c.map(x=>Math.round(x*255)).join(',')+')';
  const entries=colors.value==='atlasPartColor'?parts.map((l,i)=>[l,partColor[i]]):
    ['atlasLevelColor','atlasV7Levels','atlasComparator','atlasCombined'].includes(colors.value)?[...levelColor.map((c,i)=>[i?'L'+i:'Unresolved',c]),['Sacrum',partColor[4]]]:
    colors.value==='atlasSideColor'?sideLabels.map((l,i)=>[l,sideColor[i]]):
    colors.value==='atlasAnchorSupport'?[['Retained sacral support',[.30,.81,.64]],['Outside sacral support',[1,.57,.29]]]:
    colors.value==='atlasNewIdentity'?[['Changed complete identity',[.31,.85,.66]]]:
    colors.value==='atlasCaudal'?[['Clear sacral overlap',[.97,.39,.28]],['Withheld near sacrum',[.95,.72,.28]]]:
    colors.value==='atlasWidthNumbers'?[['Previously wide region numbered in comparison',[.95,.65,.27]]]:
    colors.value==='atlasErrors'?[['Correct',[.27,.78,.48]],['Incorrect',[.94,.35,.29]],['Abstained',[.94,.73,.24]]]:[];
  for(const [label,c] of entries){
    const s=document.createElement('span');s.textContent=' ■ '+label+' ';s.style.color=rgb(c);legend.append(s);
  }
}
function renderAtlas(width,height){
  if(blinded()||!active.A_fused?.check.checked)return;
  const k=item.v7;
  const picked=Number(atlas.atlasRegion.value);
  const occupied=[];
  const svg=regionSvg('svg',{});overlay.append(svg);
  const addLine=(a,b,color)=>svg.append(regionSvg('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:color,'stroke-width':1.2,opacity:.66}));
  const visible=r=>r.vertices.some(i=>!v7Visible||v7Visible[i]);
  if(atlas.atlasEvidence.checked){
    for(const [name,s] of Object.entries(k.sequences)){
      const points=s.observations.map(o=>k.regions[o.regions[0]]).filter(visible).map(r=>projectPoint(r.anchor_view_mm));
      for(let i=1;i<points.length;i++)addLine(points[i-1],points[i],name===k.primary?'#f9d377':'#63c5e5');
    }
    if(k.recovery){
      const tones={historic:'#ff865f',R2:'#9dd69f',E1:'#73aff0',consensus:'#d99fe7'};
      for(const [name,x] of Object.entries(k.recovery.anchors)){
        const [cx,cy]=projectPoint(x.position);
        svg.append(regionSvg('circle',{cx,cy,r:6,stroke:tones[name],fill:'none','stroke-width':1.7}));
        const label=regionSvg('text',{x:cx+7,y:cy-6,fill:tones[name],'font-size':11});
        label.textContent=(name==='historic'?'V7 edge':name+' edge')+(x.valid?'':' ?');svg.append(label);
      }
      for(let i=0;i<k.recovery.relative_centers.length;i++){
        const r=k.regions.find(r=>r.relative===i+1&&visible(r));
        if(!r)continue;
        const p=projectPoint(r.anchor_view_mm);
        const label=regionSvg('text',{x:p[0]-15,y:p[1]+14,fill:'#91def5','font-size':11});
        const added=k.recovery.counting?.insertions.some(q=>Math.abs(q.position_mm-k.recovery.relative_centers[i])<.01);
        label.textContent='V'+(i+1)+(added?' · inserted':'');svg.append(label);
      }
    }else if(k.anchor.anchor_view_mm){
      const [cx,cy]=projectPoint(k.anchor.anchor_view_mm);
      svg.append(regionSvg('circle',{cx,cy,r:7,stroke:'#f0b4ff','stroke-width':2,fill:'none'}));
    }
  }
  if(!atlas.atlasLabels.checked)return;
  const labeled=new Set();
  const ranked=k.regions.slice().sort((a,b)=>((b.id===picked)-(a.id===picked))+(b.count-a.count)/100000.);
  for(const r of ranked){
    if(occupied.length>=38||!visible(r))continue;
    if(r.id!==picked&&(labeled.has(r.identity)||(r.part!==3&&!r.level)))continue;
    const xy=projectPoint(r.anchor_view_mm);
    const label=shortId(r.identity);
    const bounds=[Math.min(width-80,Math.max(50,xy[0]+15)),Math.min(height-15,Math.max(14,xy[1]-10))];
    if(r.id!==picked&&occupied.some(v=>Math.abs(bounds[0]-v[0])<Math.max(62,label.length*3.2)&&Math.abs(bounds[1]-v[1])<22))continue;
    labeled.add(r.identity);occupied.push(bounds);
    if(atlas.atlasLines.checked)addLine(xy,bounds,'#b8cad6');
    const tag=document.createElement('button');
    tag.className='lmPin';tag.textContent=label;
    tag.style.left=bounds[0]+'px';tag.style.top=bounds[1]+'px';
    tag.onclick=()=>{atlas.atlasRegion.value=String(r.id);showAtlasRegion();resetColors();};
    overlay.append(tag);
  }
}
function selectAtlasVertex(i){
  atlas.atlasRegion.value=String(v7Decoded.region[i]-1);
  showAtlasRegion(i);
  resetColors();
}
for(const id of ['atlasPart','atlasLevel','atlasSide','atlasLane','atlasFrame','atlasUnknown'])atlas[id].onchange=resetColors;
atlas.atlasRegion.onchange=()=>{showAtlasRegion();resetColors();};
for(const id of ['atlasLabels','atlasLines','atlasEvidence'])atlas[id].onchange=draw;
const recoveryView=Object.values(data).some(s=>s.v7.recovery);
colors.value=recoveryView?'atlasRelative':'atlasIdentity';
if(recoveryView)atlas.atlasEvidence.checked=true;
