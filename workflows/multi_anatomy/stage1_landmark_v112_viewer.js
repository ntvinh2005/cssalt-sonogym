const refinementModes = {
  atlasSemanticChanged:'Semantic reassignments',
  atlasInstanceChanged:'Instance-only changes',
  atlasGraphMerged:'Accepted merges',
  atlasGraphSplit:'Accepted splits',
};
for(const [mode, title] of Object.entries(refinementModes))addInstanceColorOption(mode,title);
if(Object.values(data).some(q=>q.v7.offline)){
  offline.add('atlasSemanticCorrection');
  addInstanceColorOption('atlasSemanticCorrection','Semantic correction outcomes · evaluator');
}
const editPanel=document.createElement('div');
const editTitle=document.createElement('label');
editTitle.htmlFor='v112Operation';
editTitle.textContent='Inspect accepted graph operation';
const editSelect=document.createElement('select');
editSelect.id='v112Operation';
const editInfo=document.createElement('pre');
editInfo.style.whiteSpace='pre-wrap';
editInfo.id='v112GraphEvidence';
editPanel.append(editTitle,editSelect,editInfo);
atlas.atlasRegion.after(editPanel);

let editMasks, editOperations, editOutcome;
const v112Choose=chooseAtlasMethod;
chooseAtlasMethod=function(){
  v112Choose();
  editOperations=currentMap.operations || [];
  editMasks=Object.fromEntries(Object.keys(refinementModes).map(mode=>[mode,decode(currentMap[mode],Uint8Array)]));
  editOutcome=decode(currentMap.offline?.semantic_correction,Uint8Array);
  options(editSelect,[['','All operations'],...editOperations.map((op,i)=>[i,op.kind.replaceAll('_',' ')+' · '+op.points+' points'])]);
  editPanel.hidden=editOperations.length===0;
  editInfo.textContent='';
};
function updateEdit(){
  const op=editSelect.value===''?null:editOperations[Number(editSelect.value)];
  if(!op){editInfo.textContent='';draw();return;}
  const probabilities=op.evidence.weighted_part_probability;
  const lines=[op.points+' measured points',
    'Objective reduction '+op.gain.toFixed(3),
    'Pre-edit class '+[...new Set(op.original_class)].map(k=>parts[k]).join(', '),
    'Post-edit class '+parts[op.final_class],
    'Pre-edit group '+[...new Set(op.original_assignment)].join(', ')+' → group '+op.final_assignment];
  if(probabilities) lines.push('Frozen class probabilities '+probabilities.map((p,k)=>parts[k]+' '+p.toFixed(3)).join(' · '));
  if(evaluator()&&currentMap.offline?.edit_quality){
    const quality=currentMap.offline.edit_quality[Number(editSelect.value)];
    lines.push('Qualified relationship outcome '+quality.outcome,
      'Corrected '+quality.semantic_corrected+' · harmed '+quality.semantic_harmed+' · unknown '+quality.unknown);
  }
  for(const edge of op.edges) lines.push('Nodes '+edge.nodes.join(' / ')+' · affinity '+edge.affinity.toFixed(3)+' · '+edge.distance_mm.toFixed(2)+' mm');
  editInfo.textContent=lines.join('\n');
  draw();
}
editSelect.onchange=updateEdit;
const v112Appearance=v7Appearance;
v7Appearance=function(layer,mode){
  const base=v112Appearance(layer,mode);
  if(!base)return base;
  const mask=editMasks[mode];
  if(mask?.length)return i=>mask[i]?[1,.58,.22]:grayV8;
  if(mode==='atlasSemanticCorrection' && evaluator() && editOutcome.length){
    const colorsByOutcome=[grayV8,[.26,.85,.55],[.96,.36,.31],[.59,.62,.69]];
    return i=>colorsByOutcome[editOutcome[i]];
  }
  return base;
};
const v112Render=renderAtlas;
renderAtlas=function(width,height){
  v112Render(width,height);
  if(blinded() || editSelect.value==='')return;
  const op=editOperations[Number(editSelect.value)];
  if(!op)return;
  const svg=regionSvg('svg',{width:'100%',height:'100%','aria-hidden':'true'});
  overlay.append(svg);
  for(const edge of op.edges){
    const [x1,y1]=projectPoint(edge.xyz[0]);
    const [x2,y2]=projectPoint(edge.xyz[1]);
    svg.append(regionSvg('line',{x1,y1,x2,y2,stroke:edge.affinity>.5?'#9beaba':'#ff9b80','stroke-width':2}));
  }
};
const v112Legend=atlasLegend;
atlasLegend=function(){
  v112Legend();
  if(colors.value==='atlasSemanticCorrection')legend.append(' · green correct · red incorrect · gray unqualified');
};
