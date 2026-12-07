const centerControls = byId('atlasCenterControls');
const acceptedCenters = byId('atlasAcceptedCenters');
const candidateCenters = byId('atlasCandidateCenters');
const voteVectors = byId('atlasVotes');
const armNames = {
  C0:'V8 C0 · connected components',
  C1:'V8 C1 · measured clusters',
  M1:'V9 M1 · complete-link',
  XYZ:'XYZ · complete-link',
  'D1-XYZ':'D1 · XYZ centers',
  'D1-M1':'D1 · M1 embedding centers',
  D2:'D2 · predicted vote centers',
};
const duplicateOption = 'atlasDuplicateInstances';
if(Object.values(data).some(q=>q.v7.offline)){
  offline.add(duplicateOption);
  addInstanceColorOption(duplicateOption, 'Duplicate pure instances · evaluator');
}
const centerBaseAppearance = v7Appearance;
v7Appearance = function(layer, mode){
  const base = centerBaseAppearance(layer, mode);
  if(!base || !evaluator() || mode !== duplicateOption || !decoded.duplicate) return base;
  return i=>decoded.duplicate[i]?instanceColor(decoded.duplicate[i]):grayV8;
};
const centerBaseChoose = chooseAtlasMethod;
chooseAtlasMethod = function(){
  centerBaseChoose();
  centerControls.hidden = !currentMap.centers;
  byId('atlasVotesToggle').hidden = !currentMap.votes?.length;
  decoded.duplicate = currentMap.offline ? decode(currentMap.offline.duplicate, Uint16Array) : null;
};
const centerBaseInitialize = initializeAtlas;
initializeAtlas = function(){
  centerBaseInitialize();
  for(const option of atlas.atlasMethod.options){
    option.textContent = (armNames[option.value] || option.value) +
      (option.value === item.v7.method ? ' · locked on calibration' : '');
  }
};
const centerBaseRegion = showAtlasRegion;
showAtlasRegion = function(vertex){
  centerBaseRegion(vertex);
  if(!currentMap.centers) return;
  const accepted = currentMap.centers.filter(q=>q.accepted).length;
  atlas.atlasSequence.append(' · '+accepted+' accepted centers · '+
    (currentMap.centers.length-accepted)+' unaccepted candidates');
  const center = currentMap.centers.find(q=>q.accepted&&q.cluster===Number(atlas.atlasRegion.value));
  if(center){
    const line = '\nCenter supported by '+center.basin_points+' measured points in the initial density basin';
    atlas.atlasDetail.append(line);
    atlas.atlasReadout.append(line);
  }
};
const centerBaseRender = renderAtlas;
renderAtlas = function(width, height){
  centerBaseRender(width, height);
  if(blinded() || !currentMap.centers || !active.A_fused?.check.checked) return;
  const svg = regionSvg('svg',{class:'instanceCenterOverlay',width:'100%',height:'100%','aria-hidden':'true'});
  overlay.append(svg);
  const points = active.A_fused.xyzArray;
  const selected = Number(atlas.atlasRegion.value);
  const part = atlas.atlasPart.value;
  if(voteVectors.checked){
    for(const [i, ...vote] of currentMap.votes || []){
      if(v7Visible && !v7Visible[i]) continue;
      const [x1,y1] = projectPoint(points.subarray(3*i,3*i+3));
      const [x2,y2] = projectPoint(vote);
      svg.append(regionSvg('line',{x1,y1,x2,y2,stroke:'#a1d7f6','stroke-width':1,opacity:.45,class:'instanceVoteVector'}));
      svg.append(regionSvg('circle',{cx:x2,cy:y2,r:1.6,fill:'#a1d7f6',opacity:.65}));
    }
  }
  for(const q of currentMap.centers){
    if(part!=='' && Number(part)!==q.part || selected>=0 && selected!==q.cluster) continue;
    if(q.accepted && (!acceptedCenters.checked ||
       !currentMap.regions[q.cluster].vertices.some(i=>!v7Visible || v7Visible[i]))) continue;
    if(!q.accepted && !candidateCenters.checked) continue;
    const [x,y] = projectPoint(q.view_mm);
    const marker = q.accepted
      ? regionSvg('path',{d:`M${x} ${y-6}L${x+6} ${y}L${x} ${y+6}L${x-6} ${y}Z`,
        stroke:'#defaf4','stroke-width':1.4,fill:'#37ad9f',class:'instanceAcceptedCenter'})
      : regionSvg('circle',{cx:x,cy:y,r:5,stroke:'#ffb774','stroke-dasharray':'2 1',
        'stroke-width':1.7,fill:'none',class:'instanceCandidateCenter'});
    const title = regionSvg('title',{});
    title.textContent = parts[q.part]+' · '+q.status+' · '+q.basin_points+' initial basin points';
    marker.append(title);
    svg.append(marker);
  }
};
const centerBaseLegend = atlasLegend;
atlasLegend = function(){
  centerBaseLegend();
  if(currentMap.centers) legend.append(' · Turquoise diamonds accepted · orange rings unaccepted');
  if(currentMap.votes?.length && voteVectors.checked) legend.append(' · Blue lines measured point to predicted center vote');
};
for(const control of [acceptedCenters,candidateCenters,voteVectors]) control.onchange=draw;
