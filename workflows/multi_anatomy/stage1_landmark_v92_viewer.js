parts.push('Other','UNKNOWN');
const otherColor=[.64,.61,.57], unknownColor=[.40,.43,.46];
partColorsV8.push(otherColor,unknownColor);
options(atlas.atlasPart,[['','All anatomical parts'],...parts.map((label,i)=>[i,label])]);
Object.assign(armNames,{
  S0:'S0 · Original D1-M1 with frozen R2-61',
  S1:'S1 · D1-M1 with frozen E1-61',
  S2:'S2 · D1-M1 with expanded Other supervision',
  'S2-UNKNOWN':'S2 · D1-M1 with calibrated UNKNOWN',
});
const foregroundSemanticModes = {
  atlasR2Semantic:'S0',
  atlasE1Semantic:'S1',
  atlasS2Semantic:'S2',
  atlasCalibratedSemantic:'S2-UNKNOWN',
};
for(const [mode,label] of Object.entries({
  atlasR2Semantic:'Frozen R2-61 semantics',
  atlasE1Semantic:'Frozen E1-61 semantics',
  atlasS2Semantic:'Revised S2 semantics',
  atlasCalibratedSemantic:'Revised semantics with UNKNOWN',
  atlasObservedOther:'Other · observed non-target hard labels',
  atlasUncertain:'UNKNOWN · abstained observations',
  atlasRemovedTarget:'Removed from original target streams',
}))addInstanceColorOption(mode,label);
const foregroundReferenceModes = {
  atlasHistoricalSemantic:'common_semantic',
  atlasExpandedSemantic:'expanded_semantic',
};
if(Object.values(data).some(q=>q.v7.offline)){
  for(const [mode,label] of Object.entries({
    atlasHistoricalSemantic:'Historical semantic references · evaluator',
    atlasExpandedSemantic:'Expanded semantic references · evaluator',
  })){
    offline.add(mode);
    addInstanceColorOption(mode,label);
  }
}
const foregroundChoose = chooseAtlasMethod;
chooseAtlasMethod = function(){
  foregroundChoose();
  decoded.foregroundSemantic = Object.fromEntries(Object.entries(foregroundSemanticModes).map(
    ([mode,arm])=>[mode,decode(item.v7.views[arm].arrays.part,Uint8Array)]));
  const revised=item.v7.views['S2-UNKNOWN'].arrays;
  decoded.revised = decoded.foregroundSemantic.atlasCalibratedSemantic;
  decoded.removed = decode(revised.removed,Uint8Array);
  decoded.foregroundReference = {};
  if(item.v7.offline){
    for(const [mode,key] of Object.entries(foregroundReferenceModes)){
      decoded.foregroundReference[mode]=decode(item.v7.offline[key],Uint8Array);
    }
  }
};
const foregroundAppearance = v7Appearance;
v7Appearance = function(layer,mode){
  const selected=decoded.part;
  const override=decoded.foregroundSemantic[mode] ||
    (evaluator()&&decoded.foregroundReference[mode]) ||
    (['atlasObservedOther','atlasUncertain','atlasRemovedTarget'].includes(mode)&&decoded.revised);
  if(override)decoded.part=override;
  const base=foregroundAppearance(layer,mode);
  decoded.part=selected;
  if(!base)return base;
  if(mode==='atlasObservedOther')return i=>decoded.revised[i]===4?otherColor:grayV8;
  if(mode==='atlasUncertain')return i=>decoded.revised[i]===5?[.61,.63,.66]:grayV8;
  if(mode==='atlasRemovedTarget')return i=>decoded.removed[i]?[.98,.71,.34]:grayV8;
  if(override)return i=>partColorsV8[override[i]];
  if(mode==='atlasIdentity'||mode==='atlasUnknownColor')return i=>selected[i]>=4?partColorsV8[selected[i]]:base(i);
  return base;
};
const foregroundRegion = showAtlasRegion;
showAtlasRegion = function(vertex){
  foregroundRegion(vertex);
  atlas.atlasSequence.append(' · '+decoded.part.filter(k=>k===4).length+' Other · '+
    decoded.part.filter(k=>k===5).length+' UNKNOWN');
  if(vertex===undefined)return;
  const detail='\nSemantic label '+parts[decoded.part[vertex]]+
    (decoded.removed[vertex]?' · excluded from the original target streams by revised foreground':'');
  atlas.atlasReadout.append(detail);
  atlas.atlasDetail.append(detail);
};
const foregroundLegend = atlasLegend;
atlasLegend = function(){
  foregroundLegend();
  if(colors.value==='atlasRemovedTarget')legend.append(' · Amber excluded from all revised target streams');
  if(colors.value==='atlasObservedOther')legend.append(' · Neutral tan predicted Other');
  if(colors.value==='atlasUncertain')legend.append(' · Neutral gray rejected as UNKNOWN');
  if(colors.value in foregroundSemanticModes || colors.value in foregroundReferenceModes ||
     colors.value==='atlasPartColor')legend.append(' · Neutral tan Other · neutral gray UNKNOWN');
};
