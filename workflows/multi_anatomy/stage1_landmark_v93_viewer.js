parts.push('Other','UNKNOWN');
const otherColor=[.64,.61,.57], unknownColor=[.50,.54,.57];
partColorsV8.push(otherColor,unknownColor);
options(atlas.atlasPart,[['','All anatomical parts'],...parts.map((label,i)=>[i,label])]);
Object.assign(armNames,{
  G0:'G0 · Original R2-61 and D1-M1',
  S2:'S2 · Five-class replacement',
  G1:'G1 · R2-61 with S2 Other gate',
  G2:'G2 · R2-61 with binary Other gate',
});
const filterLayers = {
  atlasR2Semantic:'Original R2-61 semantics',
  atlasS2Other:'S2 Other probability',
  atlasRetained:'Retained target points',
  atlasRejectedOther:'Rejected target points',
  atlasOther:'Displayed Other',
  atlasUncertain:'Displayed UNKNOWN',
};
if(Object.values(data).some(q=>q.v7.conservativeForeground.other_score_binary)){
  filterLayers.atlasBinaryOther='Binary Other probability';
}
for(const [mode,label] of Object.entries(filterLayers))addInstanceColorOption(mode,label);
if(Object.values(data).some(q=>q.v7.offline)){
  offline.add('atlasExpandedSemantic');
  addInstanceColorOption('atlasExpandedSemantic','Expanded semantic references · evaluator');
}
const filterBaseChoose=chooseAtlasMethod;
chooseAtlasMethod=function(){
  filterBaseChoose();
  const f=item.v7.conservativeForeground;
  const method=atlas.atlasMethod.value;
  decoded.filterArm=method==='G1'||method==='G2'?method:f.comparison;
  const arrays=item.v7.views[decoded.filterArm].arrays;
  decoded.originalPart=decode(f.original_part,Uint8Array);
  decoded.originalEligible=decode(item.v7.views.G0.arrays.eligible,Uint8Array);
  decoded.eligible=decode(currentMap.arrays.eligible,Uint8Array);
  decoded.retained=decode(arrays.eligible,Uint8Array);
  decoded.rejected=decode(arrays.removed,Uint8Array);
  decoded.filterDisplay=decode(arrays.part,Uint8Array);
  decoded.s2Other=decode(f.other_score_s2,Uint16Array);
  decoded.binaryOther=f.other_score_binary?decode(f.other_score_binary,Uint16Array):null;
  decoded.expandedSemantic=item.v7.offline?decode(item.v7.offline.expanded_semantic,Uint8Array):null;
};
const filterBaseAppearance=v7Appearance;
v7Appearance=function(layer,mode){
  const selected=decoded.part;
  const originalModes=['atlasR2Semantic','atlasS2Other','atlasBinaryOther','atlasRetained','atlasRejectedOther'];
  const override=originalModes.includes(mode)?decoded.originalPart:
    evaluator()&&mode==='atlasExpandedSemantic'?decoded.expandedSemantic:null;
  if(override)decoded.part=override;
  const base=filterBaseAppearance(layer,mode);
  decoded.part=selected;
  if(!base)return base;
  const score=mode==='atlasS2Other'?decoded.s2Other:mode==='atlasBinaryOther'?decoded.binaryOther:null;
  if(score)return i=>{
    const q=score[i]/65535;
    return [.23+.71*q,.31+.24*q,.48-.27*q];
  };
  if(mode==='atlasRetained')return i=>decoded.retained[i]?partColorsV8[decoded.originalPart[i]]:grayV8;
  if(mode==='atlasRejectedOther')return i=>decoded.rejected[i]
    ? (decoded.filterDisplay[i]===4?otherColor:unknownColor):grayV8;
  if(mode==='atlasOther')return i=>selected[i]===4?otherColor:grayV8;
  if(mode==='atlasUncertain')return i=>selected[i]===5?unknownColor:grayV8;
  if(override)return i=>partColorsV8[override[i]];
  if(mode==='atlasIdentity'||mode==='atlasUnknownColor')return i=>selected[i]>=4?partColorsV8[selected[i]]:base(i);
  return base;
};
const filterBaseRegion=showAtlasRegion;
showAtlasRegion=function(vertex){
  filterBaseRegion(vertex);
  const rejected=decoded.rejected.reduce((count,value)=>count+value,0);
  atlas.atlasSequence.append(' · '+decoded.filterArm+' vetoed '+rejected+' original target points');
  if(vertex===undefined)return;
  const binary=decoded.binaryOther?' · binary '+(decoded.binaryOther[vertex]/65535).toFixed(3):'';
  const original=parts[decoded.originalPart[vertex]];
  const shown=parts[decoded.part[vertex]];
  const entered=decoded.originalEligible[vertex]?'originally eligible':'originally outside TP/SAP/SP streams';
  const compared=decoded.rejected[vertex]?'vetoed as '+parts[decoded.filterDisplay[vertex]]:
    decoded.retained[vertex]?'retained with original class':'outside target streams';
  const line='\nR2-61 '+original+' · '+entered+'\nDisplayed '+shown+
    '\nOther probability · S2 '+(decoded.s2Other[vertex]/65535).toFixed(3)+binary+
    '\n'+decoded.filterArm+' · '+compared;
  atlas.atlasReadout.append(line);
  atlas.atlasDetail.append(line);
};
const filterBaseLegend=atlasLegend;
atlasLegend=function(){
  filterBaseLegend();
  if(colors.value==='atlasS2Other'||colors.value==='atlasBinaryOther')legend.append(' · Blue low · orange high');
  if(colors.value==='atlasRejectedOther')legend.append(' · '+decoded.filterArm+' · tan Other · gray UNKNOWN');
  if(colors.value==='atlasRetained')legend.append(' · '+decoded.filterArm+' · colored by original target class');
  if(colors.value==='atlasOther'||colors.value==='atlasPartColor')legend.append(' · Tan Other · gray UNKNOWN');
};
