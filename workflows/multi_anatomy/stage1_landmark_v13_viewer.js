(() => {
const v13Colors={
  v13Level:"Absolute vertebral level",v13Relative:"Relative vertebral position",
  v13Sacrum:"Sacrum anchor support",v13TP:"Independent TP chain",
  v13SAP:"Independent SAP chain",v13SP:"SP supporting observations",v13Flags:"Duplicates and outliers"
};
for(const [k,v] of Object.entries(v13Colors))addInstanceColorOption(k,v);
const v13Offline=Object.values(data).some(q=>q.v7.offline);
if(v13Offline){
  for(const [k,v] of [["v13Expected","Qualified reference levels · evaluator"],["v13Error","Absolute level errors · evaluator"],
                      ["v13Oracle","Oracle comparison · evaluator"]]){
    offline.add(k);addInstanceColorOption(k,v);
  }
}
const numberForm=document.createElement('div');
function numberingSelect(name, entries){
  const field=document.createElement('label');
  const menu=document.createElement('select');
  field.textContent=name;
  options(menu,entries);
  field.append(menu);
  numberForm.append(field);
  return menu;
}
const inputArm=numberingSelect('Cluster input',[['A0','A0'],['J0','J0'],['JH','J-Hard'],['R2','R2']]);
const rules=numberingSelect('Labeling rule',[['C0','C0 · Ordered'],['C1','C1 · TP'],['C2','C2 · SAP'],
  ['C3','C3 · TP and SAP'],['C4','C4 · TP, SAP and SP']]);
const levelMenu=numberingSelect('Level filter',[['','All levels'],[1,'L1'],[2,'L2'],[3,'L3'],[4,'L4'],[5,'L5'],[6,'Sacrum']]);
const v13OracleMenu=v13Offline?numberingSelect('Oracle',[['A','Anchor'],['C','Instances'],['AC','Anchor and instances'],
  ['AC_start','Anchor, instances and start']]):null;
const flagged=document.createElement('input');
flagged.type='checkbox';
const flaggedLabel=document.createElement('label');
flaggedLabel.append(flagged,' Hide suspected duplicates and outliers');
numberForm.append(flaggedLabel);
const onlyNumbered=document.createElement('input');
onlyNumbered.type='checkbox';
const onlyLabel=document.createElement('label');
onlyLabel.append(onlyNumbered,' Hide unresolved levels');
numberForm.append(onlyLabel);
atlas.atlasMethod.before(numberForm);
atlas.atlasMethod.hidden=true;
document.querySelector('label[for="atlasMethod"]').hidden=true;
const palette=[grayV8,[.34,.72,.98],[.99,.59,.23],[.40,.77,.49],[.94,.38,.53],[.91,.81,.39],[.69,.43,.88]];
let counted, v13Owner, v13Errors;
const previousChooseForV13=chooseAtlasMethod;
chooseAtlasMethod=function(){
  previousChooseForV13();
  [inputArm.value,rules.value]=atlas.atlasMethod.value.split('/');
  counted=Object.fromEntries(Object.entries(currentMap.labeling.bins).map(([k,v])=>[k,decode(v,Uint8Array)]));
  v13Owner=decode(item.v7.offline?.owner,Uint8Array);
  v13Errors=decode(currentMap.offline?.level_error,Uint8Array);
};
function switchNumbering(){
  atlas.atlasMethod.value=inputArm.value+'/'+rules.value;
  atlas.atlasMethod.dispatchEvent(new Event('change'));
}
inputArm.onchange=rules.onchange=switchNumbering;
levelMenu.onchange=flagged.onchange=onlyNumbered.onchange=resetColors;
if(v13OracleMenu)v13OracleMenu.onchange=resetColors;
const earlierV13Appearance=v7Appearance;
v7Appearance=function(layer,mode){
  const base=earlierV13Appearance(layer,mode);
  if(!base)return base;
  const l=levelMenu.value;
  const oracle=v13OracleMenu&&evaluator()
    ? decode(currentMap.offline?.oracle_levels?.[v13OracleMenu.value],Uint8Array) : [];
  for(let i=0;i<counted.absolute.length;i++){
    const lev=decoded.part[i]===3?6:counted.absolute[i];
    if((l&&Number(l)!==lev)||(flagged.checked&&counted.flags[i])||
       (onlyNumbered.checked&&lev===0))v7Visible[i]=0;
  }
  return i=>{
    const sac=decoded.part[i]===3, lev=sac?6:counted.absolute[i];
    if(mode==='v13Level')return palette[lev]||grayV8;
    if(mode==='v13Relative')return palette[sac?6:counted.relative[i]]||grayV8;
    if(mode==='v13Sacrum')return counted.sacrum[i]?[.88,.58,.97]:grayV8;
    if(mode==='v13TP')return counted.family[i]&1?palette[counted.relative[i]||1]:grayV8;
    if(mode==='v13SAP')return counted.family[i]&2?palette[counted.relative[i]||2]:grayV8;
    if(mode==='v13SP')return counted.family[i]&4?palette[counted.relative[i]||3]:grayV8;
    if(mode==='v13Flags')return counted.flags[i]===1?[1,.71,.27]:counted.flags[i]?[.94,.38,.35]:grayV8;
    if(mode==='v13Expected'&&evaluator())return palette[v13Owner[i]]||grayV8;
    if(mode==='v13Error'&&evaluator())return [grayV8,[.32,.78,.55],[.94,.38,.35],[.94,.72,.27]][v13Errors[i]];
    if(mode==='v13Oracle'&&evaluator())return palette[oracle[i]]||grayV8;
    return base(i);
  };
};
const earlierV13Detail=showAtlasRegion;
showAtlasRegion=function(vertex){
  earlierV13Detail(vertex);
  const item=currentMap.regions[Number(atlas.atlasRegion.value)]?.numbering;
  if(item){
    atlas.atlasDetail.textContent+='\n'+(item.level?'L'+item.level:'UNKNOWN_LEVEL')+
      ' · relative position '+(item.relative??'—')+' · evidence '+item.evidence.toFixed(2)+
      '\nSupporting chains '+item.families.map(k=>parts[k]).join(', ')+
      '\nAlternative levels '+item.alternative_levels.map(k=>'L'+k).join(', ')+
      '\n'+item.reason+(item.duplicate?' · suspected duplicate':'')+(item.outlier?' · outlier':'');
    atlas.atlasReadout.textContent=atlas.atlasDetail.textContent;
  }
  const info=currentMap.labeling;
  const text=Object.entries(info.chain_counts).map(([k,v])=>k+' '+v).join(' · ');
  const anchor=info.anchor.interval?.map(v=>v.toFixed(1)).join(' to ');
  const difference=evaluator()?currentMap.offline?.anchor_error_mm:null;
  atlas.atlasSequence.textContent+='\n'+text+' · '+info.reason+
    (anchor?' · sacral edge '+anchor+' mm':'')+(difference!=null?' · reference edge error '+difference.toFixed(1)+' mm':'');
};
const earlierV13Overlay=renderAtlas;
renderAtlas=function(width,height){
  earlierV13Overlay(width,height);
  if(blinded()||colors.value!=='v13Sacrum')return;
  const ends=currentMap.labeling.anchor.markers.map(projectPoint);
  if(ends.length!==2)return;
  const svg=regionSvg('svg',{width:'100%',height:'100%','aria-hidden':'true'});
  overlay.append(svg);
  svg.append(regionSvg('line',{x1:ends[0][0],y1:ends[0][1],x2:ends[1][0],y2:ends[1][1],stroke:'#f3bbff','stroke-width':3}));
  for(const [cx,cy] of ends)svg.append(regionSvg('circle',{cx,cy,r:5,fill:'#f3bbff'}));
};
const earlierV13Update=updateAtlas;
updateAtlas=function(){
  earlierV13Update();
  if(v13OracleMenu)v13OracleMenu.parentElement.hidden=!evaluator();
};
colors.value='v13Level';
})();
