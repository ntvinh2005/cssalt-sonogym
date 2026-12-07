const hiddenInstances = new Map();
const requestedArm = new URLSearchParams(location.search).get('arm');
const chosenMap = initializeAtlas;
initializeAtlas = function(){
  chosenMap();
  if (requestedArm && item.v7.views[requestedArm]){
    atlas.atlasMethod.value = requestedArm;
    chooseAtlasMethod();
  }
};
const mapKey = () => item.session_label + '|' + atlas.atlasMethod.value;
function hiddenHere(){
  if(!hiddenInstances.has(mapKey())) hiddenInstances.set(mapKey(), new Set());
  return hiddenInstances.get(mapKey());
}
const actions = document.createElement('div');
const toggleInstance = document.createElement('button');
toggleInstance.id = 'toggleV111Instance';
toggleInstance.textContent = 'Hide or show selected instance';
const resetInstances = document.createElement('button');
resetInstances.id = 'resetV111Instances';
resetInstances.textContent = 'Show all instances';
const comparisonLink = document.createElement('a');
comparisonLink.id = 'v111Comparison';
comparisonLink.textContent = 'Compare side by side with B0';
comparisonLink.onclick = () => {
  const actor = location.pathname.endsWith('_actor.html');
  const arm = atlas.atlasMethod.value === 'B0' ? 'J1-D16' : atlas.atlasMethod.value;
  comparisonLink.href = (actor ? 'comparison_actor.html' : 'comparison.html') + '?arm=' + encodeURIComponent(arm);
};
comparisonLink.href = location.pathname.endsWith('_actor.html') ? 'comparison_actor.html' : 'comparison.html';
comparisonLink.target = '_blank';
comparisonLink.rel = 'noopener';
actions.append(toggleInstance, resetInstances, comparisonLink);
atlas.atlasRegion.after(actions);
toggleInstance.onclick = () => {
  const id = Number(atlas.atlasRegion.value);
  if(id < 0) return;
  const hidden = hiddenHere();
  if(hidden.has(id)) hidden.delete(id); else hidden.add(id);
  showAtlasRegion();
  resetColors();
};
resetInstances.onclick = () => {
  hiddenHere().clear();
  atlas.atlasRegion.value = '-1';
  showAtlasRegion();
  resetColors();
};
if(Object.values(data).some(q=>q.v7.offline)){
  offline.add('atlasSemanticError');
  addInstanceColorOption('atlasSemanticError', 'Semantic disagreements · evaluator');
}
embeddingOption.remove();
colors.querySelector('[value="atlasPartColor"]').textContent = 'Semantic classes';
colors.querySelector('[value="atlasOriginal"]').textContent = 'Frozen B0 clusters';
const measuredAppearance = v7Appearance;
v7Appearance = function(layer, mode){
  const base = measuredAppearance(layer, mode);
  if(!base) return base;
  const hidden = hiddenHere();
  if(hidden.size && v7Visible){
    for(let i=0;i<v7Visible.length;i++){
      if(hidden.has(decoded.current[i]-1)) v7Visible[i]=0;
    }
  }
  if(mode === 'atlasSemanticError' && evaluator()){
    const errors = decode(currentMap.offline?.semantic_error, Uint8Array);
    return i => errors[i] ? [.98,.31,.33] : grayV8;
  }
  return base;
};
if(Object.values(data).some(q=>q.v7.reference_embargo)){
  const note = document.createElement('p');
  note.textContent = 'Confirmation references remain sealed. All three measured predictions are available.';
  atlas.atlasSequence.before(note);
}
