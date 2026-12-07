const learnedEmbeddingMode = 'atlasEmbedding';
colors.querySelector('[value="atlasSplit"]').remove();
colors.querySelector('[value="atlasMerge"]').remove();
const instanceErrorModes = {
  atlasMixedInstances: ['merged', 'Merged instances · evaluator'],
  atlasFragmentedInstances: ['fragmented', 'Fragmented instances · evaluator'],
  atlasMissedInstances: ['missed', 'Missed references · evaluator'],
};
function addInstanceColorOption(value, label){
  const option = document.createElement('option');
  option.value = value;
  option.textContent = label;
  colors.append(option);
  return option;
}
const embeddingOption = addInstanceColorOption(learnedEmbeddingMode, 'Learned embedding · PCA colors');
if(Object.values(data).some(q=>q.v7.offline)){
  for(const [mode, [, title]] of Object.entries(instanceErrorModes)){
    offline.add(mode);
    addInstanceColorOption(mode, title);
  }
}
const choosePartInstanceMethod = chooseAtlasMethod;
chooseAtlasMethod = function(){
  choosePartInstanceMethod();
  decoded.embedding = decode(currentMap.arrays.embedding, Uint8Array);
  embeddingOption.disabled = !decoded.embedding.length;
  if(embeddingOption.disabled && colors.value === learnedEmbeddingMode) colors.value = 'atlasIdentity';
  decoded.instanceErrors = {};
  if(currentMap.offline){
    for(const [mode, [key]] of Object.entries(instanceErrorModes)){
      decoded.instanceErrors[mode] = decode(currentMap.offline[key], Uint16Array);
    }
  }
};
const partInstanceAppearance = v7Appearance;
v7Appearance = function(layer, mode){
  const base = partInstanceAppearance(layer, mode);
  if(!base) return base;
  if(mode === learnedEmbeddingMode && decoded.embedding.length){
    return i => [0, 1, 2].map(k => .16 + .80 * decoded.embedding[i * 3 + k] / 255);
  }
  const errors = decoded.instanceErrors[mode];
  if(evaluator() && errors?.length) return i => errors[i] ? instanceColor(errors[i]) : grayV8;
  return base;
};
const partInstanceLegend = atlasLegend;
atlasLegend = function(){
  partInstanceLegend();
  if(colors.value === learnedEmbeddingMode) legend.append(' · scene-wise first three embedding coordinates after PCA');
};
