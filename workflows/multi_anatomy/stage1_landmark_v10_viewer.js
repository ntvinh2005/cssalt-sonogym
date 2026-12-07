parts.push('Other','UNKNOWN');
partColorsV8.push([.64,.61,.57],[.50,.54,.57]);
options(atlas.atlasPart,[['','All anatomical parts'],...parts.map((label,i)=>[i,label])]);
colors.querySelector('[value="atlasOriginal"]').textContent = 'Frozen G0 instances';
colors.querySelector('[value="atlasIdentity"]').textContent = 'Instances from selected arm';
colors.querySelector('[value="atlasEmbedding"]').remove();
const graphLayers = {
  atlasR2Original: 'Original R2-61 semantics',
  atlasS2Other: 'S2 Other probability',
  atlasGraphNodes: 'Graph superpoints',
  atlasGraphLocal: 'Local graph edges',
  atlasGraphLong: 'Long-range graph edges',
  atlasGraphSame: 'Graph affinity for same instance',
  atlasGraphDifferent: 'Graph affinity for different instances',
  atlasMerge: 'Accepted merge operations',
  atlasSplit: 'Accepted split operations',
  atlasGraphReassign: 'Accepted reassignment operations',
  atlasGraphDiscover: 'Accepted discovery operations',
};
for(const [key,label] of Object.entries(graphLayers))addInstanceColorOption(key,label);
if(Object.values(data).some(q=>q.v7.offline?.expanded_semantic)){
  offline.add('atlasExpandedSemantic');
  addInstanceColorOption('atlasExpandedSemantic','Source-qualified anatomy · evaluator');
}
const operationLayers = {atlasMerge:1,atlasSplit:2,atlasGraphReassign:4,atlasGraphDiscover:8};
const operationNames = ['merge','split','reassign','discover'];
const graphEdgeLayers = new Set(['atlasGraphLocal','atlasGraphLong','atlasGraphSame','atlasGraphDifferent']);
const graphMethods = {
  B0: 'B0 · Frozen G0',
  B1: 'B1 · Frozen V10 A2',
  B2: 'B2 · Frozen V10 A4',
  T8: 'T8 · Eight fitting anatomies',
  T12: 'T12 · Twelve fitting anatomies',
  T16: 'T16 · Sixteen fitting anatomies',
  A0: 'A0 · Frozen G0',
  A1: 'A1 · Geometric affinity',
  A2: 'A2 · Learned affinity',
  A3: 'A3 · Learned affinity with ownership negatives',
  A4: 'A4 · Learned affinity with hard examples',
};
const graphControls = document.createElement('div');
graphControls.id = 'atlasGraphControls';
graphControls.hidden = true;
const graphEdgeLabel = document.createElement('label');
graphEdgeLabel.textContent = 'Inspect graph edge';
graphEdgeLabel.htmlFor = 'atlasGraphEdge';
const graphEdgePicker = document.createElement('select');
graphEdgePicker.id = 'atlasGraphEdge';
const graphEdgeReadout = document.createElement('pre');
graphEdgeReadout.id = 'atlasGraphEdgeReadout';
graphEdgeReadout.style.whiteSpace = 'pre-wrap';
graphControls.append(graphEdgeLabel,graphEdgePicker,graphEdgeReadout);
atlas.atlasControls.append(graphControls);

let loadedGraph, graphView, graphArm, graphScore, graphOperations, inspectedNode = -1;
const graphBaseChoose = chooseAtlasMethod;
chooseAtlasMethod = function(){
  graphBaseChoose();
  const graph = item.v7.graph;
  if(graph !== loadedGraph){
    const edge = decode(graph.edge,Uint16Array);
    const incident = Array.from({length:graph.nodes},()=>[]);
    for(let i=0;i<graph.edges;i++){
      incident[edge[2*i]].push(i);
      incident[edge[2*i+1]].push(i);
    }
    graphView = {
      vertexNode:decode(graph.vertex_node,Uint16Array),
      xyz:Float32Array.from(decode(graph.node_xyz,Int16Array),x=>x*.1),
      part:decode(graph.node_part,Uint8Array),
      size:decode(graph.node_size,Uint16Array),
      initial:decode(graph.node_g0,Uint16Array),
      edge, incident, local:decode(graph.edge_local,Uint8Array),
      features:decode(graph.features,Uint16Array),
      semantic:decode(graph.r2,Uint8Array),
      s2Other:decode(graph.s2_other,Uint16Array),
    };
    loadedGraph = graph;
  }
  const arm = atlas.atlasMethod.value;
  graphArm = arm === (graph.baseline_arm || 'A0') ? graph.illustrated : arm;
  graphScore = decode(graph.probability[graphArm],Uint16Array);
  graphOperations = decode(currentMap.operation_mask,Uint8Array);
  inspectedNode = -1;
  graphControls.hidden = true;
};
const graphBaseInit = initializeAtlas;
initializeAtlas = function(){
  graphBaseInit();
  for(const option of atlas.atlasMethod.options){
    option.textContent = graphMethods[option.value] || option.value;
    if(option.value === item.v7.method)option.textContent += ' · development selection';
  }
};
function graphEdgeText(edgeIndex){
  const a = graphView.edge[2*edgeIndex], b = graphView.edge[2*edgeIndex+1];
  const kind = graphView.local[edgeIndex] ? 'Local' : 'Long range';
  const p = graphScore[edgeIndex]/65535;
  return kind+' · '+(a===inspectedNode ? b+1 : a+1)+' · P(same) '+p.toFixed(3);
}
function updateGraphEdge(){
  graphEdgeReadout.textContent = '';
  if(graphEdgePicker.value === '')return;
  const index = Number(graphEdgePicker.value);
  const a = graphView.edge[2*index], b = graphView.edge[2*index+1];
  const p = graphScore[index]/65535;
  const width = loadedGraph.feature_names.length;
  const details = loadedGraph.feature_names.map((name,j)=>{
    const feature = loadedGraph.feature_min[j] + loadedGraph.feature_step[j] * graphView.features[index*width+j];
    return name+' '+feature.toFixed(4);
  });
  graphEdgeReadout.textContent = 'Edge '+(index+1)+' · nodes '+(a+1)+' and '+(b+1)+
    '\n'+graphArm+' · P(same) '+p.toFixed(3)+' · P(different) '+(1-p).toFixed(3)+'\n'+details.join('\n');
}
graphEdgePicker.onchange = ()=>{updateGraphEdge();draw();};
const graphBaseShow = showAtlasRegion;
showAtlasRegion = function(vertex){
  graphBaseShow(vertex);
  inspectedNode = vertex===undefined ? -1 : graphView.vertexNode[vertex]-1;
  const actions = operationNames.map(k=>currentMap.action_counts[k]+' '+k);
  atlas.atlasSequence.append(' · '+loadedGraph.nodes+' graph nodes · '+loadedGraph.edges+' edges · '+actions.join(' · '));
  const showPanel = inspectedNode >= 0 && graphView.incident[inspectedNode].length > 0;
  graphControls.hidden = blinded() || !showPanel;
  if(showPanel && !blinded()){
    const edges = graphView.incident[inspectedNode].slice().sort((a,b)=>
      graphView.local[b]-graphView.local[a] || Math.abs(graphScore[b]-32767.5)-Math.abs(graphScore[a]-32767.5) || a-b);
    options(graphEdgePicker,edges.map(i=>[i,graphEdgeText(i)]));
    updateGraphEdge();
  }
  if(vertex === undefined || blinded())return;
  const other = '\nS2 Other probability '+(graphView.s2Other[vertex]/65535).toFixed(3);
  let detail = '\nOutside the frozen target stream';
  if(inspectedNode >= 0){
    const initial = graphView.initial[inspectedNode];
    const touched = operationNames.filter((_,j)=>(graphOperations[inspectedNode] & (1<<j))!==0);
    detail = '\nGraph node '+(inspectedNode+1)+' · '+graphView.size[inspectedNode]+' vertices · '+
      graphView.incident[inspectedNode].length+' candidate edges'+
      '\nInitial G0 assignment '+(initial ? initial-1 : 'unassigned')+
      '\nOperations '+(touched.length ? touched.join(', ') : 'none');
  }
  atlas.atlasDetail.append(other+detail);
  atlas.atlasReadout.append(other+detail);
};
const graphBaseAppearance = v7Appearance;
v7Appearance = function(layer,mode){
  const displayed = decoded.part;
  const source = evaluator() && mode === 'atlasExpandedSemantic'
    ? item.v7.offline?.expanded_semantic : null;
  const referencePart = source ? decode(source,Uint8Array) : null;
  if(referencePart)decoded.part = referencePart;
  if(mode === 'atlasR2Original' || mode === 'atlasS2Other')decoded.part = graphView.semantic;
  const base = graphBaseAppearance(layer,mode);
  decoded.part = displayed;
  if(!base)return base;
  if(referencePart)return i=>partColorsV8[referencePart[i]];
  if(mode === 'atlasR2Original'){
    return i=>partColorsV8[graphView.semantic[i]];
  }
  if(mode === 'atlasS2Other'){
    return i=>{
      const p = graphView.s2Other[i]/65535;
      return [.23+.71*p,.31+.24*p,.48-.27*p];
    };
  }
  if(mode === 'atlasGraphNodes'){
    return i=>graphView.vertexNode[i] ? instanceColor(graphView.vertexNode[i]) : grayV8;
  }
  if(graphEdgeLayers.has(mode)){
    return i=>graphView.vertexNode[i] ? [.55,.61,.67] : grayV8;
  }
  if(mode in operationLayers){
    return i=>graphView.vertexNode[i] &&
      (graphOperations[graphView.vertexNode[i]-1] & operationLayers[mode]) !== 0
       ? instanceColor(graphView.vertexNode[i]) : grayV8;
  }
  return base;
};
const graphBaseRender = renderAtlas;
renderAtlas = function(width,height){
  graphBaseRender(width,height);
  const mode = colors.value;
  if(blinded() || !graphEdgeLayers.has(mode) || !active.A_fused?.check.checked)return;
  const visible = new Uint8Array(loadedGraph.nodes);
  for(let i=0;i<graphView.vertexNode.length;i++){
    const node = graphView.vertexNode[i]-1;
    if(node>=0&&(!v7Visible||v7Visible[i]))visible[node]=1;
  }
  const heads = graphView.edge;
  const eligible = [];
  const selected = inspectedNode>=0&&visible[inspectedNode] ? inspectedNode : -1;
  for(const index of selected>=0 ? graphView.incident[selected] : heads.subarray(0,loadedGraph.edges).keys()){
    if(selected<0 && (!visible[heads[2*index]] || !visible[heads[2*index+1]]))continue;
    if(mode==='atlasGraphLocal'&&!graphView.local[index] ||
       mode==='atlasGraphLong'&&graphView.local[index] ||
       mode==='atlasGraphSame'&&graphScore[index]<32768 ||
       mode==='atlasGraphDifferent'&&graphScore[index]>=32768)continue;
    eligible.push(index);
  }
  const selectedEdge = selected < 0 || graphEdgePicker.value==='' ? -1 : Number(graphEdgePicker.value);
  const svg = regionSvg('svg',{class:'anatomicalGraphOverlay',width:'100%',height:'100%','aria-hidden':'true'});
  overlay.append(svg);
  const drawEdge = (index, highlight)=>{
    const i = heads[2*index], j = heads[2*index+1];
    const [x1,y1] = projectPoint(graphView.xyz.subarray(i*3,i*3+3));
    const [x2,y2] = projectPoint(graphView.xyz.subarray(j*3,j*3+3));
    const p = graphScore[index]/65535;
    const color = mode==='atlasGraphLocal' ? '#72b7ef' :
      mode==='atlasGraphLong' ? '#cba0e1' : p>=.5 ? '#82e4af' : '#ff957a';
    svg.append(regionSvg('line',{x1,y1,x2,y2,stroke:highlight?'#fff4ba':color,
      'stroke-width':highlight?2.5:1,opacity:highlight?1:.34+.65*Math.abs(p-.5),
      class:'anatomicalGraphEdge'}));
  };
  // Limit overview strokes while keeping every incident edge available for inspection.
  const stride = Math.max(1,Math.ceil(eligible.length/850));
  for(let i=0;i<eligible.length;i+=stride)if(eligible[i]!==selectedEdge)drawEdge(eligible[i],false);
  if(eligible.includes(selectedEdge))drawEdge(selectedEdge,true);
};
const graphBaseLegend = atlasLegend;
atlasLegend = function(){
  graphBaseLegend();
  if(graphEdgeLayers.has(colors.value)){
    legend.append(' · '+graphArm+' edge evidence · select a measured point to inspect its neighbors');
  }else if(colors.value==='atlasS2Other'){
    legend.append(' · Blue low · orange high');
  }
};
