// Exercise the standalone review in actual Chromium WebGL using DevTools.
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [chrome,root,prefix="anatomical_spine_map",indexRoot]=process.argv.slice(2);
const directory=mkdtempSync(join(tmpdir(),'sonogym-v7-browser-'));
const child=spawn(chrome,[
  '--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
  '--disable-dev-shm-usage','--disable-background-networking','--no-first-run','--no-default-browser-check',
  '--remote-debugging-port=0','--window-size=1480,1000','--user-data-dir='+directory,'about:blank'
],{stdio:['ignore','ignore','pipe']});
let commandId=0, socket;
let stderr='';
const errors=[];
const sha256=p=>createHash('sha256').update(readFileSync(p)).digest('hex');
const server=await new Promise((done,fail)=>{
  const timer=setTimeout(()=>fail(Error(stderr||'Chromium startup timeout')),25000);
  child.stderr.on('data',b=>{
    stderr+=b.toString();
    const found=stderr.match(/DevTools listening on ws:\/\/(127\.0\.0\.1:[0-9]+)/);
    if(found){clearTimeout(timer);done(found[1]);}
  });
  child.on('error',fail);
  child.on('exit',()=>fail(Error(stderr||'Chromium exited')));
});
try {
  const targets=await (await fetch('http://'+server+'/json/list')).json();
  socket=new WebSocket(targets.find(t=>t.type==='page').webSocketDebuggerUrl);
  await new Promise((done,fail)=>{
    socket.addEventListener('open',done,{once:true});
    socket.addEventListener('error',fail,{once:true});
  });
  const replies=new Map();
  socket.addEventListener('message',({data})=>{
    const msg=JSON.parse(data);
    if(msg.id){replies.get(msg.id)?.(msg);replies.delete(msg.id);}
    if(msg.method==='Runtime.exceptionThrown')errors.push(msg.params.exceptionDetails.text+' '+msg.params.exceptionDetails.exception?.description);
  });
  const cmd=(method,params={})=>new Promise((done,fail)=>{
    const id=++commandId;
    replies.set(id,m=>m.error?fail(Error(JSON.stringify(m.error))):done(m.result));
    socket.send(JSON.stringify({id,method,params}));
  });
  const evaluate=async expression=>{
    const r=await cmd('Runtime.evaluate',{expression,returnByValue:true});
    if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
    return r.result.value;
  };
  async function open(name){
    const location=pathToFileURL(resolve(root,name)).href;
    if(indexRoot){
      const index=pathToFileURL(resolve(indexRoot,name.endsWith('_actor.html')?'index_actor.html':'index.html')).href;
      await cmd('Page.navigate',{url:index});
      let linked=false;
      for(let i=0;i<60;i++){
        linked=await evaluate(`location.href===${JSON.stringify(index)}&&!!Array.from(document.links).find(a=>a.href===${JSON.stringify(location)})`);
        if(linked)break;
        await new Promise(r=>setTimeout(r,250));
      }
      if(!linked)throw Error('Missing anatomy link in index '+name);
      await evaluate(`Array.from(document.links).find(a=>a.href===${JSON.stringify(location)}).click()`);
    }else{
      await cmd('Page.navigate',{url:location});
    }
    for(let i=0;i<100;i++){
      if(await evaluate('location.href==='+JSON.stringify(location)+' && document.readyState==="complete" && !!document.querySelector("#atlasSequence")?.textContent.trim()'))return;
      await new Promise(r=>setTimeout(r,250));
    }
    throw Error('Viewer unavailable '+name+' '+errors.join('\n')+' '+stderr.slice(-1200));
  }
  await cmd('Page.enable');await cmd('Runtime.enable');
  const actorFile=prefix+'_actor.html', offlineFile=prefix+'.html';
  await open(actorFile);
  const actor=await evaluate(`(()=>{
    const sel=(id,v)=>{const e=document.getElementById(id);e.value=v;e.dispatchEvent(new Event('change'));};
    const c=document.querySelector('#canvas');
    const gl=c.getContext('webgl');
    if(!gl)throw Error('WebGL context missing');
    const baseline=c.toDataURL();
    const s=JSON.parse(document.querySelector('#dataset').textContent);
    if(Object.values(s).some(q=>q.v7.offline||q.layers.CT_ref||
      (q.v7.regions||[]).some(r=>r.reference)||Object.values(q.v7.views||{}).some(v=>v.offline||v.regions.some(r=>r.reference))))throw Error('Evaluator data in actor export');
    let n=0, selectedLabels=0, centerModes=0, acceptedCenterMarkers=0, unacceptedCenterMarkers=0, voteVectorModes=0, foregroundModes=0, conservativeModes=0, graphModes=0, graphInspections=0;
    for(const [sid,q] of Object.entries(s)){
      sel('patient',sid);sel('colors','atlasIdentity');
      if(q.v7.levelLabeling){
        const n=q.layers.A_fused.count;
        if(Object.keys(q.v7.views).length!==20 ||
           Object.values(q.v7.views).some(v=>decode(v.labeling.bins.absolute,Uint8Array).length!==n))
          throw Error('Numbered views do not index the frozen measurements');
        for(const mode of ['v13Level','v13Relative','v13Sacrum','v13TP','v13SAP','v13SP','v13Flags']){
          if(!document.querySelector('#colors option[value="'+mode+'"]'))throw Error('Missing V13 layer '+mode);
          sel('colors',mode);
        }
        sel('atlasMethod','R2/C3');
        sel('atlasRegion','0');
        if(!document.querySelector('#atlasReadout').textContent.includes('Supporting chains'))
          throw Error('Missing vertebral assignment evidence');
        sel('atlasRegion','-1');
        sel('atlasMethod',q.v7.method);
        sel('colors','v13Level');
      }
      const hide=document.querySelector('#toggleV111Instance');
      if(hide){
        sel('atlasMethod','B0');
        const measured=q.layers.A_fused.count;
        if(decode(q.layers.A_fused.xyz,Int16Array).length!==3*measured ||
           q.pointSources.length!==measured ||
           Object.values(q.v7.views).some(method=>decode(method.arrays.current,Uint16Array).length!==measured))
          throw Error('Measured point order differs across viewer layers');
        sel('atlasRegion','0');
        if(!q.v7.views.B0.regions[0].vertices.length)throw Error('Selected instance has no measurements');
        const shown=c.toDataURL();
        hide.click();
        if(shown===c.toDataURL())throw Error('Hiding the selected instance did not change the render');
        document.querySelector('#resetV111Instances').click();
        sel('atlasRegion','0');
        if(shown!==c.toDataURL())throw Error('Showing all instances did not restore the selected render');
        if(q.v7.semanticGraph){
          const expected=q.v7.hardGraph?q.v7.expected_arms.length:7;
          if(Object.keys(q.v7.views).length!==expected)throw Error('Expected all actor arms');
          sel('atlasRegion','-1');
          const edited=Object.entries(q.v7.views).find(([,v])=>v.operations?.length);
          if(edited){
            sel('atlasMethod',edited[0]);
            sel('colors','atlasInstanceChanged');
            sel('v112Operation','0');
            if(!document.querySelector('#v112GraphEvidence').textContent.includes('affinity'))
              throw Error('The accepted operation has no graph evidence readout');
          }
        }
        sel('atlasMethod',q.v7.method);
      }
      if(q.v7.views?.[q.v7.method]?.arrays.embedding){
        const identities=q.v7.views[q.v7.method].regions.map(r=>r.identity);
        if(identities.some(id=>!/^(TP|SAP|SP)_[0-9]{3,}$/.test(id))||new Set(identities).size!==identities.length){
          throw Error('Learned instance identifiers are not unique and anonymous '+sid);
        }
        const instances=c.toDataURL();
        sel('colors','atlasEmbedding');
        if(instances===c.toDataURL())throw Error('Embedding colors did not render '+sid);
        sel('colors','atlasIdentity');
        if(!q.v7.views[q.v7.method].regions.length)sel('atlasMethod',q.v7.baseline_arm||'C0');
      }
      if(q.v7.instanceCenters){
        const required=q.v7.conservativeForeground?['G0','S2','G1']:
          q.v7.foregroundCorrection?['S0','S1','S2','S2-UNKNOWN']:['C1','M1','XYZ','D1-XYZ','D1-M1'];
        for(const baseline of required){
          if(!q.v7.views[baseline])throw Error('Missing center experiment comparison '+baseline+' '+sid);
        }
        for(const [arm, v] of Object.entries(q.v7.views)){
          if(!v.centers)continue;
          sel('atlasMethod',arm);
          if(document.querySelector('#atlasCenterControls').hidden)throw Error('Hidden center controls '+sid);
          const accepted=v.centers.filter(p=>p.accepted).length;
          const unaccepted=v.centers.length-accepted;
          if(document.querySelectorAll('.instanceAcceptedCenter').length!==accepted ||
             document.querySelectorAll('.instanceCandidateCenter').length!==unaccepted){
            throw Error('Center markers do not match sealed view '+arm+' '+sid);
          }
          centerModes++;
          acceptedCenterMarkers+=accepted;
          unacceptedCenterMarkers+=unaccepted;
          if(v.votes?.length){
            const votes=document.querySelector('#atlasVotes');
            votes.checked=true;votes.dispatchEvent(new Event('change'));
            if(document.querySelectorAll('.instanceVoteVector').length!==v.votes.length){
              throw Error('Vote vectors do not match sealed view '+arm+' '+sid);
            }
            votes.checked=false;votes.dispatchEvent(new Event('change'));
            voteVectorModes++;
          }
        }
        sel('atlasMethod',q.v7.views[q.v7.method].regions.length?q.v7.method:required[0]);
      }
      if(q.v7.foregroundCorrection){
        sel('colors','atlasRaw');
        const rawPixels=c.toDataURL();
        const modes=['atlasR2Semantic','atlasE1Semantic','atlasS2Semantic','atlasCalibratedSemantic',
          'atlasObservedOther','atlasUncertain','atlasRemovedTarget'];
        for(const mode of modes){
          const option=document.querySelector('#colors option[value="'+mode+'"]');
          if(!option||option.hidden)throw Error('Missing actor foreground layer '+mode+' '+sid);
          sel('colors',mode);
          if(!document.querySelector('#legend').textContent.includes(option.textContent))throw Error('Missing foreground legend '+mode);
          if(c.toDataURL()===rawPixels)throw Error('Foreground layer did not change measured rendering '+mode+' '+sid);
          foregroundModes++;
        }
        if(document.querySelector('#colors option[value="atlasExpandedSemantic"]'))throw Error('Privileged semantic references exposed');
        for(const [arm,view] of Object.entries(q.v7.views)){
          sel('atlasMethod',arm);
          const bytes=str=>Uint8Array.from(atob(str),char=>char.charCodeAt(0));
          const part=bytes(view.arrays.part), current=new Uint16Array(bytes(view.arrays.current).buffer);
          if(part.length!==q.layers.A_fused.count||current.length!==part.length||
             part.some((code,i)=>code>=3&&current[i]))throw Error('Invalid foreground assignments '+arm+' '+sid);
        }
        sel('atlasMethod',q.v7.views[q.v7.method].regions.length?q.v7.method:'S0');
        sel('colors','atlasIdentity');
      }
      if(q.v7.conservativeForeground){
        const f=q.v7.conservativeForeground;
        const names=['atlasR2Semantic','atlasS2Other','atlasRetained','atlasRejectedOther','atlasOther','atlasUncertain'];
        if(f.other_score_binary)names.push('atlasBinaryOther');
        sel('atlasMethod',f.comparison);
        sel('colors','atlasRaw');
        const raw=c.toDataURL();
        for(const mode of names){
          const option=document.querySelector('#colors option[value="'+mode+'"]');
          if(!option||option.hidden)throw Error('Missing conservative foreground layer '+mode+' '+sid);
          sel('colors',mode);
          if(!document.querySelector('#legend').textContent.includes(option.textContent) || raw===c.toDataURL())
            throw Error('Conservative foreground layer did not render '+mode+' '+sid);
          conservativeModes++;
        }
        if(document.querySelector('#colors option[value="atlasExpandedSemantic"]'))throw Error('Privileged semantic references exposed');
        const count=q.layers.A_fused.count;
        const bytes=str=>Uint8Array.from(atob(str),char=>char.charCodeAt(0));
        const original=bytes(f.original_part), origEligible=bytes(q.v7.views.G0.arrays.eligible);
        if(bytes(f.other_score_s2).length!==2*count || f.other_score_binary&&bytes(f.other_score_binary).length!==2*count)
          throw Error('Other score does not align with measured points '+sid);
        for(const [name,view] of Object.entries(q.v7.views)){
          const shown=bytes(view.arrays.part), eligible=bytes(view.arrays.eligible), removed=bytes(view.arrays.removed);
          const assigned=new Uint16Array(bytes(view.arrays.current).buffer);
          if([original,origEligible,shown,eligible,removed,assigned].some(a=>a.length!==count) ||
             shown.some((p,i)=>assigned[i]&&(!eligible[i]||p>=3)))
            throw Error('Invalid conservative foreground map '+sid+' '+name);
          if((name==='G1'||name==='G2')&&shown.some((p,i)=>
             (eligible[i]&&(!origEligible[i]||p!==original[i]))||
             (removed[i]!==Number(origEligible[i]&&!eligible[i]))||(removed[i]&&p<4)))
            throw Error('Conservative gate altered retained classes or left rejected targets '+sid+' '+name);
        }
        selectAtlasVertex(0);
        if(!document.querySelector('#atlasReadout').textContent.includes('Other probability · S2'))
          throw Error('Point-level Other evidence unavailable '+sid);
        sel('atlasRegion','-1');
        sel('atlasMethod',q.v7.views[q.v7.method].regions.length?q.v7.method:'G0');
        sel('colors','atlasIdentity');
      }
      if(q.v7.graph){
        const g=q.v7.graph;
        const ordered=g.review_arms||['A0','A1','A2','A3','A4'];
        if(ordered.some(arm=>!q.v7.views[arm]))throw Error('Missing frozen graph comparison '+sid);
        const nodes=decode(g.vertex_node,Uint16Array);
        const heads=decode(g.edge,Uint16Array);
        const part=decode(g.node_part,Uint8Array);
        if(nodes.length!==q.layers.A_fused.count||heads.length!==2*g.edges||
           part.length!==g.nodes||heads.some(node=>node>=g.nodes))throw Error('Graph arrays misaligned '+sid);
        for(const arm of ordered.slice(1)){
          if(decode(g.probability[arm],Uint16Array).length!==g.edges)
            throw Error('Graph affinity does not align with edges '+arm+' '+sid);
        }
        sel('atlasMethod',g.illustrated);
        for(const layer of ['atlasR2Original','atlasS2Other','atlasGraphNodes','atlasGraphLocal','atlasGraphLong',
                            'atlasGraphSame','atlasGraphDifferent','atlasMerge','atlasSplit','atlasGraphReassign',
                            'atlasGraphDiscover','atlasUnknownColor']){
          const option=document.querySelector('#colors option[value="'+layer+'"]');
          if(!option||option.hidden)throw Error('Missing graph review mode '+layer+' '+sid);
          sel('colors',layer);
          if(!document.querySelector('#legend').textContent.includes(option.textContent))
            throw Error('Graph legend missing '+layer+' '+sid);
          if(layer==='atlasGraphLocal'&&decode(g.edge_local,Uint8Array).includes(1)&&
             !document.querySelector('.anatomicalGraphEdge'))throw Error('Graph edges did not render '+sid);
          graphModes++;
        }
        const vertex=heads.length ? nodes.indexOf(heads[0]+1) : -1;
        if(vertex>=0){
          sel('colors','atlasGraphLocal');
          selectAtlasVertex(vertex);
          const detail=document.querySelector('#atlasGraphEdgeReadout').textContent;
          if(document.querySelector('#atlasGraphControls').hidden||!detail.includes('P(same)')||
             !detail.includes(g.feature_names[0])||
             !document.querySelector('#atlasDetail').textContent.includes('Graph node'))
            throw Error('Measured graph edge inspection failed '+sid);
          graphInspections++;
        }
        sel('atlasMethod',q.v7.views[q.v7.method].regions.length?q.v7.method:(g.baseline_arm||'A0'));
        sel('atlasRegion','-1');
        sel('colors','atlasIdentity');
      }
      const label=document.querySelector('#landmarkOverlay .lmPin');
      if(label){label.click();selectedLabels++;}
      else sel('atlasRegion','0');
      if(document.querySelector('#atlasReadout').hidden||!document.querySelector('#atlasReadout').textContent.includes('measured vertices'))throw Error('Region inspection failed '+sid);
      sel('atlasRegion','-1');
      sel('atlasFrame',Object.keys(q.v7.frames)[0]);
      const framePixels=c.toDataURL();
      sel('atlasFrame','');
      if(framePixels===c.toDataURL())throw Error('Frame selection does not affect rendering '+sid);
      sel('atlasLane',Object.keys(q.v7.lanes)[0]);
      const lanePixels=c.toDataURL();
      sel('atlasLane','');
      if(lanePixels===c.toDataURL())throw Error('Lane selection does not affect rendering '+sid);
      if(q.v7.recovery){
        sel('colors','atlasRelative');
        const order=c.toDataURL();
        sel('colors','atlasAnchorSupport');
        if(order===c.toDataURL())throw Error('Relative order and anchor support do not render distinctly '+sid);
        if(q.v7.recovery.counting){
          const supportPixels=c.toDataURL();
          sel('colors','atlasCaudal');
          if(sid==='s1365'&&supportPixels===c.toDataURL())throw Error('Caudal overlay did not render');
          if(q.v7.recovery.previous_method){
            sel('colors','atlasCombined');
            if(!document.querySelector('#legend').textContent.includes('L5'))throw Error('Combined repair layer missing '+sid);
            if(q.v7.recovery.independent_support.length&&!document.querySelector('#atlasSequence').textContent.includes('Exclusive evidence'))throw Error('Missing exclusive evidence display '+sid);
          }
          const trace=document.querySelector('#atlasSequence').textContent;
          if(!trace.includes('Primary sequence')||!trace.includes('Complementary matches')||!trace.includes('Caudal exclusions'))throw Error('Missing counting trace '+sid);
        }
        const e=document.querySelector('#atlasEvidence');
        e.checked=true;e.dispatchEvent(new Event('change'));
        if(!document.querySelector('#atlasSequence').textContent.includes('observed positions'))throw Error('Sequence evidence missing');
      }
      if(q.v7.clustering){
        const comparisonMethod=q.v7.graph?(q.v7.graph.baseline_arm||'A0'):q.v7.conservativeForeground?'G0':q.v7.foregroundCorrection?'S0':q.v7.baseline_arm||(q.v7.views.C3?'C3':'C0');
        sel('atlasMethod',comparisonMethod);sel('colors','atlasIdentity');
        const full=c.toDataURL();
        sel('colors','atlasOriginal');
        const original=c.toDataURL();
        if(sid==='s1365'&&full.length<100)throw Error('Missing cluster colors');
        sel('atlasPart','0');
        if(original===c.toDataURL())throw Error('Anatomical part filter did not affect rendering');
        sel('atlasPart','');
        for(const mode of ['atlasSplit','atlasMerge','atlasConfidence','atlasUnknownColor']){
          if(document.querySelector('#colors option[value="'+mode+'"]'))sel('colors',mode);
        }
        if(!document.querySelector('#atlasSequence').textContent.includes(comparisonMethod))throw Error('Comparison arm not displayed');
        if(q.v7.views[comparisonMethod].regions.some(r=>/^L[1-5]_/.test(r.identity)))throw Error('Absolute labels in anonymous actor');
      }else{
        sel('colors','atlasLevelColor');
        if(!document.querySelector('#legend').textContent.includes('L5'))throw Error('Missing level legend');
      }
      n++;
    }
    const debug=gl.getExtension('WEBGL_debug_renderer_info');
    return {scenes:n,selectedLabels,centerModes,acceptedCenterMarkers,unacceptedCenterMarkers,voteVectorModes,foregroundModes,conservativeModes,graphModes,graphInspections,
      pngBytes:baseline.length,width:c.width,height:c.height,
      renderer:debug?gl.getParameter(debug.UNMASKED_RENDERER_WEBGL):gl.getParameter(gl.RENDERER),
      glError:gl.getError(),webglVersion:gl.getParameter(gl.VERSION)};
  })()`);
  if(actor.glError!==0)throw Error('GL error '+actor.glError);
  const visibleCanvasPoint=()=>evaluate(`(()=>{
    const c=document.querySelector('#canvas'),box=c.getBoundingClientRect();
    for(const fracY of [.26,.42,.62])for(const fracX of [.70,.25,.5]){
      const x=Math.round(box.left+box.width*fracX),y=Math.round(box.top+box.height*fracY);
      if(document.elementFromPoint(x,y)===c)return [x,y];
    }
    throw Error('No unobstructed canvas point for pointer verification');
  })()`);
  // Capture during a draw, before Chromium clears the non-preserved drawing buffer.
  const snapshot=`(()=>{
    document.getElementById('colors').dispatchEvent(new Event('change'));
    return document.getElementById('canvas').toDataURL();
  })()`;
  const drag=async modifiers=>{
    const [x,y]=await visibleCanvasPoint();
    await cmd('Input.dispatchMouseEvent',{type:'mouseMoved',x,y,modifiers});
    await cmd('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',buttons:1,clickCount:1,modifiers});
    await cmd('Input.dispatchMouseEvent',{type:'mouseMoved',x:x+78,y:y+36,button:'left',buttons:1,modifiers});
    await cmd('Input.dispatchMouseEvent',{type:'mouseReleased',x:x+78,y:y+36,button:'left',clickCount:1,modifiers});
  };
  const before=await evaluate(snapshot);
  await drag(0);
  const after=await evaluate(snapshot);
  if(before===after)throw Error('Mouse drag did not rotate cloud');
  await drag(8);
  const panned=await evaluate(snapshot);
  if(after===panned)throw Error('Shift-drag did not pan cloud');
  const [x,y]=await visibleCanvasPoint();
  await cmd('Input.dispatchMouseEvent',{type:'mouseWheel',x,y,deltaX:0,deltaY:-95});
  const zoomed=await evaluate(snapshot);
  if(panned===zoomed)throw Error('Mouse wheel did not zoom');
  await evaluate(`(()=>{
    const a=document.querySelector('#patient');
    const data=JSON.parse(document.querySelector('#dataset').textContent);
    const session=data.s1336?'s1336':Object.keys(data)[0];
    a.value=session;a.dispatchEvent(new Event('change'));
    const v=data[session].v7;
    if((v.graph||v.conservativeForeground||v.foregroundCorrection||v.views?.[v.method]?.arrays.embedding)&&
       !v.views[v.method].regions.some(r=>r.identity.startsWith('TP_'))){
      const method=document.querySelector('#atlasMethod');
      method.value=v.graph?(v.graph.baseline_arm||'A0'):v.conservativeForeground?'G0':v.foregroundCorrection?'S0':(v.baseline_arm||'C0');method.dispatchEvent(new Event('change'));
    }
    const q=document.querySelector('#atlasRegion');
    const updated=data[session].v7.recovery;
    const t=[...q.options].find(o=>o.textContent.includes('L4 TP R'))||
      (updated||data[session].v7.clustering?[...q.options].find(o=>o.textContent.includes('TP')):null);
    if(!t)throw Error('s1336 TP proposal was absent from the annotated map');
    q.value=t.value; q.dispatchEvent(new Event('change'));
    const readout=document.querySelector('#atlasReadout').textContent;
    const v111=document.querySelector('#toggleV111Instance');
    const components=v.semanticGraph?'Overlapping initial instances':v111?'Overlapping B0 instances':v.graph?'Overlapping G0 instances':
      v.levelLabeling||v.instanceCenters||v.views?.[v.method]?.arrays.embedding?'Overlapping C0 components':'Source components';
    if(v111 && (!readout.includes(t.textContent)||!readout.includes('measured vertices')))throw Error('Missing selected instance identity or point count');
    if(!(data[session].v7.clustering?readout.includes(components):updated?
      readout.includes('Relative position'):readout.includes('L4_TP_R')))throw Error('Missing anatomical readout');
  })()`);
  const screenshot=await cmd('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
  writeFileSync(join(root,'native_webgl_review.png'),Buffer.from(screenshot.data,'base64'));
  if(actor.graphModes){
    await evaluate(`(()=>{
      const sel=(id,v)=>{const e=document.getElementById(id);e.value=v;e.dispatchEvent(new Event('change'));};
      const session=data.s1365?'s1365':Object.keys(data)[0];
      sel('patient',session);
      sel('atlasMethod',data[session].v7.graph.illustrated);
      sel('atlasPart','2');
      sel('colors','atlasGraphSame');
      const labels=document.querySelector('#atlasLabels');
      labels.checked=false;
      labels.dispatchEvent(new Event('change'));
    })()`);
    const graph=await cmd('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
    writeFileSync(join(root,'native_graph_review.png'),Buffer.from(graph.data,'base64'));
  }
  const compared=await evaluate("!!document.querySelector('#v111Comparison')");
  if(compared){
    const semanticGraph=await evaluate("Object.values(JSON.parse(document.querySelector('#dataset').textContent))[0].v7.semanticGraph===true");
    const hardGraph=await evaluate("Object.values(JSON.parse(document.querySelector('#dataset').textContent))[0].v7.hardGraph===true");
    const url=pathToFileURL(resolve(root,'comparison_actor.html')).href;
    await cmd('Page.navigate',{url});
    let framesLoaded=false;
    for(let i=0;i<60;i++){
      const {frameTree}=await cmd('Page.getFrameTree');
      const children=frameTree.childFrames?.map(x=>x.frame.url)||[];
      const initial=semanticGraph?'J0':'B0', refined=hardGraph?'R5':semanticGraph?'J2':'J1-D16';
      if(children.some(x=>x.endsWith('_actor.html?arm='+initial)) &&
         children.some(x=>x.endsWith('_actor.html?arm='+refined))){framesLoaded=true;break;}
      await new Promise(r=>setTimeout(r,250));
    }
    if(!framesLoaded)throw Error('Comparison panes did not load their measured B0 and J1 memberships');
  }
  await open(offlineFile);
  const evaluator=await evaluate(`(()=>{
    const sel=(id,v)=>{const e=document.getElementById(id);e.value=v;e.dispatchEvent(new Event('change'));};
    const mode=()=>document.querySelector('#colors option[value="atlasErrors"]');
    const cases=Object.values(JSON.parse(document.querySelector('#dataset').textContent));
    const initial=cases[0].v7;
    if(initial.reference_embargo){
      if(mode()||initial.offline||Object.values(initial.views).some(v=>v.offline))
        throw Error('Sealed reference arrays were included in review');
      sel('atlasMethod','J1-D16');
      if(!document.querySelector('#atlasSequence').textContent.includes('J1-D16'))
        throw Error('Fresh actor memberships unavailable');
      return {reference_embargo:true, actor_layers_available:true};
    }
    if(!mode().hidden)throw Error('Evaluator colors exposed in actor mode');
    sel('viewerMode','evaluator');sel('colors','atlasErrors');
    if((initial.graph||initial.conservativeForeground||initial.foregroundCorrection||initial.views?.[initial.method]?.arrays.embedding)&&!initial.views[initial.method].regions.length)
      sel('atlasMethod',initial.graph?(initial.graph.baseline_arm||'A0'):initial.conservativeForeground?'G0':initial.foregroundCorrection?'S0':(initial.baseline_arm||'C0'));
    sel('atlasRegion','0');
    const isClustering=Object.values(JSON.parse(document.querySelector('#dataset').textContent))[0].v7.clustering;
    if(mode().hidden||!document.querySelector('#legend').textContent.includes(isClustering?'amber unresolved':'Abstained'))throw Error('Evaluator overlay missing');
    if(isClustering&&!document.querySelector('#atlasReadout').textContent.includes('Qualified vertices'))throw Error('Missing reference purity/coverage');
    if(initial.levelLabeling){
      for(const layer of ['v13Error','v13Oracle','v13Expected']){
        const choice=document.querySelector('#colors option[value="'+layer+'"]');
        if(!choice||choice.hidden)throw Error('Missing evaluator vertebral layer '+layer);
        sel('colors',layer);
      }
    }
    if(initial.semanticGraph){
      const correction=document.querySelector('#colors option[value="atlasSemanticCorrection"]');
      if(!correction||correction.hidden)throw Error('Missing evaluator-only semantic correction outcomes');
      sel('colors','atlasSemanticCorrection');
      if(!document.querySelector('#legend').textContent.includes('green correct'))throw Error('Missing correction legend');
    }
    if(initial.views?.[initial.method]?.arrays.embedding){
      const c=document.querySelector('#canvas');
      sel('atlasRegion','-1');
      const errors=c.toDataURL();
      sel('colors','atlasReference');
      if(errors===c.toDataURL())throw Error('Reference and error layouts render identically');
    }
    for(const layer of ['atlasMixedInstances','atlasFragmentedInstances','atlasMissedInstances','atlasDuplicateInstances']){
      const option=document.querySelector('#colors option[value="'+layer+'"]');
      if(option){
        if(option.hidden)throw Error('Missing evaluator-only V9 layer '+layer);
        sel('colors',layer);
        if(!document.querySelector('#legend').textContent.includes(option.textContent))throw Error('Missing legend for '+layer);
      }
    }
    if(initial.foregroundCorrection||initial.conservativeForeground){
      const layers=initial.conservativeForeground?['atlasExpandedSemantic']:['atlasHistoricalSemantic','atlasExpandedSemantic'];
      for(const layer of layers){
        const option=document.querySelector('#colors option[value="'+layer+'"]');
        if(!option||option.hidden)throw Error('Missing evaluator foreground reference '+layer);
        sel('colors',layer);
        if(!document.querySelector('#legend').textContent.includes(option.textContent))throw Error('Missing evaluator reference legend '+layer);
      }
    }
    const review=document.querySelector('#colors option[value="referenceExpanded"]');
    if(review){
      if(review.hidden)throw Error('Expanded reference layer missing in evaluator mode');
      sel('colors','referenceExpanded');
      if(!document.querySelector('#legend').textContent.includes('Source-qualified measured vertices'))throw Error('Expanded-reference overlay missing');
      sel('colors','referenceBoundary');sel('colors','referenceSame');sel('colors','referenceDifferent');
    }
    const patch=document.querySelector('#annotationPatch');
    if(patch){
      const first=patch.options[1]?.value;
      if(!first)throw Error('Missing source patches');
      sel('annotationPatch',first);
      if(!document.querySelector('#annotationEvidence a')?.href.includes('/source_panels/'))throw Error('Missing CT and ultrasound link');
    }
    sel('viewerMode','blind');
    if(patch&&document.querySelector('#annotationPatches').hidden)throw Error('Blinded patch inspection unavailable');
    if(review&&!review.hidden)throw Error('Expanded reference layer leaks into blinded review');
    if(!document.querySelector('#atlasControls').hidden||!mode().hidden)throw Error('Blinding leak');
    return true;
  })()`);
  if(errors.length)throw Error(errors.join('\n'));
  const evidence={native_browser_webgl:true,actor,evaluator,rotation:true,pan:true,zoom:true,
    loaded_through_index:Boolean(indexRoot), side_by_side_loaded:compared,
    html_sha256:{[actorFile]:sha256(join(root,actorFile)),[offlineFile]:sha256(join(root,offlineFile))}};
  writeFileSync(join(root,'viewer_test.json'),JSON.stringify(evidence,null,2)+'\n');
  console.log(JSON.stringify(evidence));
} finally {
  socket?.close();
  child.kill();
}
