import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import assert from 'node:assert/strict';

const [chrome, root, sid, revision] = process.argv.slice(2);
const ordinal = revision === 'V13.4-A';
const anatomyAssociation = ordinal || revision === 'V13.3';
const multitrack = anatomyAssociation || revision === 'V13.2';
const manifest = JSON.parse(readFileSync(join(root,'review_manifest.json')));
const row = manifest.sessions[sid];
const calibrated = anatomyAssociation ? manifest.selection.candidate_method : null;
const profile = mkdtempSync(join(tmpdir(),'sonogym-v131-browser-'));
const child = spawn(chrome, [
  '--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader',
  '--disable-dev-shm-usage','--disable-background-networking','--no-first-run',
  '--remote-debugging-port=0','--window-size=1480,1000','--user-data-dir='+profile,'about:blank'
], {stdio:['ignore','ignore','pipe']});
const exited = new Promise(resolve => child.once('exit',resolve));
const checksum = value => createHash('sha256').update(value).digest('hex');
const wait = delay => new Promise(done => setTimeout(done,delay));
let stderr = '', socket;
try {
  const server = await new Promise((done,fail) => {
    const timeout = setTimeout(() => fail(Error(stderr || 'Chromium startup timeout')), 25000);
    child.once('error', fail);
    child.once('exit', () => fail(Error(stderr || 'Chromium exited')));
    child.stderr.on('data', data => {
      stderr += data.toString();
      const match = /DevTools listening on ws:\/\/(127\.0\.0\.1:[0-9]+)/.exec(stderr);
      if (match) { clearTimeout(timeout); done(match[1]); }
    });
  });
  const pages = await (await fetch('http://'+server+'/json/list')).json();
  socket = new WebSocket(pages.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((done,fail) => {
    socket.addEventListener('open', done, {once:true});
    socket.addEventListener('error', fail, {once:true});
  });
  const replies = new Map(), errors = [];
  socket.addEventListener('message', message => {
    const event = JSON.parse(message.data);
    if (event.id) {
      replies.get(event.id)?.(event);
      replies.delete(event.id);
    }
    if (event.method === 'Runtime.exceptionThrown') errors.push(event.params.exceptionDetails);
  });
  let id = 0;
  function command(method, params={}) {
    return new Promise((done,fail) => {
      replies.set(++id, answer => answer.error ? fail(Error(JSON.stringify(answer.error))) : done(answer.result));
      socket.send(JSON.stringify({id,method,params}));
    });
  }
  async function evaluate(expression) {
    const result = await command('Runtime.evaluate', {expression,returnByValue:true});
    if (result.exceptionDetails) throw Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text);
    return result.result.value;
  }
  async function until(expression) {
    for (let n=0;n<(ordinal ? 200 : 70);n++) {
      if (await evaluate(expression)) return;
      await wait(150);
    }
    throw Error('Viewer check timed out '+expression+' '+JSON.stringify(errors)+' '+stderr.slice(-1000));
  }

  await command('Page.enable');
  await command('Runtime.enable');
  const reviews = {};
  for (const mode of ['actor','evaluator']) {
    const actor = mode === 'actor';
    const index = pathToFileURL(resolve(root,mode,actor?'index_actor.html':'index.html')).href;
    const page = mode+'/'+sid+'/anatomical_part_instances'+(actor?'_actor':'')+'.html';
    const path = pathToFileURL(resolve(root,page)).href;
    const html = readFileSync(join(root,page),'utf8');
    assert.equal(checksum(html),row.view_sha256[page]);
    await command('Page.navigate',{url:index});
    const link = 'Array.from(document.links).find(a=>a.href==='+JSON.stringify(path)+')';
    await until('location.href==='+JSON.stringify(index)+'&&!!'+link);
    await evaluate(link+'.click()');
    await until('location.href==='+JSON.stringify(path)+'&&!!document.querySelector("#atlasSequence")?.textContent.trim()');

    const audit = await evaluate(`(() => {
      const sel = (id,v) => {const e = document.getElementById(id);e.value=v;e.dispatchEvent(new Event('change'));};
      const q = Object.values(JSON.parse(document.querySelector('#dataset').textContent))[0];
      const view = q.v7, n = q.layers.A_fused.count;
      let isolated = !view.offline && !q.layers.CT_ref && Object.values(view.views).every(
        v => !v.offline && v.regions.every(r => !r.reference));
      if (isolated!==${actor}) throw Error('Actor and evaluator payloads have incorrect isolation');
      if (decode(q.vertexIndex,Int32Array).length!==n || decode(q.layers.A_fused.xyz,Float32Array).length!==3*n ||
          q.pointSources.length!==n) throw Error('Measured arrays have different lengths');
      for (const [key,v] of Object.entries(view.views)) {
        const original = decode(v.arrays.original,Uint16Array), current = decode(v.arrays.current,Uint16Array);
        if (original.length!==n || current.length!==n || Object.values(v.labeling.bins).some(s=>decode(s,Uint8Array).length!==n))
          throw Error('Numbered layers differ from the original measured ordering');
        for (const region of v.regions) {
          if (region.vertices.some(i=>current[i]!==region.id+1 || original[i]!==region.instance_id+1))
            throw Error('A numbering layer changed original instance membership');
        }
        sel('atlasMethod',key);
        if (document.querySelector('#v131Hypothesis').textContent.includes('NaN'))
          throw Error('An alternative numbering hypothesis has no displayable score or cost');
      }
      const rule = ${anatomyAssociation} ? 'C4' : ${multitrack} ? 'B4' : 'B3';
      const variant = ${multitrack} ? 'best' : 'SAP';
      sel('v131ClusterArm','R2');sel('v131NumberingArm',rule);sel('v131Family',variant);
      const method = 'R2/'+rule+'/'+variant;
      if (document.querySelector('#atlasMethod').value!==method) throw Error('Methods did not switch');
      if (${multitrack}) {
        const selected = view.views[method].labeling;
        const labels = decode(selected.bins.absolute,Uint8Array), flags = decode(selected.bins.flags,Uint8Array);
        if (labels.some((level,i)=>Boolean(level)!==Boolean(flags[i]&16)))
          throw Error('Best-estimate flags do not align with measured vertex labels');
        const c = selected.consensus, trackNames = ['TP-A','TP-B','SAP-A','SAP-B','SP'];
        if (Object.keys(c.tracks).sort().join()!==trackNames.sort().join() ||
            !Array.isArray(c.forward) || !Array.isArray(c.backward) || c.latent.some(p=>p.vertices?.length))
          throw Error('The review did not expose independent associations without latent geometry');
        for (const key of ['tracks','consensus','forward','backward']) {
          sel('v132Association',key);
          if (!document.querySelector('[data-association="v132"]')) throw Error('Missing association overlay '+key);
        }
        const position = document.querySelector('#v132Position');
        if (position.options.length>1) sel('v132Position','0');
        if (!document.querySelector('#v132Evidence').textContent.includes('missing hypotheses'))
          throw Error('Missing consensus position inspection');
      }
      if (${anatomyAssociation}) {
        const box = view.views[method].labeling.association;
        if (!box.edges.length || !Array.isArray(box.groups) || box.edges.some(e=>e.vertices.length!==2))
          throw Error('The measured case is missing an inspectable association trace');
        for (const mode of ['accepted','rejected','groups','baseline']) {
          sel('v133Association',mode);
          if (!document.querySelector('[data-association="v133"]')) throw Error('Missing 3D overlay '+mode);
        }
        sel('v133Edge','0');
        if (!document.querySelector('#v133Evidence').textContent.includes('Expected adjacent-level displacement'))
          throw Error('Missing 3D association evidence');
        if (box.groups.length) {
          sel('v133Group','0');
          if (!document.querySelector('#v133Evidence').textContent.includes('Clusters'))
            throw Error('Missing candidate group inspection');
        }
        sel('v133Edge','');sel('v133Group','');sel('v133Association','');
        const candidate = ${JSON.stringify(calibrated)};
        if (candidate?.endsWith('/calibrated')) {
          sel('v131NumberingArm',candidate.split('/')[0]);
          sel('v131Family','calibrated');
          if (document.querySelector('#atlasMethod').value!=='R2/'+candidate ||
              !document.querySelector('#v131Family').selectedOptions[0]?.textContent.includes('Calibrated margin'))
            throw Error('The sealed calibrated candidate could not be selected');
        }
      }
      if (${ordinal}) {
        sel('v131NumberingArm','B5');sel('v131Family','best');
        const method = document.querySelector('#atlasMethod').value;
        if (method !== 'R2/B5/best') throw Error('Could not switch to ordinal best-estimate map');
        const current = view.views[method].labeling;
        const labels = decode(current.bins.absolute,Uint8Array), flags = decode(current.bins.flags,Uint8Array);
        if (labels.some((level,i)=>Boolean(level)!==Boolean(flags[i]&16)))
          throw Error('Ordinal best-estimate flags differ from measured labels');
        if (Object.keys(current.ordinal).length!==5) throw Error('Missing ordinal trace');
        const track = Object.entries(current.ordinal).find(([,t])=>t.forward.length>0)?.[0];
        if (!track) throw Error('No independent track hypothesis exposed');
        sel('v134aTrack',track);sel('v134aDirection','forward');
        const sequence = document.querySelector('#v134aSequence');
        sel('v134aSequence',sequence.options.length>1?'1':'0');
        if (!document.querySelector('#v134aEvidence').textContent.includes('Missing ordinal slots') ||
            !document.querySelector('[data-association="v134a"]'))
          throw Error('Could not inspect an independent ordinal hypothesis');
        sel('v134aTrack','');
      }
      for (const color of ['atlasRaw','atlasPartColor','atlasIdentity','v131Level','v131Relative','v131TP',
          'v131SAP','v131SP','v131Primary','v131SacrumOriginal','v131SacrumImproved','v131Flags','v131Unresolved',
          ...(${multitrack}?['v132Confidence','v132Support','v132Propagated','v132Outside','v132Tracks']:[])]) {
        const opt = document.querySelector('#colors option[value="'+color+'"]');
        if (!opt || opt.hidden) throw Error('Missing measured layer '+color);
        sel('colors',color);
      }
      sel('v131Anchor','original');
      sel('atlasPart','0');sel('v131LevelFilter','6');
      sel('atlasPart','');sel('v131LevelFilter','');
      sel('atlasRegion','0');
      if (!document.querySelector('#atlasReadout').textContent.includes('Supporting chains')) throw Error('Missing cluster evidence');
      sel('atlasRegion','-1');sel('atlasMethod',view.method);
      const hasEvaluator = document.querySelector('#colors option[value="v131Oracle"]');
      if (${actor} && hasEvaluator) throw Error('Evaluator controls exposed on actor page');
      if (!${actor}) {
        if (!hasEvaluator?.hidden) throw Error('Evaluator overlay visible before evaluator mode');
        sel('viewerMode','evaluator');
        const overlays = view.views[document.querySelector('#atlasMethod').value].offline?.oracle_levels;
        if (hasEvaluator.hidden || !view.offline?.identity || !overlays?.[${ordinal}?'Perfect':'A'])
          throw Error('Missing evaluator reference layers');
        if (${ordinal}) {
          if (!overlays.Pool) throw Error('Missing whole-case candidate-pool Oracle');
          for (const mask of Object.values(view.offline.oracle_conditioned)) {
            const truth = decode(mask.qualified_mask,Uint8Array), best = decode(mask.correct_mask,Uint8Array);
            if (best.length!==n || truth.length!==n || best.some((k,i)=>k && !truth[i]) ||
                best.reduce((s,k)=>s+k,0)!==mask.correct || truth.reduce((s,k)=>s+k,0)!==mask.qualified)
              throw Error('Oracle mask failed exact-index or denominator check');
          }
          sel('v131Oracle','Pool');sel('colors','v134aOracleMask');
          if (document.querySelector('#colors option[value="v134aOracleMask"]').hidden)
            throw Error('Missing evaluator-only Oracle mask overlay');
        }
        if (${multitrack} && Object.keys(view.offline.observability).sort().join()!=='1,2,3,4,5')
          throw Error('Missing evaluator-only per-level observation audit');
        for (const color of ['v131Error','v131Expected','v131Oracle']) sel('colors',color);
        sel('atlasRegion','0');
        if (!document.querySelector('#atlasReadout').textContent.includes('Qualified vertices')) throw Error('Missing evaluator cluster evidence');
        sel('atlasRegion','-1');
      }
      sel('colors','atlasIdentity');
      const canvas = document.querySelector('#canvas');
      const gl = canvas.getContext('webgl');
      if (!gl || gl.getError()!==0) throw Error('Measured WebGL render failed');
      const debug = gl.getExtension('WEBGL_debug_renderer_info');
      return {n,multitrack_controls:${multitrack},association_controls:${anatomyAssociation},ordinal_controls:${ordinal},xyz:q.layers.A_fused.xyz,index:q.vertexIndex,methods:Object.keys(view.views),selected:view.method,
              width:canvas.width,height:canvas.height,webgl:gl.getParameter(gl.VERSION),
              renderer:gl.getParameter(debug ? debug.UNMASKED_RENDERER_WEBGL : gl.RENDERER)};
    })()`);
    assert.equal(audit.n,row.vertices);
    assert.deepEqual(audit.methods,row.methods);
    assert.equal(audit.selected,row.selected);
    assert.equal(checksum(Buffer.from(audit.xyz,'base64')),row.xyz_sha256);
    assert.equal(checksum(Buffer.from(audit.index,'base64')),row.vertex_index_sha256);
    delete audit.xyz;
    delete audit.index;

    const canvasPoint = await evaluate(`(() => {
      const c=document.querySelector('#canvas'), b=c.getBoundingClientRect();
      for (const u of [.7,.25,.5]) for (const v of [.26,.42,.62]) {
        const x=Math.round(b.left+b.width*u), y=Math.round(b.top+b.height*v);
        if(document.elementFromPoint(x,y)===c) return [x,y];
      }
      throw Error('Could not interact with the measured canvas');
    })()`);
    const capture = () => evaluate(`(() => {
      const c=document.querySelector('#canvas');
      document.getElementById('colors').dispatchEvent(new Event('change'));
      return c.toDataURL();
    })()`);
    const mouse = (type,x,y,options={}) => command('Input.dispatchMouseEvent',{type,x,y,...options});
    async function drag(modifiers) {
      const [x,y] = canvasPoint;
      await mouse('mouseMoved',x,y,{modifiers});
      await mouse('mousePressed',x,y,{button:'left',buttons:1,clickCount:1,modifiers});
      await mouse('mouseMoved',x+61,y+33,{button:'left',buttons:1,modifiers});
      await mouse('mouseReleased',x+61,y+33,{button:'left',clickCount:1,modifiers});
    }
    const before = await capture();
    await drag(0);
    const rotated = await capture();
    assert.notEqual(before,rotated,'Rotation did not change the measured render');
    await drag(8);
    const panned = await capture();
    assert.notEqual(rotated,panned,'Pan did not change the measured render');
    await mouse('mouseWheel',...canvasPoint,{deltaX:0,deltaY:-95});
    assert.notEqual(panned,await capture(),'Zoom did not change the measured render');
    const image = await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
    const screenshot = Buffer.from(image.data,'base64');
    const name = mode+'/'+sid+'/native_webgl_review.png';
    writeFileSync(join(root,name),screenshot);
    reviews[mode] = {...audit,rotation:true,pan:true,zoom:true,loaded_through_index:true,html_sha256:checksum(html),
                     screenshot:name,screenshot_sha256:checksum(screenshot)};
  }
  async function comparison(path,mode,expectedPanels) {
    const page = pathToFileURL(resolve(root,path)).href;
    const actor = mode==='actor';
    const index = pathToFileURL(resolve(root,mode,actor?'index_actor.html':'index.html')).href;
    const other = pathToFileURL(resolve(root,actor?'evaluator':'actor',actor?'index.html':'index_actor.html')).href;
    await command('Page.navigate',{url:other});
    await until('location.href==='+JSON.stringify(other)+'&&document.links.length>0');
    assert.equal(await evaluate('Array.from(document.links).some(a=>a.href==='+JSON.stringify(page)+')'),false);
    await command('Page.navigate',{url:index});
    const link = 'Array.from(document.links).find(a=>a.href==='+JSON.stringify(page)+')';
    await until('location.href==='+JSON.stringify(index)+'&&!!'+link);
    await evaluate(link+'.click()');
    await until('location.href==='+JSON.stringify(page)+'&&document.documentElement?.dataset.measuredWebgl==='+JSON.stringify(String(expectedPanels)));
    const audit = await evaluate(`(() => {
      const q = JSON.parse(document.querySelector('#comparison-data').textContent);
      const canvases = Array.from(document.querySelectorAll('#comparison canvas'));
      const contexts = canvases.map(c=>c.getContext('webgl'));
      const tables = document.querySelectorAll('.matrices table').length;
      if (contexts.length!==${expectedPanels} || contexts.some(g=>!g || g.getError()!==0) ||
          (${actor} ? tables!==0 : tables<2))
        throw Error('Incomplete comparison or confusion tables');
      return {xyz:q.xyz,index:q.vertexIndex,count:q.count,panels:canvases.length};
    })()`);
    assert.equal(checksum(Buffer.from(audit.xyz,'base64')),row.xyz_sha256);
    assert.equal(checksum(Buffer.from(audit.index,'base64')),row.vertex_index_sha256);
    assert.equal(audit.count,row.vertices);
    const measure = () => evaluate('Array.from(document.querySelectorAll("#comparison canvas"),c=>c.toDataURL())');
    const before = await measure();
    const position = await evaluate(`(() => {
      const r=document.querySelector('#comparison canvas').getBoundingClientRect();
      return [Math.round(r.x+r.width*.45),Math.round(r.y+r.height*.45)];
    })()`);
    const [x,y] = position;
    await command('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',buttons:1,clickCount:1});
    await command('Input.dispatchMouseEvent',{type:'mouseMoved',x:x+32,y:y+15,button:'left',buttons:1});
    await command('Input.dispatchMouseEvent',{type:'mouseReleased',x:x+32,y:y+15,button:'left',clickCount:1});
    const after = await measure();
    assert.ok(after.every((value,i)=>value!==before[i]),'The measured views did not rotate together');
    const image = await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
    const screenshot = Buffer.from(image.data,'base64');
    const name = mode+'/'+sid+'/native_association_comparison.png';
    writeFileSync(join(root,name),screenshot);
    return {webgl:true,synchronized_rotation:true,loaded_through_index:true,
        panels:audit.panels,html_sha256:checksum(readFileSync(join(root,path))),
        screenshot:name,screenshot_sha256:checksum(screenshot)};
  }
  if (anatomyAssociation && row.comparison_path)
    reviews.comparison = await comparison(row.comparison_path,'evaluator',6);
  if (ordinal && row.actor_comparison_path)
    reviews.actor_comparison = await comparison(row.actor_comparison_path,'actor',4);
  assert.deepEqual(errors,[]);
  const evidence = {native_browser_webgl:true,anatomy:sid,role:row.role,exact_viewer_index_and_xyz:true,...reviews};
  writeFileSync(join(root,'browser_'+sid+'.json'),JSON.stringify(evidence,null,2)+'\n');
  console.log(JSON.stringify(evidence));
} finally {
  socket?.close();
  if (child.exitCode===null) {
    child.kill();
    await exited;
  }
  rmSync(profile,{force:true,recursive:true});
}
