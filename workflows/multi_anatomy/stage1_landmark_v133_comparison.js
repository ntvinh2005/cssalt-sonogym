(() => {
const data = JSON.parse(document.querySelector('#comparison-data').textContent);
const palette = [
  [.43,.48,.51],[.34,.72,.98],[.99,.59,.23],[.40,.77,.49],
  [.94,.38,.53],[.91,.81,.39],[.69,.43,.88]
];
function decode(text, type) {
  return new type(Uint8Array.from(atob(text), c => c.charCodeAt(0)).buffer);
}
const exact = decode(data.xyz,Float32Array);
const index = decode(data.vertexIndex,Int32Array);
if (exact.length !== 3*data.count || index.length !== data.count) throw Error('Measured geometry length differs');
const cloud = Float32Array.from(exact,(x,i) => x-data.origin[i%3]);
let radius = 0;
for (const v of cloud) radius = Math.max(radius,Math.abs(v));
if (!radius) throw Error('Measured geometry has no extent');
const viewport = document.querySelector('#comparison');
const panels = [];
const camera = {yaw:0,pitch:0,x:0,y:0,zoom:1};
const vertexSource = `
attribute vec3 xyz;
attribute vec3 color;
uniform vec2 angles;
uniform vec2 shift;
uniform vec2 scale;
uniform float radius;
uniform float dotSize;
varying vec3 pointColor;
void main() {
  vec3 v = vec3(xyz.y, -xyz.x, xyz.z) / radius;
  float c = cos(angles.x), s = sin(angles.x);
  v = vec3(c*v.x + s*v.z, v.y, -s*v.x + c*v.z);
  c = cos(angles.y); s = sin(angles.y);
  v = vec3(v.x, c*v.y - s*v.z, s*v.y + c*v.z);
  gl_Position = vec4(v.xy*scale + shift, v.z*.45, 1.);
  gl_PointSize = dotSize;
  pointColor = color;
}`;
const fragmentSource = `
precision mediump float;
varying vec3 pointColor;
void main() {
  if(length(gl_PointCoord-vec2(.5))>.5) discard;
  gl_FragColor = vec4(pointColor,1.);
}`;
function shader(gl, kind, source) {
  const compiled = gl.createShader(kind);
  gl.shaderSource(compiled,source);
  gl.compileShader(compiled);
  if (!gl.getShaderParameter(compiled,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(compiled));
  return compiled;
}
function instanceColor(id) {
  if (!id) return palette[0];
  const theta = id * 2.399963229728653;
  return [0,2.094,4.189].map(p=>.60+.31*Math.cos(theta+p));
}
function draw() {
  const density = Math.min(window.devicePixelRatio || 1,2);
  for (const {gl,canvas,uniforms} of panels) {
    const box = canvas.getBoundingClientRect();
    const width = Math.max(1,Math.round(box.width*density)), height = Math.max(1,Math.round(box.height*density));
    if (canvas.width!==width || canvas.height!==height) {
      canvas.width=width;
      canvas.height=height;
    }
    const extent = Math.min(width,height)*.86*camera.zoom;
    gl.viewport(0,0,width,height);
    gl.clearColor(.06,.094,.125,1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform2f(uniforms.angles,camera.yaw,camera.pitch);
    gl.uniform2f(uniforms.shift,camera.x,camera.y);
    gl.uniform2f(uniforms.scale,extent/width,extent/height);
    gl.uniform1f(uniforms.dotSize,2.4*density);
    gl.drawArrays(gl.POINTS,0,data.count);
  }
}
for (const panel of data.panels) {
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  caption.textContent = panel.title;
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-label',panel.title);
  figure.append(caption,canvas);
  viewport.append(figure);
  const gl = canvas.getContext('webgl',{preserveDrawingBuffer:true});
  if (!gl) throw Error('WebGL is required for measured point comparison');
  const program = gl.createProgram();
  gl.attachShader(program,shader(gl,gl.VERTEX_SHADER,vertexSource));
  gl.attachShader(program,shader(gl,gl.FRAGMENT_SHADER,fragmentSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const instances = panel.kind==='instances';
  const ids = decode(panel.labels,instances ? Uint16Array : Uint8Array);
  if (ids.length!==data.count) throw Error('Comparison panel does not preserve measured indices');
  const rgb = new Float32Array(cloud.length);
  ids.forEach((id,i) => rgb.set(instances ? instanceColor(id) : palette[id] ?? palette[0],i*3));
  for (const [name,values] of [['xyz',cloud],['color',rgb]]) {
    gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER,values,gl.STATIC_DRAW);
    const location = gl.getAttribLocation(program,name);
    gl.enableVertexAttribArray(location);
    gl.vertexAttribPointer(location,3,gl.FLOAT,false,0,0);
  }
  gl.enable(gl.DEPTH_TEST);
  const uniforms = Object.fromEntries(
    ['angles','scale','shift','radius','dotSize'].map(name=>[name,gl.getUniformLocation(program,name)]));
  gl.uniform1f(uniforms.radius,radius);
  panels.push({canvas,gl,uniforms});

  let drag = null;
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    drag = [event.clientX,event.clientY];
  };
  canvas.onpointerup = canvas.onpointercancel = () => { drag=null; };
  canvas.onpointermove = event => {
    if (!drag) return;
    const dx=event.clientX-drag[0], dy=event.clientY-drag[1];
    drag = [event.clientX,event.clientY];
    if (event.altKey) {
      camera.x += dx/canvas.clientWidth*2;
      camera.y -= dy/canvas.clientHeight*2;
    } else {
      camera.yaw += dx*.014;
      camera.pitch += dy*.014;
    }
    draw();
  };
  canvas.addEventListener('wheel',event => {
    event.preventDefault();
    camera.zoom = Math.min(8,Math.max(.25,camera.zoom*Math.exp(-event.deltaY*.001)));
    draw();
  },{passive:false});
}
for (const [id,name] of ['UNKNOWN','L1','L2','L3','L4','L5','Sacrum'].entries()) {
  const key = document.createElement('span');
  key.textContent = '■ '+name;
  key.style.color = 'rgb('+palette[id].map(v=>Math.round(v*255)).join(',')+')';
  document.querySelector('#legend').append(key);
}
document.querySelector('#reset').onclick = () => {
  Object.assign(camera,{yaw:0,pitch:0,x:0,y:0,zoom:1});
  draw();
};
window.addEventListener('resize',draw);
draw();
document.documentElement.dataset.measuredWebgl = String(panels.length);
})();
