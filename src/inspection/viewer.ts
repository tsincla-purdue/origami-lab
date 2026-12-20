import {Inspection, closeCamera} from '../worldmodel/inspection';
import {camera, surfaces, type RetinalFrame, type Window} from '../worldmodel/retina';
import type {Point} from '../clydie/protocol';

type Forecast = {available:boolean; gain:number|null; wide:number[]; local:number[]; target:number[]; losses:number[]};
type Row = {partial?:boolean;choice:{action:string}; forecast?:Forecast; selector?:{estimate:number;probability:number;cost:number;draw:number|null}; closure?:string};
const $ = <T extends HTMLElement = HTMLElement>(id:string) => document.getElementById(id) as T;
const {rows, seed, mode, commandLimit} = JSON.parse($('record').textContent!) as {commandLimit?:number;rows:Row[];seed:number;mode:string};
const seek = $<HTMLInputElement>('seek');
const canvas = (id:string) => $<HTMLCanvasElement>(id).getContext('2d')!;
const liveArea = $('geometry');
const names: Record<string,string> = {
  beginInspect:'Begin inspection', endInspect:'End inspection', beginTrace:'Place finger', beginDrag:'Try grip',
  move:'Move', release:'Release', unfold:'Pull open', mark:'Mark', flip:'Flip',
};
const geometry = {minX:-.25, maxY:1.25, extent:1.5};
let host:Inspection, index = 0, live = false, label = '', trace:Point[] = [];
const xy = (p:Point, view:Window):[number,number] =>
  [(p.x-view.minX)*512/view.extent,(view.maxY-p.y)*512/view.extent];

function image(id:string, frame:RetinalFrame|undefined, view:Window) {
  const ctx = canvas(id);
  ctx.fillStyle='#181818'; ctx.fillRect(0,0,512,512);
  if (!frame?.available) {
    ctx.fillStyle='#ddd'; ctx.font='25px system-ui'; ctx.textAlign='center';
    ctx.fillText(frame ? 'Unavailable' : 'Inspection off', 256,260);
    return;
  }
  const k = $<HTMLSelectElement>('exposure').selectedIndex;
  for (let i=0;i<4096;i++) {
    const v=frame.pixels[k*4096+i];
    ctx.fillStyle='rgb('+[v,v,v].join(',')+')';
    ctx.fillRect(i%64*8,Math.floor(i/64)*8,8,8);
  }
  const [dx,dy] = frame.offsets[k];
  const [x,y] = xy(host.observation.motor,view);
  ctx.strokeStyle='#ffb14e'; ctx.lineWidth=3;
  ctx.beginPath(); ctx.arc(x-dx*8,y-dy*8,6,0,2*Math.PI); ctx.stroke();
  if (id==='wide' && host.inspecting) ctx.strokeRect(x-dx*8-32,y-dy*8-32,64,64);
}

function draw() {
  const {motor,handMode,readings} = host.observation;
  const last = readings.at(-1)?.sense;
  $('meta').textContent = (live ? 'Operator copy' : mode==='script' ? 'Scripted fixture' : mode+' · disposable replay')+
    '  /  '+handMode+'  /  ('+motor.x.toFixed(3)+', '+motor.y.toFixed(3)+')';
  $('count').textContent = host.B+(host.B===1?' choice':' choices')+'   ·   '+host.M+' physical   ·   '+host.I+(host.I===1?' switch':' switches');
  $('title').textContent=label;
  image('wide',host.wide,camera);
  image('local',host.local,closeCamera(motor));
  const ctx=canvas('geometry');
  ctx.fillStyle='#dce4db'; ctx.fillRect(0,0,512,512);
  ctx.strokeStyle='#485d57'; ctx.lineWidth=2;
  const final=host.session.experiment().final;
  for(const face of surfaces(final)) {
    ctx.beginPath();
    for(const p of face.polygon) ctx.lineTo(...xy(p,geometry));
    ctx.closePath(); ctx.fillStyle=face.gray===221?'#fffdf6':'#b3c4bc';ctx.fill();ctx.stroke();
  }
  ctx.setLineDash([8,7]);
  for (const crease of final.creases) {
    ctx.beginPath();ctx.moveTo(...xy(crease.a,geometry));ctx.lineTo(...xy(crease.b,geometry));ctx.stroke();
  }
  ctx.setLineDash([]);ctx.strokeStyle='#2865c3';ctx.lineWidth=5;
  ctx.beginPath();for(const p of trace) ctx.lineTo(...xy(p,geometry));ctx.stroke();
  ctx.beginPath();ctx.arc(...xy(motor,geometry),9,0,2*Math.PI);ctx.fillStyle='#e08312';ctx.fill();
  const tension=host.session.underTension();
  $('sense').textContent = [last?.contact || 'No contact', last?.outcome, tension && 'unverified · under tension',
    final.facets.length+' facet'+(final.facets.length===1?'':'s'),final.creases.length+' crease'+(final.creases.length===1?'':'s'),host.commands+' motor commands'].filter(Boolean).join('  ·  ');
  const row=live ? undefined : rows[index-1];
  const reveal=!live && rows[index]?.forecast && !row?.forecast;
  const f=row?.partial ? undefined : reveal ? rows[index]?.forecast : row?.forecast;
  const selection=(row?.choice.action==='beginInspect' ? row : rows[index])?.selector;
  const estimate=selection?.estimate;
  $('benefit').textContent=live || estimate==null ? 'No acquisition estimate' : 'Pre-choice benefit estimate  '+estimate.toPrecision(4);
  if (!live && selection && mode!=='script') {
    $('benefit').textContent+='   ·   Cost '+selection.cost+'   ·   Switch chance '+(100*selection.probability).toFixed(0)+'%';
    if(row?.choice.action==='beginInspect' && selection.draw!==null)
      $('benefit').textContent+='   ·   Draw '+selection.draw.toFixed(3);
  }
  $('values').style.display=f?'block':'none';
  // The camera may close on the very action whose forecast used it.
  const paired=f?.available ? 'Wide + local' : 'Paired head (no local input)';
  let result='No new physical outcome. Optical choices do not supply a touch.';
  if (row?.partial) result='Partial movement · no scored touch or new retinal frame';
  else if (reveal) result='Sealed before '+rows[index].choice.action+' · '+paired+' · outcome hidden';
  else if (f) {
    result='Wide  '+f.losses[0].toPrecision(5)+'   ·   '+paired+'  '+f.losses[1].toPrecision(5);
    if (f.available && f.gain != null) result+='   ·   Reduction  '+f.gain.toPrecision(4);
  }
  $('loss').textContent=result;
  $('numbers').textContent='';
  if(f){
    const c=canvas('values'); c.clearRect(0,0,640,66);
    for(const [k,key] of (['wide','local','target'] as const).entries()){
      if(reveal && key==='target') continue;
      f[key].forEach((v,i)=>{c.fillStyle=v>0?'#14645a':'#b05621';c.globalAlpha=Math.min(1,Math.abs(v));
        c.fillRect(10*i,k*22,10,21)});
      $('numbers').textContent+=(key==='local' ? paired : key)+'  '+f[key].map(v=>v.toFixed(3)).join(' ')+'  ';
    }
    $('loss').textContent+=reveal?'   ·   Rows show wide and paired':'   ·   Rows show wide, paired, observed';
  }
  seek.value=String(index);
  for(const key of ['prev','next','entry','motor','seek']) ($<HTMLButtonElement>(key)).disabled=live;
  for(const key of ['release','unfold','flip','mark','tool','switch']) $<HTMLButtonElement>(key).disabled=!live||host.done;
  $('switch').textContent=host.inspecting?'End inspection':'Begin inspection';
  $<HTMLButtonElement>('switch').disabled=!live||!host.legal();
}

function step(choice:{action:string;at?:Point}) {
  const result=host.step(choice);
  label=names[choice.action]+(result.closure && result.closure!=='explicit'?' · inspection closed':'');
  if((choice.action==='beginTrace' && trace.length && (choice.at?.x!==trace.at(-1)!.x ||
    choice.at?.y!==trace.at(-1)!.y)) || host.observation.handMode!=='tracing') trace=[];
  if(host.observation.handMode==='tracing') trace.push(...result.readings.map(r=>r.sense.motor));
}
function show(n:number) {
  index=Math.max(0,Math.min(rows.length,n));live=false;
  host=new Inspection(seed,2048,commandLimit);trace=[];label='Start of sheet';
  for (const row of rows.slice(0,index)) step(row.choice);
  if(host.partial) label+=' · partial';
  if(rows[index]?.choice.action==='beginInspect') label+=' · before inspection';
  draw();
}
const entry=(start:number)=>rows.findIndex((r,i)=>i>=start && r.choice.action==='beginInspect');
seek.max=String(rows.length);
seek.oninput=()=>show(Number(seek.value));
$('exposure').onchange=draw;
$('prev').onclick=()=>show(index-1);
$('next').onclick=()=>show(index+1);
$('entry').onclick=()=>{const next=entry(index+1); show(next<0?entry(0):next)};
$('motor').onclick=()=>{const next=rows.findIndex((r,i)=>i>=index && !r.choice.action.endsWith('Inspect'));
  show(next<0 ? rows.length : next+1)};
$('live').onclick=()=>{live=true;draw()};
$('reset').onclick=()=>show(index);
for(const key of ['release','unfold','flip','mark','switch']) $(key).onclick=()=>{
  step({action:key==='switch'?host.legal()!:key});draw();
};
function point(event:PointerEvent) {
  const r=liveArea.getBoundingClientRect();
  return {x:geometry.minX+(event.clientX-r.left)*geometry.extent/r.width,
    y:geometry.maxY-(event.clientY-r.top)*geometry.extent/r.height};
}
liveArea.onpointerdown=e=>{
  if(!live||host.done)return;
  liveArea.setPointerCapture(e.pointerId);
  step({action:$<HTMLSelectElement>('tool').value, at:point(e)}); draw();
};
liveArea.onpointerup=e=>{
  if(!live||host.done||!liveArea.hasPointerCapture(e.pointerId))return;
  const at=point(e), p=host.observation.motor;
  if(Math.hypot(p.x-at.x,p.y-at.y)>.001 && at.x>=-1 && at.x<=2 && at.y>=-1 && at.y<=2) {
    step({action:'move',at});draw();
  }
};
show(entry(0));
