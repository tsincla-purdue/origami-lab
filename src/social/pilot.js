const byId = id => document.getElementById(id);
const canvas = byId('sheet');
const ink = canvas.getContext('2d');
let state, drawing, busy = false, pendingId = sessionStorage.getItem('clydie-submission');
let displayedFaces = [], displayedEpisode, displayedEnd;
const bounds = p => Math.min(2, Math.max(-1, p));
const screen = p => [(p.x+1)*canvas.width/3,(2-p.y)*canvas.height/3];
const physical = event => {
  const rect = canvas.getBoundingClientRect();
  return {x:bounds(3*(event.clientX-rect.left)/rect.width-1),y:bounds(2-3*(event.clientY-rect.top)/rect.height)};
};
const labels = {'idle-timeout':'The human turn expired.', 'hard-timeout':'The encounter time expired.',
  quota:'The encounter completed.', 'episode-boundary':'Clydie moved to a new sheet.',
  relinquished:'The encounter ended.', 'worker-stop':'The pilot stopped.',
  'operator-disabled':'The operator closed invitations.', error:'This sheet could not be restored.'};

async function request(path, body) {
  const response = await fetch(path, body ? {method:'POST',headers:{'Content-Type':'application/json',
    ...(state?.csrf && {'X-Clydie-CSRF':state.csrf})},body:JSON.stringify(body)} : {});
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error),{status:response.status});
  return data;
}

function draw() {
  ink.clearRect(0,0,canvas.width,canvas.height);
  const creaseView = byId('crease').checked;
  const faces = creaseView ? [{gray:221,polygon:[{x:0,y:0},{x:1,y:0},{x:1,y:1},{x:0,y:1}]}] : displayedFaces;
  for (const face of faces) {
    const [first,...rest] = face.polygon.map(screen);
    ink.beginPath();
    ink.moveTo(...first);
    for (const p of rest) ink.lineTo(...p);
    ink.closePath();
    ink.fillStyle = face.gray > 175 ? '#faf4d7' : '#b6cdbb';
    ink.fill();
    ink.lineWidth = 2;
    ink.strokeStyle = '#575f50';
    ink.stroke();
    for (const mark of face.marks ?? []) {
      ink.beginPath(); ink.arc(...screen(mark),3,0,Math.PI*2); ink.fillStyle='#415443'; ink.fill();
    }
  }
  if (creaseView) {
    ink.setLineDash([5,5]);
    ink.strokeStyle='#546152';
    for (const {a,b} of state?.creases ?? []) {
      ink.beginPath(); ink.moveTo(...screen(a)); ink.lineTo(...screen(b)); ink.stroke();
    }
    ink.setLineDash([]);
  }
  if (drawing) {
    ink.beginPath();
    ink.moveTo(...screen(drawing.points[0]));
    for (const p of drawing.points.slice(1)) ink.lineTo(...screen(p));
    ink.lineWidth=4; ink.strokeStyle='#426e61'; ink.stroke();
  }
  if (state?.motor && !creaseView) {
    ink.beginPath(); ink.arc(...screen(state.motor),8,0,Math.PI*2);
    ink.fillStyle=state.turn === 'human' ? '#955332' : '#245545';
    ink.fill();
  }
}

function render() {
  if (state.episode !== displayedEpisode) {
    displayedFaces = [];
    displayedEpisode = state.episode;
    drawing = undefined;
  }
  if (state.faces) displayedFaces = state.faces;
  byId('status').value = state.phase === 'unavailable' ? 'Unavailable · saving or diagnostics' :
    state.pending ? state.deferred ? 'Invitation pending · next sheet' : 'Invitation pending' :
    state.turn === 'human' ? 'Your turn' : state.phase === 'human' ? 'Human turn · viewing' :
    state.busy && !state.lease ? 'Clydie’s turn · encounter in progress' : 'Clydie’s turn';
  if (!state.faces && displayedFaces.length) byId('status').value += ' · preview unavailable';
  if (state.lastEnd && state.lastEnd.encounter !== displayedEnd) {
    displayedEnd = state.lastEnd.encounter;
    byId('feedback').textContent = labels[state.lastEnd.reason] ?? 'The encounter ended.';
  }
  byId('hand').textContent = state.handMode ?? '—';
  byId('moves').textContent = state.remainingGestures ?? '—';
  byId('invite').disabled = !state.canInvite || busy;
  if (state.turn === 'human') byId('crease').checked = false;
  byId('crease').disabled = state.turn === 'human';
  byId('actions').disabled = state.turn !== 'human' || busy;
  byId('leave').hidden = !state.lease;
  canvas.dataset.turn = state.turn;
  draw();
}

function sheetKey() {
  return {episode:state.episode,revision:state.revision,...(state.lease && {lease:state.lease})};
}

async function mutate(path, data) {
  if (busy) return;
  busy=true;
  render();
  try { await request('/api/'+path,data); }
  catch (error) { byId('feedback').textContent = error.message; }
  finally { busy=false; }
}

function submit(gesture) {
  if (busy || state?.turn !== 'human') return;
  pendingId=crypto.randomUUID();
  sessionStorage.setItem('clydie-submission',pendingId);
  void mutate('gesture',{...sheetKey(),id:pendingId,gesture});
}

byId('login').addEventListener('submit',async event => {
  event.preventDefault();
  try { await request('/api/login',{secret:byId('secret').value}); await poll(); }
  catch (error) { byId('status').value=error.message; }
  finally { byId('secret').value=''; }
});
byId('crease').addEventListener('change',draw);
byId('invite').addEventListener('click',() => mutate('invite',{episode:state.episode,revision:state.inviteRevision,id:crypto.randomUUID()}));
byId('leave').addEventListener('click',() => mutate('relinquish',{episode:state.episode,revision:state.leaseRevision,lease:state.lease,id:crypto.randomUUID()}));
for (const button of document.querySelectorAll('[data-action]')) {
  button.addEventListener('click',() => submit({kind:button.dataset.action}));
}
canvas.addEventListener('pointerdown',event => {
  if (state?.turn !== 'human' || busy || drawing || event.button !== 0) return;
  canvas.setPointerCapture(event.pointerId);
  drawing={id:event.pointerId,mode:document.querySelector('[name=mode]:checked').value,points:[physical(event)]};
  draw();
});
canvas.addEventListener('pointermove',event => {
  if (drawing?.id !== event.pointerId) return;
  if (drawing.points.length < 127) drawing.points.push(physical(event));
  else drawing.points[126]=physical(event);
  draw();
});
canvas.addEventListener('pointerup',event => {
  if (drawing?.id !== event.pointerId) return;
  const {mode,points}=drawing;
  drawing=undefined;
  const at=physical(event);
  if (points.length === 1 && Math.hypot(at.x-points[0].x,at.y-points[0].y) < .01) {
    submit({kind:mode === 'drag' ? 'beginDrag' : 'beginTrace',at});
  } else submit({kind:mode,points:[...points,at]});
  draw();
});
canvas.addEventListener('pointercancel',() => { drawing=undefined; draw(); });

async function poll() {
  try {
    const next=await request('/api/state');
    state=next;
    byId('login').hidden=true;
    byId('play').hidden=false;
    render();
    if (pendingId) {
      try {
        const result=await request('/api/result/'+pendingId);
        if (result.disposition === 'orphaned' || !['pending','executing'].includes(result.status)) {
          byId('feedback').textContent=result.disposition === 'orphaned' ?
            'The interrupted sheet could not be restored. The recorded outcome is retained for review.' :
            result.outcome?.outcome ? `Paper outcome · ${result.outcome.outcome}` :
            result.status === 'executed' ? 'Gesture complete.' : 'Gesture interrupted.';
          pendingId=null;
          sessionStorage.removeItem('clydie-submission');
        }
      } catch (error) {
        if (error.status === 404 && !busy) {
          pendingId=null;
          sessionStorage.removeItem('clydie-submission');
          byId('feedback').textContent='No completed gesture was recorded for that request.';
        }
      }
    }
  } catch (error) {
    state=undefined;
    byId('status').value=error.status === 401 ? 'Pilot sign-in required' : 'Offline';
    byId('login').hidden=error.status !== 401;
    byId('play').hidden=true;
  }
}
async function refresh() { await poll(); setTimeout(refresh,750); }
void refresh();
