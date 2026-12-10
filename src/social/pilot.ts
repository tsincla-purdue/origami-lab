import '../style.css';
import './pilot.css';
import {PAPER_STYLES, paperInView, type PaperState, type PaperStyle} from '../lab';
import type {Point} from '../clydie/protocol';
import type {GesturePress} from '../playground/gestures';
import {connectPointerInput, paperPoint} from '../playground/pointer-gestures';
import {timeInteraction} from '../playground/interaction-timing';
import {constraintMarkup, cornerHandles, faceColor, foldedFacets, intersectionIndicator, lineHandles, markMarkup, packetMarkup, paperMarkup, paperPixelUnit,
  paperViewBox, previewMarkup, styleSwatch} from '../playground/paper-view';
import {MAX_POINTER_SAMPLES, type PilotGesture} from './gesture-plan';
import {createMotorMirror, motorMessage, salient, sameScene, tracePoint,
  type MotorEntry, type MotorMirror, type MotorTrial, type ScenePage, type TactilePreview} from './mirror';

type State = {
  episode: number; revision?: string; inviteRevision?: string; leaseRevision?: string; lease?: string;
  phase: 'human' | 'clydie' | 'unavailable'; turn: 'human' | 'read-only'; canInvite: boolean;
  invitationMessage?: string;
  sheet?: {age: number; decisions: number};
  pending: boolean; deferred: boolean; busy: boolean; remainingGestures?: number; csrf: string;
  motorCursor?: number; motor?: Point; response?: {gesture: number; start: number; end?: number} | null;
  underTension?: boolean;
  lastEnd?: {encounter: string; reason: string};
};
type Drawing = {id: number; revision: string; preview: ReturnType<MotorMirror['startPreview']>; mode: 'drag' | 'trace' | 'move' | 'markAt'; points: Point[]};
type Outcome = {status: string; disposition: string; primitives: number; outcome: {outcome?: string} | null};
type Submission = {id: string; episode?: string; start?: number; expected?: readonly MotorEntry[];
  actual: MotorEntry[]; result?: Outcome; prediction?: MotorTrial};

const byId = <T extends HTMLElement | SVGElement = HTMLElement>(id: string) => document.getElementById(id) as unknown as T;
const paper = byId<SVGSVGElement>('paper');
const key = 'clydie-submission';
const saved = sessionStorage.getItem(key);
let pending: Submission | undefined = saved ? {id: saved, actual: []} : undefined;
let state: State | undefined, mirror: MotorMirror | undefined, scene: ScenePage | undefined;
let epoch: string | undefined, aligned: string | undefined, drawing: Drawing | undefined, trial: TactilePreview | undefined;
let hover: TactilePreview | undefined, hoverAt: Point | undefined;
let pointerSample: {input: GesturePress; point?: Point} | undefined;
let backupPaper: PaperState | undefined, mismatch = false, busy = false, polling = false, creaseView = false;
let skipped: number | undefined, playbackTimer: number | undefined, pollingTimer: number | undefined;
let trace: readonly Point[] = [], responseMessage = '', notice = '', lastEnd: string | undefined;
let style: PaperStyle | undefined, lastPaper: PaperState | undefined, lastStyle: PaperStyle | undefined;
let lastCrease = false;
let displayPaper: ReturnType<typeof paperInView> | undefined;
let marksKey: {paper: PaperState; unit: number; crease: boolean; confirmed?: number} | undefined;
let confirmedMark: {paper: PaperState; id: number} | undefined;
const layers = new Map<string, string>();
const layerIds = ['paper-art', 'paper-marks', 'paper-handles', 'paper-preview', 'motor-overlay'];

function setLayer(id: string, markup: string) {
  if (layers.get(id) === markup) return;
  layers.set(id, markup);
  byId(id).innerHTML = markup;
}

function selectedMode() {
  return document.querySelector<HTMLInputElement>('[name=mode]:checked')!.value as Drawing['mode'];
}
const endMessages: Record<string, string> = {'idle-timeout': 'Your turn expired.', 'hard-timeout': 'The encounter time expired.',
  quota: 'You used all ten moves.', 'episode-boundary': 'Clydie moved to a new sheet.', relinquished: 'The encounter ended.',
  'worker-stop': 'The playground stopped.', 'operator-disabled': 'The operator closed invitations.', error: 'This sheet could not be restored.'};

async function request<T>(path: string, body?: object): Promise<T> {
  const response = await fetch(path, {signal: AbortSignal.timeout(6000), ...(body && {
    method: 'POST', headers: {'Content-Type': 'application/json', ...(state && {'X-Clydie-CSRF': state.csrf})},
    body: JSON.stringify(body),
  })});
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.error), {status: response.status});
  return data;
}

function controlsReady() {
  return state?.turn === 'human' && aligned === state.revision && mirror && !scene && !pending && !busy && !mismatch && !creaseView;
}

function playingResponse() {
  const bout = state?.response;
  const cursor = mirror?.cursor();
  return Boolean(bout && cursor !== undefined && skipped !== bout.gesture && cursor >= bout.start &&
    (bout.end === undefined ? state?.phase === 'clydie' && state.busy : cursor < bout.end));
}

function drawingPoint(input: GesturePress) {
  const size = mirror?.experiment().final.size;
  const point = size && paperPoint(paper, size, input.point);
  if (point) return {x: Math.min(2, Math.max(-1, point.x)), y: Math.min(2, Math.max(-1, point.y))};
}

function gestureFor({mode, points}: Drawing, endpoint: Point): PilotGesture {
  if (mode === 'move' || mode === 'markAt') return {kind: mode, at: endpoint};
  if (points.length === 1 && Math.hypot(endpoint.x - points[0].x, endpoint.y - points[0].y) < .01) {
    return {kind: mode === 'drag' ? 'beginDrag' : 'beginTrace', at: endpoint};
  }
  return {kind: mode, points: [...points, endpoint]};
}

function draw() {
  const authoritative = mirror?.view();
  const prediction = pending?.episode === epoch && pending?.start === mirror?.cursor() ? pending?.prediction : undefined;
  const markProbe = drawing?.mode === 'markAt' || Boolean(hover && !drawing);
  const local = trial ?? hover;
  const view = local?.view ?? prediction?.view ?? authoritative;
  // Accepted material belongs to the verified mirror, including marks during a pending submission.
  const physical = mismatch ? backupPaper : authoritative?.experiment.final;
  const appearance = style ?? authoritative?.experiment.appearance.paperStyle ?? 'classic';
  if (!physical) {
    for (const id of layerIds) setLayer(id, '');
    lastPaper = undefined;
    marksKey = undefined;
    return;
  }
  if (physical !== lastPaper || !displayPaper) displayPaper = paperInView(physical);
  const stateInView = displayPaper;
  if (physical !== lastPaper || appearance !== lastStyle || creaseView !== lastCrease) {
    lastPaper = physical;
    lastStyle = appearance;
    lastCrease = creaseView;
    paper.setAttribute('viewBox', paperViewBox(stateInView, creaseView));
    byId('paper-scene').setAttribute('transform', `translate(0 ${stateInView.size}) scale(1 -1)`);
    setLayer('paper-art', paperMarkup(stateInView, appearance, creaseView));
    const count = stateInView.facets.length;
    byId('sheet-caption').textContent = `${count} ${count === 1 ? 'facet' : 'facets'}`;
    byId('legend').style.setProperty('--paper-front', faceColor(appearance, 'front'));
    byId('legend').style.setProperty('--paper-back', faceColor(appearance, 'back'));
    byId('legend').innerHTML = creaseView ? '<span><i class="swatch crease-swatch"></i> Crease</span>' :
      '<span><i class="swatch front"></i> Front</span><span><i class="swatch back"></i> Reverse</span>';
  }
  const unit = paperPixelUnit(paper);
  const last = mirror?.last();
  const predictedEntries = prediction?.entries;
  const predictedLast = predictedEntries?.at(predictedEntries.at(-1)?.command.kind === 'release' && predictedEntries.length > 1 ? -2 : -1);
  const feedback = local?.feedback ?? predictedLast?.feedback ?? last?.feedback;
  const hand = mismatch ? state?.motor : view?.motor;
  const stroke = local?.stroke ?? trace;
  const snapped = !mismatch && Boolean(view?.snapped);
  const guide = !creaseView && !mismatch ? view?.draft : undefined;
  const endpoint = prediction?.after.validation?.status === 'accepted' ? prediction.after.experiment.final : view?.endpoint;
  const preview = guide && endpoint ? paperInView(endpoint) : undefined;
  const selection = guide && view?.selection;
  const verdict = view?.validation ?? local?.verdict ?? feedback?.validation;
  const blocked = !mismatch && (verdict?.status === 'rejected' || verdict?.status === 'unverified');
  const contact = !mismatch && view?.handMode === 'tracing' ? view.contact : undefined;
  const contactPoint = contact ? view?.contactPoint ?? hand : hand;
  const intersection = contact === 'intersection' ? view?.intersection : undefined;
  const readyMark = markProbe && intersection;
  const existingMark = markProbe && contact === 'mark';
  const motionEvents = feedback?.events ?? [];
  const pulse = mismatch || local ? '' : motionEvents.filter(event => event.kind === 'snap-acquired' || event.kind === 'snap-lost')
    .map(event => intersectionIndicator(event.motor, unit,
      event.kind === 'snap-acquired' ? 'tactile-snap-pulse' : 'tactile-snap-release')).join('');
  const confirmed = !mismatch && confirmedMark?.paper === physical ? confirmedMark.id : undefined;
  if (!marksKey || marksKey.paper !== physical || marksKey.crease !== creaseView || marksKey.unit !== unit || marksKey.confirmed !== confirmed) {
    setLayer('paper-marks', markMarkup(creaseView ? physical : stateInView, unit, creaseView, confirmed));
    marksKey = {paper:physical, crease:creaseView, unit, confirmed};
  }
  setLayer('paper-preview', creaseView ? '' :
    (byId<HTMLInputElement>('show-layers').checked ? `<g class="layer-outline">${foldedFacets(stateInView)}</g>` : '') +
    (selection && guide ? packetMarkup(stateInView, selection, guide, unit, guide.packet) : '') +
    previewMarkup(stateInView, guide, preview, undefined, unit, !selection) +
    (mismatch ? '' : constraintMarkup(undefined, guide, view?.issue, [], unit) +
      intersectionIndicator(snapped ? guide?.destination : undefined, unit, 'tactile-snap-landing') +
      intersectionIndicator(readyMark ? readyMark.position : undefined, unit, 'tactile-mark-ready') +
      intersectionIndicator(existingMark ? contactPoint : undefined, unit, 'tactile-mark-existing') +
      intersectionIndicator(markProbe && !readyMark && !existingMark ? hand : undefined, unit, 'tactile-mark-unavailable') +
      intersectionIndicator(!markProbe && contact ? contactPoint : undefined, unit, intersection ? 'tactile-mark-ready' : 'tactile-contact') +
      intersectionIndicator(blocked ? guide?.anchor ?? hand : undefined, unit, 'tactile-resistance') + pulse));
  const grips = controlsReady() && !drawing && !markProbe && !creaseView ? mirror?.grips() : undefined;
  setLayer('paper-handles', grips ? lineHandles(grips.lines, unit) + cornerHandles(grips.corners, unit) : '');
  setLayer('motor-overlay', creaseView || !hand ? '' :
    (stroke.length > 1 ? `<polyline class="motor-trace" points="${stroke.map(({x,y}) => `${x},${y}`).join(' ')}"/>` : '') +
    `<circle class="motor-hand${snapped ? ' is-snapped' : ''}${blocked ? ' is-blocked' : ''}" cx="${hand.x}" cy="${hand.y}" r="${6 * unit}"/>`);
  paper.dataset.cursor = String(mirror?.cursor() ?? 0);
  paper.dataset.hand = view?.handMode ?? 'idle';
  paper.dataset.tension = String(view?.underTension === true);
  paper.dataset.epoch = epoch ?? '';
  paper.dataset.actor = local || (state?.turn === 'human' && !playingResponse()) ? 'human' : 'clydie';
  paper.dataset.snap = String(snapped);
  paper.dataset.gesture = drawing ? 'preview' : 'idle';
  paper.dataset.verdict = verdict?.status ?? '';
}

function renderPreview() {
  const verdict = trial?.view.validation ?? trial?.verdict;
  const panel = byId('feedback');
  const hoverMessage = hover?.view.contact === 'mark' ? 'This intersection is already marked.' :
    hover?.view.intersection ? 'Intersection available to mark.' : 'No accessible intersection here.';
  const feedback = trial ? trial.message || verdict?.reason || trial.view.issue?.reason || '' :
    hover ? hoverMessage : !mismatch && mirror?.view().underTension ? 'Flap under tension.' :
      playingResponse() ? responseMessage : notice;
  if (panel.textContent !== feedback) panel.textContent = feedback;
  const badge = byId('gesture-status');
  badge.hidden = !verdict;
  badge.className = `status-pill ${verdict?.status ?? ''}`;
  badge.textContent = verdict?.status === 'accepted' ? (trial?.view.snapped ? 'Preview aligned' : 'Fold preview') :
    verdict?.status === 'rejected' ? 'Blocked' : 'Unverified';
  draw();
}

function render() {
  if (!state) return;
  const playable = Boolean(controlsReady());
  const watching = playingResponse();
  const deferred = state.sheet ? 'Invitation pending · next play interval' : 'Invitation pending · next sheet';
  byId<HTMLOutputElement>('status').value = state.phase === 'unavailable' ? 'Saving the sheet' :
    state.pending ? state.deferred ? deferred : 'Invitation pending' :
    watching ? 'Watching Clydie respond' : state.turn === 'human' ? playable || creaseView ? 'Your turn' : 'Synchronizing the sheet' :
    state.phase === 'human' ? 'Human turn · viewing' : state.invitationMessage ?? 'Clydie’s turn';
  byId<HTMLButtonElement>('invite').disabled = !state.canInvite || busy;
  const age = byId('sheet-age');
  age.hidden = !state.sheet;
  if (state.sheet) age.textContent = `Sheet age ${state.sheet.age.toLocaleString()} / ${state.sheet.decisions.toLocaleString()} decisions`;
  byId('leave').hidden = !state.lease;
  byId('skip-response').hidden = !watching;
  byId('quota').hidden = state.remainingGestures === undefined;
  byId('moves').textContent = String(state.remainingGestures ?? '—');
  byId<HTMLFieldSetElement>('actions').disabled = !playable;
  const view = mirror?.view();
  const hand = view?.handMode;
  const tension = view?.underTension === true && !mismatch;
  byId('move-mode').hidden = hand === 'idle' || !hand;
  const continuing = byId('move-mode').querySelector('input')!;
  if (byId('move-mode').hidden && continuing.checked) document.querySelector<HTMLInputElement>('[value=drag]')!.checked = true;
  const release = document.querySelector<HTMLButtonElement>('[data-action=release]')!;
  release.disabled = hand === 'idle' && !tension;
  release.textContent = tension ? 'Let settle' : 'Release';
  document.querySelector<HTMLButtonElement>('[data-action=unfold]')!.textContent = tension ? 'Pull again' : 'Unfold';
  byId('cancel-gesture').hidden = !drawing;
  paper.dataset.turn = playable ? 'human' : 'read-only';
  byId('folded-view').setAttribute('aria-pressed', String(!creaseView));
  byId('crease-view').setAttribute('aria-pressed', String(creaseView));
  renderPreview();
}

function cancelGesture(update = true) {
  const id = drawing?.id;
  drawing = undefined;
  trial = hover = undefined;
  hoverAt = undefined;
  pointerSample = undefined;
  if (id !== undefined) pointer.ended(id);
  if (update) render();
}

function resetSheet(next?: string) {
  cancelGesture(false);
  window.clearTimeout(playbackTimer);
  playbackTimer = undefined;
  epoch = next;
  mirror = scene = undefined;
  aligned = undefined;
  mismatch = false;
  backupPaper = undefined;
  confirmedMark = undefined;
  skipped = undefined;
  responseMessage = '';
  trace = [];
}

function finishSubmission() {
  const result = pending?.result;
  if (!result || !pending) return;
  if (result.status === 'executed' && result.disposition !== 'orphaned' && pending.expected && pending.episode === epoch &&
      (mirror?.cursor() ?? 0) < pending.start! + pending.expected.length && !mismatch) return;
  if (result.disposition === 'orphaned' || result.status === 'partial' || result.status === 'aborted') {
    notice = 'The gesture was interrupted. Showing the current sheet.';
  } else if (pending.expected && pending.actual.length < pending.expected.length) {
    notice = 'The gesture executed. Showing the current host sheet. The preview could not be verified.';
  } else if (pending.expected && !sameScene(pending.actual, pending.expected)) {
    notice = `The preview differed from the executed gesture. Showing the host result. ${motorMessage(pending.actual)}`;
  } else {
    notice = motorMessage(pending.actual) || (result.outcome?.outcome ? `Gesture ${result.outcome.outcome}.` : 'Gesture executed.');
  }
  pending = undefined;
  sessionStorage.removeItem(key);
}

function advance() {
  if (!mirror || !scene) return;
  const current = scene;
  const paced = playingResponse();
  let count = 0;
  let dwell = 42;
  const started = performance.now();
  while (mirror.cursor() < current.next) {
    const i = mirror.cursor();
    const entry = current.entries[i - current.offset];
    const foreground = playingResponse();
    if (count && !paced && foreground) break;
    if (current.openingRelaxations?.includes(i)) mirror.relaxOpening();
    if (!mirror.apply(entry)) mismatch = true;
    const acceptedMark = !mismatch && entry.command.kind === 'mark' && entry.feedback.validation?.status === 'accepted';
    if (acceptedMark) {
      const marked = mirror.experiment();
      confirmedMark = {paper:marked.final, id:marked.attempts.length};
    }
    trace = tracePoint(entry, trace);
    const significant = foreground && salient(entry);
    if (significant) {
      responseMessage = motorMessage([entry]) || responseMessage;
      dwell = entry.command.kind === 'release' || entry.feedback.validation ? 180 : 95;
    }
    if (pending && pending.episode === epoch && pending.expected && i >= pending.start! && i < pending.start! + pending.expected.length) {
      pending.actual.push(entry);
    }
    count++;
    if (significant || acceptedMark || foreground && count >= 8 || performance.now() - started >= 8) break;
  }
  if (mirror.cursor() === current.next) {
    if (current.openingRelaxations?.includes(current.next)) mirror.relaxOpening();
    scene = undefined;
    if (current.next === current.end) {
      backupPaper = current.material;
      const view = mirror.view();
      mismatch ||= !sameScene(view.experiment.final, current.material) ||
        !sameScene(view.motor, current.motor) || view.handMode !== current.handMode ||
        Boolean(view.underTension) !== Boolean(current.underTension);
      if (mismatch) notice = 'The motor replay differs from the host. Showing the host sheet. Reload to retry.';
      else aligned = current.revision;
    }
    finishSubmission();
  } else {
    playbackTimer = window.setTimeout(() => { playbackTimer = undefined; advance(); }, paced ? dwell : 0);
  }
  render();
}

async function refreshScene(next: State) {
  if (!next.inviteRevision || next.motorCursor === undefined || scene) return;
  if (aligned === next.revision) {
    if (next.underTension === false && mirror?.relaxOpening()) notice = 'Flap settled.';
    return;
  }
  const previous = mirror?.cursor() ?? 0;
  const data = await request<ScenePage>(`/api/scene/${next.inviteRevision}/${previous}`);
  if (epoch !== data.episode || data.offset !== previous) return;
  mirror ??= createMotorMirror(data);
  scene = data;
  advance();
}

async function poll() {
  if (polling) return;
  polling = true;
  try {
    state = await request<State>('/api/state');
    byId('login').hidden = true;
    byId('play').hidden = byId('turn').hidden = false;
    if (state.inviteRevision !== epoch) resetSheet(state.inviteRevision);
    if (hover && (state.turn !== 'human' || aligned !== state.revision)) hover = hoverAt = undefined;
    if (drawing && (state.turn !== 'human' || state.revision !== drawing.revision)) {
      cancelGesture(false);
      notice = 'The turn changed. The preview was discarded.';
    }
    if (state.lastEnd && state.lastEnd.encounter !== lastEnd) {
      lastEnd = state.lastEnd.encounter;
      if (!pending) notice = state.sheet && state.lastEnd.reason === 'episode-boundary'
        ? 'The play interval ended.' : endMessages[state.lastEnd.reason] ?? 'The encounter ended.';
    }
    try { await refreshScene(state); }
    catch (error) {
      if ((error as {status?: number}).status !== 409) throw error;
      resetSheet();
    }
    if (pending && !busy && !pending.result) {
      try {
        const result = await request<Outcome>(`/api/result/${pending.id}`);
        if (result.disposition === 'orphaned' || !['pending', 'executing'].includes(result.status)) pending.result = result;
      } catch (error) {
        if ((error as {status?: number}).status !== 404) throw error;
        pending.result = {status: 'aborted', disposition: 'unknown', primitives: 0, outcome: null};
      }
    }
    finishSubmission();
    render();
  } catch (error) {
    if ((error as {status?: number}).status === 401) {
      state = undefined;
      resetSheet();
      byId('login').hidden = false;
      byId('play').hidden = byId('turn').hidden = true;
      byId<HTMLOutputElement>('status').value = 'Sign in to join shared play';
    } else if (state) {
      cancelGesture(false);
      aligned = undefined;
      notice = 'Connection interrupted. Reconnecting to the host.';
      render();
    }
  } finally {
    polling = false;
    window.clearTimeout(pollingTimer);
    pollingTimer = window.setTimeout(poll, state ? 720 : 1500);
  }
}

async function mutate(path: string, data: object) {
  if (busy) return;
  busy = true;
  render();
  try { await request(`/api/${path}`, data); }
  catch (error) {
    const failure = error as Error & {status?: number};
    if (failure.status && path === 'gesture') {
      pending = undefined;
      sessionStorage.removeItem(key);
    }
    aligned = undefined;
    notice = failure.status === 409 ? 'The turn or sheet changed. Synchronizing with the host.' : failure.message;
  } finally {
    busy = false;
    render();
    void poll();
  }
}

function submit(gesture: PilotGesture, prediction?: MotorTrial) {
  if (!controlsReady() || !state || !mirror) return;
  hover = hoverAt = undefined;
  const expected = prediction ?? mirror.trial(gesture);
  pending = {id: crypto.randomUUID(), episode: epoch, start: mirror.cursor(), expected: expected.entries, actual: [], prediction: expected};
  sessionStorage.setItem(key, pending.id);
  notice = 'Sending the gesture';
  void mutate('gesture', {id: pending.id, episode: state.episode, revision: state.revision, lease: state.lease, gesture});
}

const pointer = connectPointerInput(paper, {
  press(input) {
    const point = drawingPoint(input);
    if (!controlsReady() || drawing || !point || !state?.revision || !mirror) return;
    const mode = selectedMode();
    hover = hoverAt = undefined;
    drawing = {id: input.id, mode, points: [point], revision: state.revision, preview:mirror.startPreview()};
    trial = drawing.preview(gestureFor(drawing, point));
    render();
    return {};
  },
  tracking: () => drawing,
  noticeMovement(input) {
    if (drawing?.id !== input.id) return;
    const point = drawingPoint(input);
    pointerSample = {input, point};
    if (!point) return;
    if (drawing.points.length < MAX_POINTER_SAMPLES - 1) drawing.points.push(point);
    else drawing.points[MAX_POINTER_SAMPLES - 2] = point;
  },
  move(input) {
    if (!mirror || (drawing && drawing.id !== input.id)) return;
    if (!drawing && (!controlsReady() || selectedMode() !== 'markAt')) return;
    const point = pointerSample?.input === input ? pointerSample.point : drawingPoint(input);
    if (!point) return;
    if (drawing) trial = drawing.preview(gestureFor(drawing, point));
    else {
      if (hoverAt?.x === point.x && hoverAt.y === point.y) return;
      hoverAt = point;
      hover = mirror.startPreview()({kind:'markAt', at:point});
    }
    timeInteraction('render', renderPreview);
  },
  finish(input) {
    if (drawing?.id !== input.id) return;
    const point = drawingPoint(input);
    const gesture = point && gestureFor(drawing, point);
    const revision = drawing.revision;
    cancelGesture(false);
    if (gesture && revision === state?.revision) submit(gesture);
    render();
  },
  cancelPointer(id) { if (drawing?.id === id) cancelGesture(); },
  leave() {
    if (!hover) return;
    hover = hoverAt = undefined;
    renderPreview();
  },
});

byId<HTMLFormElement>('login').addEventListener('submit', async event => {
  event.preventDefault();
  const secret = byId<HTMLInputElement>('secret');
  try { await request('/api/login', {secret: secret.value}); await poll(); }
  catch (error) { byId<HTMLOutputElement>('status').value = (error as Error).message; }
  finally { secret.value = ''; }
});
byId('invite').addEventListener('click', () => state && void mutate('invite', {id: crypto.randomUUID(),
  episode: state.episode, revision: state.inviteRevision}));
byId('leave').addEventListener('click', () => {
  cancelGesture(false);
  if (state) void mutate('relinquish', {id: crypto.randomUUID(), episode: state.episode,
    revision: state.leaseRevision, lease: state.lease});
});
byId('skip-response').addEventListener('click', () => {
  skipped = state?.response?.gesture;
  window.clearTimeout(playbackTimer);
  playbackTimer = undefined;
  advance();
  render();
});
byId('cancel-gesture').addEventListener('click', () => cancelGesture());
byId('show-layers').addEventListener('change', draw);
for (const mode of document.querySelectorAll('[name=mode]')) mode.addEventListener('change', () => {
  hover = hoverAt = undefined;
  renderPreview();
});
window.addEventListener('keydown', event => { if (event.key === 'Escape' && drawing) cancelGesture(); });
for (const [id, unfolded] of [['folded-view', false], ['crease-view', true]] as const) {
  byId(id).addEventListener('click', () => { cancelGesture(false); creaseView = unfolded; render(); });
}
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-action]')) {
  const kind = button.dataset.action as 'release' | 'flip' | 'unfold';
  button.addEventListener('click', () => submit({kind}));
}
for (const {id, name} of PAPER_STYLES) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'style-choice';
  button.setAttribute('aria-label', name);
  button.setAttribute('aria-pressed', String(id === 'classic'));
  button.innerHTML = styleSwatch(id);
  button.addEventListener('click', () => {
    style = id;
    byId('style-name').textContent = name;
    for (const option of byId('paper-styles').querySelectorAll('button')) option.setAttribute('aria-pressed', String(option === button));
    draw();
  });
  byId('paper-styles').append(button);
}
void poll();
