// Runs spacetime's estimator (spacetime_demo.wasm) online, off the page's thread.
//
// Online, like the standalone interface's WallClock: playback time follows the wall clock, a row is
// estimated at every node time that has passed, and when a solve overruns, the rows it missed are
// skipped (the estimator never waits). After a settings change, the estimator is rebuilt and caught
// up unpaced over the last second of data, then goes on live from the same playback time.
//
// Page -> worker: {type: 'configure', settings}, {type: 'play', playing}
// Worker -> page: {type: 'progress', loaded, total}, {type: 'ready', start, end, period, length},
//                 {type: 'frame', ...}, {type: 'busy', busy}, {type: 'error', message}

importScripts('spacetime_demo.js');

let demo = null;
let start = 10, end = 20, period = 1 / 30;
let settings = null;
let playing = true;
let playTime = 10;        // trial time [s] shown
let anchor = 0;           // performance.now() at which playTime was `anchorTime`
let anchorTime = 10;
let lastRow = -Infinity;  // trial time of the latest row estimated
let timer = null;
let pendingSettings = null;
let skipped = 0;

const now = () => performance.now();
const clock = () => (playing ? anchorTime + (now() - anchor) / 1000 : anchorTime);
const snap = (t) => start + Math.floor((t - start) / period + 1e-9) * period;

function rebase(t) {
  anchorTime = t;
  anchor = now();
}

function post(frame, extra) {
  const transfer = [];
  for (const k of ['poses', 'ellipsoids', 'truth', 'accuracy']) if (frame[k]) transfer.push(frame[k].buffer);
  postMessage(Object.assign({ type: 'frame', playing, skipped }, extra, frame), transfer);
}

// Rebuilds the estimator from `s` and catches it up to `t` without pacing.
function configure(s, t) {
  postMessage({ type: 'busy', busy: true });
  const from = Math.max(start, snap(t - 1.0));
  demo.configure(Object.assign({}, s, { start: from }));
  lastRow = -Infinity;
  skipped = 0;
  let frame = null;
  const scored = []; // every catch-up step's ground-truth scores, sent with the last one
  for (let row = from; row <= t + 1e-9; row += period) {
    const t0 = now();
    frame = demo.step(row);
    frame.stepMs = now() - t0;
    if (frame.accuracy) scored.push(...frame.accuracy);
    lastRow = row;
  }
  if (frame) {
    frame.accuracy = new Float64Array(scored);
    post(frame, { warmup: true });
  }
  postMessage({ type: 'busy', busy: false });
}

function tick() {
  timer = null;
  if (pendingSettings) {
    settings = pendingSettings;
    pendingSettings = null;
    configure(settings, snap(clock()));
    rebase(lastRow);
  }

  let t = clock();
  if (t > end) {
    // Loop: start the trial again with a fresh estimator.
    rebase(start);
    configure(settings, start);
    rebase(start);
    t = start;
  }

  if (playing) {
    const latest = snap(t);
    if (latest > lastRow + period / 2) {
      // Rows that passed while the last solve ran are skipped, as in real time.
      const missed = Math.round((latest - lastRow) / period) - 1;
      if (Number.isFinite(missed) && missed > 0) skipped += missed;
      const t0 = now();
      const frame = demo.step(latest);
      frame.stepMs = now() - t0;
      lastRow = latest;
      post(frame, { lag: clock() - latest });
    }
    const next = lastRow + period;
    timer = setTimeout(tick, Math.max(0, (next - clock()) * 1000));
  }
}

function schedule() {
  if (timer !== null) clearTimeout(timer);
  timer = setTimeout(tick, 0);
}

onmessage = (event) => {
  const msg = event.data;
  try {
    if (msg.type === 'configure') {
      pendingSettings = msg.settings;
      if (!demo) return;
      if (!playing) {
        // Paused: rebuild now and show the result at the paused time.
        settings = pendingSettings;
        pendingSettings = null;
        configure(settings, Math.max(start, lastRow > start ? lastRow : snap(anchorTime)));
        return;
      }
      schedule();
    } else if (msg.type === 'play') {
      if (msg.playing === playing) return;
      rebase(clock());
      playing = msg.playing;
      if (playing) {
        rebase(lastRow > -Infinity ? lastRow : anchorTime);
        schedule();
      } else {
        if (timer !== null) clearTimeout(timer);
        timer = null;
        rebase(lastRow);
        post(demo.draw(lastRow), {});
      }
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message ? e.message : e) });
  }
};

// Load the module, reporting the data package's download progress.
createSpacetimeDemo({
  locateFile: (path) => path,
  setStatus: (text) => {
    const m = /\((\d+(?:\.\d+)?)\/(\d+(?:\.\d+)?)\)/.exec(text || '');
    if (m) postMessage({ type: 'progress', loaded: +m[1], total: +m[2] });
  },
  print: () => {},
  printErr: () => {},
}).then((Module) => {
  try {
    demo = new Module.LiveDemo();
    start = demo.startTime();
    end = demo.endTime();
    period = demo.period();
    postMessage({ type: 'ready', start, end, period, length: demo.length() });
    settings = pendingSettings;
    pendingSettings = null;
    if (settings) {
      configure(settings, start);
      rebase(start);
      schedule();
    }
  } catch (e) {
    postMessage({ type: 'error', message: String(e && e.message ? e.message : e) });
  }
}, (e) => postMessage({ type: 'error', message: 'Could not load the estimator: ' + e }));
