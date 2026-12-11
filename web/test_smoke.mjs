// Smoke test of the browser demo's estimator, in Node: node web/test_smoke.mjs [seconds] [window] [--tips out.csv]
// Runs the online estimator over the start of the trial and prints the tip error against the Vicon
// tip marker and the step times. Exits non-zero if the estimate is missing or far off.
// --tips writes the paper tuning's tip position at every row, as web/tests/native_check does.
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const dist = path.join(path.dirname(fileURLToPath(import.meta.url)), 'dist');
const require = createRequire(import.meta.url);
process.chdir(dist); // the module finds spacetime_demo.{wasm,data} next to it
const createSpacetimeDemo = require(path.join(dist, 'spacetime_demo.js'));

const args = process.argv.slice(2);
const tipsAt = args.indexOf('--tips');
const tipsFile = tipsAt >= 0 ? path.resolve(args.splice(tipsAt, 2)[1]) : null;
const seconds = +(args[0] || 3);
const window = +(args[1] || 0.5);
const Module = await createSpacetimeDemo({ print: () => {}, printErr: () => {} });
const demo = new Module.LiveDemo();
const start = demo.startTime(), period = demo.period();

function run(settings) {
  demo.configure(Object.assign({ window, covariance: true }, settings));
  const errors = [], times = [], tips = [], scored = [];
  let frame;
  for (let k = 0; start + k * period <= start + seconds + 1e-9; k++) {
    const t0 = performance.now();
    frame = demo.step(start + k * period);
    times.push(performance.now() - t0);
    if (frame.accuracy) for (let i = 0; i < frame.accuracy.length; i += 4) scored.push([frame.accuracy[i + 2], frame.accuracy[i + 3]]);
    if (!frame.poses) continue;
    const n = frame.poses.length / 16;
    const tip = [frame.poses[16 * (n - 1) + 3], frame.poses[16 * (n - 1) + 7], frame.poses[16 * (n - 1) + 11]];
    tips.push([frame.time, ...tip].join(','));
    const at = Array.from({ length: frame.truth.length / 4 }, (_, i) => i).find((i) => Math.abs(frame.truth[4 * i + 3] - demo.length()) < 1e-6);
    if (at === undefined) continue; // the tip marker dropped out
    const truth = frame.truth.slice(4 * at, 4 * at + 3);
    if (k * period >= 0.5) errors.push(Math.hypot(tip[0] - truth[0], tip[1] - truth[1], tip[2] - truth[2]));
  }
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const nees = scored.filter((x) => Number.isFinite(x[1]));
  const rmse = Math.sqrt(mean(scored.map((x) => x[0])));
  return { rmse, nees: nees.length ? mean(nees.map((x) => x[1])) : NaN, samples: scored.length, tips, frame, meanError: mean(errors), maxError: Math.max(...errors), meanStep: mean(times.slice(5)), maxStep: Math.max(...times.slice(5)) };
}

let failed = false;
for (const [name, settings] of [
  ['paper tuning', {}],
  ['no covariance', { covariance: false }],
  ['gyros only', { aurora1: false }],
  ['locks', { lockBase: true, lockTip: true }],
  ['Q x100, R x0.01', { Q1: 100, Q2: 100, Q3: 100, Q4: 100, R_pose_rot: 0.01, R_pose_trans: 0.01, R_gyro: 0.01 }],
]) {
  const r = run(settings);
  const s = r.frame.stats;
  console.log(`${name.padEnd(16)} tip error mean ${(1000 * r.meanError).toFixed(1)} mm, max ${(1000 * r.maxError).toFixed(1)} mm | ` +
    `step ${r.meanStep.toFixed(1)} ms (max ${r.maxStep.toFixed(1)}) | solve ${s.solveMean.toFixed(1)} ms, covariance ${s.covarianceMean.toFixed(1)} ms | ` +
    `${s.variables} variables, ellipsoids: ${r.frame.ellipsoids ? r.frame.ellipsoids.length / 16 : 0}\n${''.padEnd(16)} all markers: position RMSE ${(1000 * r.rmse).toFixed(1)} mm, pose NEES ${r.nees.toFixed(1)} (${r.samples} samples)`);
  if (name === 'paper tuning' && tipsFile) fs.writeFileSync(tipsFile, r.tips.join('\n') + '\n');
  if (name === 'paper tuning' && !(r.meanError < 0.02 && r.frame.ellipsoids && r.samples > 0 && Number.isFinite(r.nees))) failed = true;
}
process.exit(failed ? 1 : 0);
