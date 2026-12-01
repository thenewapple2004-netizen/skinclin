// Checks the app's pure pipeline code in Node (no phone needed).
//   node tools/check_pipeline.mjs [fixtureDir] [headFixtureDir]
// fixtureDir (optional) holds <name>.jpg and <name>.rgb (the same image decoded by PIL) to verify
// that the JavaScript JPEG decoder + channel packing match the Python reference.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

// Bundle the dependency-free pipeline modules with esbuild, then import them.
const root = resolve(import.meta.dirname, '..');
const out = mkdtempSync(join(tmpdir(), 'skinclin-pipeline-'));
const { build } = await import('esbuild');
const entry = join(out, 'entry.ts');
const m = (f) => join(root, 'src/services/model', f).replace(/\\/g, '/');
writeFileSync(entry, [...['postprocess', 'pixels', 'quality', 'head'].map(m), ...['faceCheck', 'faceRegions', 'lines', 'spots', 'texture', 'flags'].map((f) => join(root, 'src/services/hybrid', f).replace(/\\/g, '/'))].map((f) => `export * from '${f}';`).join('\n'));
await build({ entryPoints: [entry], bundle: true, platform: 'node', format: 'esm', outfile: join(out, 'bundle.mjs'), logLevel: 'error' });
const { describeCam, isOutOfDistribution, normalizedEntropy, softmax, rgbToChw, centerCropRect, rgbaToRgb, estimateQuality, qualityMetrics, applyHead, decodeHead, assessFaces, faceSummary, MIN_FACE_SHARE, fillPolygon, regionMask, faceRegionMasks, FACE_OVAL, EXCLUDED_POLYGONS, prepare, analyzeLines, overallLevel, analyzeSpots, analyzeTexture, visibleCosmetic, SHOW_EXPERIMENTAL_PIGMENTATION } = await import(pathToFileURL(join(out, 'bundle.mjs')).href);

const jpeg = createRequire(import.meta.url)('jpeg-js');
let passed = 0;
const test = (name, fn) => {
  try {
    fn();
    console.log('PASS ', name);
    passed++;
  } catch (e) {
    console.log('FAIL ', name, '\n      ', e.message);
    process.exitCode = 1;
  }
};

// ── softmax / out-of-distribution ──
test('softmax sums to 1 and is stable for huge logits', () => {
  const p = softmax([1000, 999, 0]);
  assert.ok(Math.abs(p.reduce((a, b) => a + b) - 1) < 1e-12 && p[0] > p[1] && Number.isFinite(p[0]));
});
test('confident prediction is accepted', () => assert.equal(isOutOfDistribution(softmax([8, 0, 0, 0, 0, 0, 0, 0, 0, 0])), false));
test('flat prediction (23 classes) is rejected as out-of-distribution', () => {
  const flat = softmax(new Array(23).fill(0.1));
  assert.ok(normalizedEntropy(flat) > 0.99);
  assert.equal(isOutOfDistribution(flat), true);
});
test('low top confidence is rejected even with moderate entropy', () => {
  const p = new Array(23).fill((1 - 0.14) / 22);
  p[0] = 0.14;
  assert.equal(isOutOfDistribution(p), true);
});
test('spread across 3 plausible classes is NOT rejected', () => {
  const p = softmax([3, 2.6, 2.2, ...new Array(20).fill(-2)]);
  assert.equal(isOutOfDistribution(p), false);
});

// ── heatmap description ──
const grid = (peakRow, peakCol, size = 7) => Array.from({ length: size * size }, (_, i) => (Math.floor(i / size) === peakRow && i % size === peakCol ? 1 : 0.1));
test('heatmap peak in the centre', () => assert.match(describeCam(grid(3, 3), 7)[1].feature, /centre of the photo/));
test('heatmap peak top-left', () => assert.match(describeCam(grid(0, 0), 7)[1].feature, /upper left/));
test('heatmap peak bottom-right', () => assert.match(describeCam(grid(6, 6), 7)[1].feature, /lower right/));
test('coverage counts cells above 0.5', () => {
  const cam = new Array(49).fill(0).map((_, i) => (i < 12 ? 0.9 : 0.2));
  const [c] = describeCam(cam, 7);
  assert.equal(c.weight, 12 / 49);
  assert.equal(c.feature, 'Share of the photo highlighted');
});
test('all-zero heatmap does not crash', () => assert.equal(describeCam(new Array(49).fill(0), 7).length, 2));

// ── channel packing ──
test('rgbToChw reorders interleaved RGB to planar', () => {
  const out = rgbToChw([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], 2);
  assert.deepEqual([...out], [1, 4, 7, 10, 2, 5, 8, 11, 3, 6, 9, 12]);
});

// ── web preprocessing helpers (preprocess.web.ts) ──
test('centre crop: landscape 4032x3024 matches native rounding', () => assert.deepEqual(centerCropRect(4032, 3024), { x: 504, y: 0, side: 3024 }));
test('centre crop: portrait 1080x1921 (odd difference floors)', () => assert.deepEqual(centerCropRect(1080, 1921), { x: 0, y: 420, side: 1080 }));
test('centre crop: square is untouched', () => assert.deepEqual(centerCropRect(224, 224), { x: 0, y: 0, side: 224 }));
test('rgbaToRgb drops alpha and keeps channel order', () => {
  assert.deepEqual([...rgbaToRgb([1, 2, 3, 255, 4, 5, 6, 0])], [1, 2, 3, 4, 5, 6]);
});
test('canvas RGBA → CHW equals the native RGB → CHW path', () => {
  const size = 3;
  const rgb = Array.from({ length: size * size * 3 }, (_, i) => (i * 37) % 256);
  const rgba = [];
  for (let i = 0; i < size * size; i++) rgba.push(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2], 255);
  const web = rgbToChw(rgbaToRgb(Uint8ClampedArray.from(rgba)), size);
  assert.deepEqual([...web], [...rgbToChw(rgb, size)]);
  assert.ok(web instanceof Float32Array && web.length === 3 * size * size && Math.max(...web) <= 255 && Math.min(...web) >= 0);
});

// ── face suitability (faceCheck.ts) ──
const faceAt = (cx, cy, size, n = 478) => Array.from({ length: n }, (_, i) => ({ x: cx - size / 2 + (size * (i % 22)) / 21, y: cy - size / 2 + (size * Math.floor(i / 22)) / 21, z: 0 }));
test('face: none found → no_face', () => assert.equal(assessFaces([]).status, 'no_face'));
test('face: two faces → multiple_faces', () => assert.equal(assessFaces([faceAt(0.3, 0.5, 0.3), faceAt(0.7, 0.5, 0.3)]).status, 'multiple_faces'));
test('face: small face → too_small', () => assert.equal(assessFaces([faceAt(0.5, 0.5, MIN_FACE_SHARE - 0.05)]).status, 'too_small'));
test('face: cut off at the edge → partial', () => assert.equal(assessFaces([faceAt(0.1, 0.5, 0.5)]).status, 'partial'));
test('face: one centred face → ok with landmarks and box', () => {
  const r = assessFaces([faceAt(0.5, 0.5, 0.6)]);
  assert.equal(r.status, 'ok');
  assert.equal(r.landmarks.length, 478);
  assert.ok(Math.abs(r.box.width - 0.6) < 1e-9 && Math.abs(r.box.x - 0.2) < 1e-9);
});
test('face: stored summary drops the landmark array', () => {
  const sum = faceSummary(assessFaces([faceAt(0.5, 0.5, 0.6)]));
  assert.equal('landmarks' in sum, false);
  assert.equal(sum.landmarkCount, 478);
});
test('face: every rejection carries a reason', () => {
  for (const f of [[], [faceAt(0.3, 0.5, 0.3), faceAt(0.7, 0.5, 0.3)], [faceAt(0.5, 0.5, 0.1)], [faceAt(0.05, 0.5, 0.5)]]) assert.ok(assessFaces(f).reason);
});

// ── facial regions (faceRegions.ts) ──
test('fillPolygon fills pixel centres inside a square exactly', () => {
  const m = new Uint8Array(100);
  fillPolygon(m, 10, 10, [{ x: 2, y: 2 }, { x: 6, y: 2 }, { x: 6, y: 6 }, { x: 2, y: 6 }], 1);
  assert.equal(m.reduce((a, b) => a + b, 0), 16);
  assert.equal(m[2 * 10 + 2], 1);
  assert.equal(m[6 * 10 + 6], 0);
});
test('regions: incomplete landmark set is rejected', () => assert.throws(() => regionMask([{ x: 0.5, y: 0.5, z: 0 }], 'nose', 10, 10), /478-point/));
// Real landmarks: MediaPipe Face Landmarker on tools/fixtures/face/portrait_face.jpg (public-domain portrait, MediaPipe test asset)
const lmFile = join(root, 'tools/fixtures/face/portrait_face.landmarks.json');
if (existsSync(lmFile)) {
  const lm = JSON.parse(readFileSync(lmFile, 'utf8')).map(([x, y, z]) => ({ x, y, z }));
  const W = 400, H = 400;
  const masks = Object.fromEntries(faceRegionMasks(lm, W, H).map((r) => [r.id, r]));
  const poly = (idx) => idx.map((i) => ({ x: lm[i].x * W, y: lm[i].y * H }));
  const area = (idx) => { const m = new Uint8Array(W * H); fillPolygon(m, W, H, poly(idx), 1); return m; };
  const cy = (r) => r.box.y + r.box.height / 2, cx = (r) => r.box.x + r.box.width / 2;
  test('regions: all seven are non-empty on a real face', () => {
    for (const r of Object.values(masks)) assert.ok(r.pixels > 200, `${r.id} has ${r.pixels} px`);
    assert.equal(Object.keys(masks).length, 7);
  });
  test('regions: no pixel belongs to two regions', () => {
    const count = new Uint8Array(W * H);
    for (const r of Object.values(masks)) for (let i = 0; i < r.mask.length; i++) count[i] += r.mask[i];
    assert.equal(count.reduce((m, v) => Math.max(m, v), 0), 1);
  });
  test('regions: nothing outside the face oval (background)', () => {
    const oval = area(FACE_OVAL);
    for (const r of Object.values(masks)) for (let i = 0; i < r.mask.length; i++) if (r.mask[i]) assert.equal(oval[i], 1, `${r.id} leaks outside the face`);
  });
  test('regions: eyes, eyebrows and lips are excluded', () => {
    for (const [name, idx] of Object.entries(EXCLUDED_POLYGONS)) {
      const ex = area(idx);
      for (const r of Object.values(masks)) for (let i = 0; i < r.mask.length; i++) if (r.mask[i]) assert.equal(ex[i], 0, `${r.id} covers ${name}`);
    }
  });
  test('regions: anatomical layout (forehead > under-eye > cheeks/nose > chin, sides correct)', () => {
    const { forehead, rightUnderEye, leftUnderEye, rightCheek, leftCheek, nose, chin } = masks;
    assert.ok(cy(forehead) < cy(rightUnderEye) && cy(forehead) < cy(leftUnderEye));
    assert.ok(cy(rightUnderEye) < cy(rightCheek) && cy(leftUnderEye) < cy(leftCheek));
    assert.ok(cy(nose) < cy(chin) && cy(rightCheek) < cy(chin));
    assert.ok(cx(rightCheek) < cx(nose) && cx(nose) < cx(leftCheek), "subject's right is on the image left");
    assert.ok(cx(rightUnderEye) < cx(leftUnderEye));
    const lipsBottom = Math.max(...poly(EXCLUDED_POLYGONS.lips).map((p) => p.y));
    // the chin wraps up beside the mouth corners, so compare its centre, not its top edge
    assert.ok(cy(chin) > lipsBottom, 'chin lies below the lips');
  });
  test('regions: masks scale with image size', () => {
    const small = regionMask(lm, 'forehead', 200, 200).pixels, big = masks.forehead.pixels;
    assert.ok(Math.abs(big / small - 4) < 0.25, `ratio ${big / small}`);
  });
}

// ── wrinkles / fine lines (lines.ts): synthetic skin with known content ──
{
  const S = 300; // face width = reference, so scales are nominal
  let seed = 7;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const skin = (base = 160, noise = 6) => Float32Array.from({ length: S * S }, () => base + (rnd() - 0.5) * 2 * noise);
  const region = (() => { const mask = new Uint8Array(S * S); for (let y = 60; y < 240; y++) for (let x = 60; x < 240; x++) mask[y * S + x] = 1; return [{ id: 'forehead', width: S, height: S, mask, pixels: 180 * 180, box: { x: 60, y: 60, width: 180, height: 180 } }]; })();
  const run = (g, kind, fw = S) => analyzeLines(prepare(g, S, S, fw), region, kind, fw)[0];
  const withLines = (g, every, thick, depth) => { for (let y = 0; y < S; y++) if (y % every < thick) for (let x = 0; x < S; x++) g[y * S + x] -= depth; return g; };
  test('lines: plain skin texture → measured, few (both scales)', () => {
    for (const kind of ['wrinkles', 'fineLines']) { const r = run(skin(), kind); assert.equal(r.status, 'measured'); assert.equal(r.level, 'few', kind); }
  });
  test('lines: dark horizontal creases → more than plain skin', () => {
    const r = run(withLines(skin(), 12, 3, 25), 'wrinkles');
    assert.equal(r.status, 'measured'); assert.notEqual(r.level, 'few');
    assert.ok(r.index > run(skin(), 'wrinkles').index * 3);
  });
  test('lines: thin fine lines are seen at the fine scale', () => { const r = run(withLines(skin(), 12, 1, 18), 'fineLines'); assert.equal(r.status, 'measured'); assert.notEqual(r.level, 'few'); });
  test('lines: round pores/spots are not counted as lines', () => {
    const g = skin();
    for (let cy = 64; cy < 240; cy += 10) for (let cx = 64; cx < 240; cx += 10) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) g[(cy + dy) * S + cx + dx] -= 25;
    assert.equal(run(g, 'fineLines').level, 'few');
  });
  test('lines: a gradual lighting gradient does not create lines', () => {
    const g = skin(); for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) g[y * S + x] *= 0.75 + 0.4 * (x / S);
    const r = run(g, 'wrinkles'); assert.equal(r.status, 'measured'); assert.equal(r.level, 'few');
  });
  test('lines: a hard shadow across the region → not measured', () => {
    const g = skin(); for (let y = 0; y < S; y++) for (let x = 150; x < S; x++) g[y * S + x] *= 0.45;
    const r = run(g, 'wrinkles'); assert.equal(r.status, 'not_measured'); assert.match(r.reason, /lighting|shadow/i);
  });
  test('lines: too dark → not measured', () => assert.match(run(skin(30, 3), 'wrinkles').reason ?? '', /dark/i));
  test('lines: overexposed → not measured', () => assert.match(run(skin(250, 3), 'wrinkles').reason ?? '', /overexposed/i));
  test('lines: blurred / featureless → not measured', () => assert.match(run(skin(160, 0), 'wrinkles').reason ?? '', /blurry/i));
  test('lines: face too small for fine lines → not measured, wrinkles still measured', () => {
    assert.equal(run(skin(), 'fineLines', 200).status, 'not_measured');
    assert.equal(run(skin(), 'wrinkles', 200).status, 'measured');
  });
  test('lines: overall level is the most pronounced measured region, null if none', () => {
    assert.equal(overallLevel([{ status: 'measured', level: 'few' }, { status: 'measured', level: 'some' }, { status: 'not_measured', reason: 'x' }]), 'some');
    assert.equal(overallLevel([{ status: 'not_measured', reason: 'x' }]), null);
  });
}
// ── dark spots / pigmentation (spots.ts): synthetic skin with known content ──
{
  const S = 300;
  let seed = 11;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const skin = (base = 160, noise = 6) => Float32Array.from({ length: S * S }, () => base + (rnd() - 0.5) * 2 * noise);
  const region = (() => { const mask = new Uint8Array(S * S); for (let y = 60; y < 240; y++) for (let x = 60; x < 240; x++) mask[y * S + x] = 1; return [{ id: 'forehead', width: S, height: S, mask, pixels: 180 * 180, box: { x: 60, y: 60, width: 180, height: 180 } }]; })();
  const spots = (g, gap, radius, rel) => { for (let cy = 70; cy < 232; cy += gap) for (let cx = 70; cx < 232; cx += gap) for (let dy = -radius; dy <= radius; dy++) for (let dx = -radius; dx <= radius; dx++) if (dx * dx + dy * dy <= radius * radius) g[(cy + dy) * S + cx + dx] *= 1 - rel; return g; };
  const run = (g, fw = S) => analyzeSpots(prepare(g, S, S, fw), region, fw)[0];
  test('spots: plain skin → measured, few', () => { const r = run(skin()); assert.equal(r.status, 'measured'); assert.equal(r.level, 'few'); });
  test('spots: round darker spots → detected', () => { const r = run(spots(skin(), 30, 4, 0.2)); assert.equal(r.status, 'measured'); assert.notEqual(r.level, 'few'); });
  test('spots: same spots on darker skin tone → same level (tone-independent)', () => {
    assert.equal(run(spots(skin(90, 4), 30, 4, 0.2)).level, run(spots(skin(), 30, 4, 0.2)).level);
    assert.equal(run(skin(90, 4)).level, 'few');
  });
  test('spots: pores (1-px dots) are not spots', () => assert.equal(run(spots(skin(), 8, 0, 0.25)).level, 'few'));
  test('spots: long thin lines (wrinkles/hairs) are not spots', () => {
    const g = skin(); for (let y = 70; y < 232; y += 14) for (let x = 60; x < 240; x++) { g[y * S + x] *= 0.75; g[(y + 1) * S + x] *= 0.75; }
    assert.equal(run(g).level, 'few');
  });
  test('spots: gradual lighting gradient → few', () => { const g = skin(); for (let i = 0; i < g.length; i++) g[i] *= 0.75 + 0.4 * ((i % S) / S); assert.equal(run(g).level, 'few'); });
  test('spots: hard shadow → not measured', () => { const g = skin(); for (let y = 0; y < S; y++) for (let x = 150; x < S; x++) g[y * S + x] *= 0.45; assert.equal(run(g).status, 'not_measured'); });
  test('spots: too dark / overexposed → not measured', () => { assert.equal(run(skin(30, 3)).status, 'not_measured'); assert.equal(run(skin(250, 3)).status, 'not_measured'); });
  test('spots: face too small → not measured', () => assert.match(run(skin(), 120).reason ?? '', /too small/));
}

// ── pores / texture (texture.ts): synthetic skin with known content ──
{
  const S = 300;
  let seed = 23;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const skin = (base = 160, noise = 1.5) => Float32Array.from({ length: S * S }, () => base + gauss() * noise);
  const region = (() => { const mask = new Uint8Array(S * S); for (let y = 60; y < 240; y++) for (let x = 60; x < 240; x++) mask[y * S + x] = 1; return [{ id: 'nose', width: S, height: S, mask, pixels: 180 * 180, box: { x: 60, y: 60, width: 180, height: 180 } }]; })();
  const pores = (g, gap, rel) => { for (let cy = 64; cy < 236; cy += gap) for (let cx = 64; cx < 236; cx += gap) { g[cy * S + cx] *= 1 - rel; for (const d of [1, -1, S, -S]) g[cy * S + cx + d] *= 1 - rel / 2; } return g; };
  const bumpy = (g, amp) => { const t = Float32Array.from({ length: S * S }, () => gauss()); for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) { const i = y * S + x; g[i] += amp * (t[i] + t[i - 1] + t[i + 1] + t[i - S] + t[i + S]) / 2.2; } return g; };
  const run = (g, kind, fw = S) => analyzeTexture(prepare(g, S, S, fw), region, kind, fw)[0];
  test('pores: smooth skin → measured, few', () => { const r = run(skin(), 'pores'); assert.equal(r.status, 'measured'); assert.equal(r.level, 'few'); });
  test('pores: dense small dark dots → more pores', () => { const r = run(pores(skin(), 6, 0.12), 'pores'); assert.equal(r.status, 'measured'); assert.equal(r.level, 'many'); });
  test('pores: sparse dots → fewer than dense dots', () => assert.ok(run(pores(skin(), 18, 0.12), 'pores').index < run(pores(skin(), 6, 0.12), 'pores').index));
  test('pores: line-like strokes are not pores', () => {
    const g = skin(); for (let y = 66; y < 236; y += 9) for (let x = 60; x < 240; x++) g[y * S + x] *= 0.9;
    assert.equal(run(g, 'pores').level, 'few');
  });
  test('pores: same pores on darker skin tone → same level', () => assert.equal(run(pores(skin(90, 1), 6, 0.12), 'pores').level, run(pores(skin(), 6, 0.12), 'pores').level));
  test('texture: smooth → few; bumpy → more', () => {
    assert.equal(run(skin(), 'texture').level, 'few');
    assert.notEqual(run(bumpy(skin(), 5), 'texture').level, 'few');
  });
  test('texture: gradual lighting gradient → still few', () => { const g = skin(); for (let i = 0; i < g.length; i++) g[i] *= 0.75 + 0.4 * ((i % S) / S); assert.equal(run(g, 'texture').level, 'few'); });
  test('pores/texture: heavy noise → not measured (not reported as pores)', () => {
    for (const kind of ['pores', 'texture']) assert.match(run(skin(160, 9), kind).reason ?? '', /noise/i, kind);
  });
  test('pores/texture: dense stubble (short dark strokes) → not measured', () => {
    const g = skin();
    for (let k = 0; k < 2200; k++) { const x = 62 + Math.floor(rnd() * 170), y = 62 + Math.floor(rnd() * 170); for (let d = 0; d < 6; d++) g[(y + d) * S + x] *= 0.75; }
    assert.match(run(g, 'pores').reason ?? '', /hair|stubble/i);
  });
  test('pores: face too small → not measured', () => assert.match(run(skin(), 'pores', 200).reason ?? '', /too small/));
  test('pores/texture: hard shadow → not measured', () => { const g = skin(); for (let y = 0; y < S; y++) for (let x = 150; x < S; x++) g[y * S + x] *= 0.45; assert.equal(run(g, 'texture').status, 'not_measured'); });
}

// ── developer flag: pigmentation hidden from normal reports ──
test('flag: pigmentation indicator is off by default', () => assert.equal(SHOW_EXPERIMENTAL_PIGMENTATION, false));
test('flag: stored pigmentation findings are hidden, other metrics untouched', () => {
  const shown = visibleCosmetic([
    { id: 'pigmentation', label: 'Pigmentation', status: 'indicator', level: 'many', regions: [], method: 'x' },
    { id: 'wrinkles', label: 'Wrinkles', status: 'indicator', level: 'some', regions: [], method: 'x' },
  ]);
  assert.equal(shown[0].status, 'not_measured');
  assert.match(shown[0].reason, /not reliable/);
  assert.equal(shown[1].status, 'indicator');
});

// real photo: portrait_face.jpg (face ≈ 190 px wide, so fine lines must be "not measured")
if (existsSync(lmFile)) {
  const img = jpeg.decode(readFileSync(join(root, 'tools/fixtures/face/portrait_face.jpg')), { useTArray: true, formatAsRGBA: false });
  const gray = new Float32Array(img.width * img.height);
  for (let i = 0; i < gray.length; i++) gray[i] = 0.299 * img.data[i * 3] + 0.587 * img.data[i * 3 + 1] + 0.114 * img.data[i * 3 + 2];
  const lm = JSON.parse(readFileSync(lmFile, 'utf8')).map(([x, y, z]) => ({ x, y, z }));
  const masks = faceRegionMasks(lm, img.width, img.height).filter((m) => ['forehead', 'rightUnderEye', 'leftUnderEye', 'rightCheek', 'leftCheek'].includes(m.id));
  const xs = lm.map((p) => p.x * img.width), fw = Math.max(...xs) - Math.min(...xs);
  const prep = prepare(gray, img.width, img.height, fw);
  const wr = analyzeLines(prep, masks, 'wrinkles', fw), fl = analyzeLines(prep, masks, 'fineLines', fw);
  console.log(`       portrait face width ${fw.toFixed(0)} px; wrinkles: ${wr.map((r) => `${r.region}=${r.level ?? 'n/m (' + r.reason + ')'}`).join(', ')}`);
  const sp = analyzeSpots(prep, faceRegionMasks(lm, img.width, img.height).filter((m) => ['forehead', 'rightCheek', 'leftCheek', 'nose', 'chin'].includes(m.id)), fw);
  console.log(`       portrait pigmentation: ${sp.map((r) => `${r.region}=${r.level ?? 'n/m (' + r.reason + ')'}`).join(', ')}`);
  test('spots (real photo): every region gives a level or a reason', () => assert.ok(sp.length === 5 && sp.every((r) => (r.status === 'measured' ? ['few', 'some', 'many'].includes(r.level) : r.reason))));
  const tx = faceRegionMasks(lm, img.width, img.height).filter((m) => ['forehead', 'rightCheek', 'leftCheek', 'nose'].includes(m.id));
  const po = analyzeTexture(prep, tx, 'pores', fw), te = analyzeTexture(prep, tx, 'texture', fw);
  console.log(`       portrait pores: ${po.map((r) => `${r.region}=${r.level ?? 'n/m (' + r.reason + ')'}`).join(', ')}`);
  console.log(`       portrait texture: ${te.map((r) => `${r.region}=${r.level ?? 'n/m (' + r.reason + ')'}`).join(', ')}`);
  test('pores (real photo): not measured at this resolution (face < 250 px)', () => assert.ok(po.every((r) => r.status === 'not_measured')));
  test('texture (real photo): every region gives a level or a reason', () => assert.ok(te.every((r) => (r.status === 'measured' ? ['few', 'some', 'many'].includes(r.level) : r.reason))));
  test('lines (real photo): fine lines not measured at this resolution', () => assert.ok(fl.every((r) => r.status === 'not_measured')));
  test('lines (real photo): every region gives a level or a reason', () => assert.ok(wr.every((r) => (r.status === 'measured' ? ['few', 'some', 'many'].includes(r.level) : r.reason))));
}

// ── real JPEG fixtures (optional) ──
const dir = process.argv[2];
if (dir && existsSync(`${dir}/sharp.jpg`)) {
  const loadFix = (name) => {
    const img = jpeg.decode(readFileSync(`${dir}/${name}.jpg`), { useTArray: true, formatAsRGBA: false });
    return { img, ref: readFileSync(`${dir}/${name}.rgb`), chw: rgbToChw(img.data, img.width) };
  };
  for (const name of ['sharp', 'blurry', 'dark', 'bright']) {
    test(`jpeg-js decode matches PIL (${name})`, () => {
      const { img, ref } = loadFix(name);
      assert.equal(img.width, 224);
      let sum = 0, max = 0;
      for (let i = 0; i < ref.length; i++) {
        const d = Math.abs(img.data[i] - ref[i]);
        sum += d;
        max = Math.max(max, d);
      }
      console.log(`       mean |diff| ${(sum / ref.length).toFixed(3)}, max ${max}`);
      assert.ok(sum / ref.length < 1.0, 'decoders disagree');
    });
  }
  const metrics = Object.fromEntries(['sharp', 'blurry', 'dark', 'bright'].map((n) => [n, qualityMetrics(loadFix(n).chw, 224)]));
  console.log('       quality metrics:', Object.entries(metrics).map(([n, m]) => `${n}: mean ${m.mean.toFixed(0)}, sharp ${m.sharpness.toFixed(0)}`).join(' | '));
  test('quality: sharp photo is Good', () => assert.equal(estimateQuality(loadFix('sharp').chw, 224), 'Good'));
  test('quality: blurry photo is not Good', () => assert.notEqual(estimateQuality(loadFix('blurry').chw, 224), 'Good'));
  test('quality: dark photo is Poor', () => assert.equal(estimateQuality(loadFix('dark').chw, 224), 'Poor'));
  test('quality: overexposed photo is not Good', () => assert.notEqual(estimateQuality(loadFix('bright').chw, 224), 'Good'));
  // hand the JS-decoded tensors to the Python parity check
  for (const n of ['sharp', 'blurry']) writeFileSync(`${dir}/${n}.js.f32`, Buffer.from(loadFix(n).chw.buffer));
}

// ── classifier head + Grad-CAM vs PyTorch (fixtures from tools/skinnet.py apply_head) ──
const headDir = process.argv[3];
if (headDir && existsSync(`${headDir}/head.json`)) {
  const head = decodeHead(JSON.parse(readFileSync(`${headDir}/head.json`, 'utf8')));
  const raw = readFileSync(`${headDir}/feat.f32`);
  const feat = new Float32Array(raw.buffer, raw.byteOffset, raw.length / 4);
  const want = JSON.parse(readFileSync(`${headDir}/expected.json`, 'utf8'));
  const got = applyHead(feat, head, 49);
  test('head: logits match PyTorch', () => {
    const d = Math.max(...want.logits.map((v, i) => Math.abs(v - got.logits[i])));
    console.log(`       max |logit diff| ${d.toExponential(2)}`);
    assert.ok(d < 1e-4);
  });
  test('head: top class matches PyTorch', () => assert.equal(got.top, want.top));
  test('head: normalised Grad-CAM matches PyTorch', () => {
    const d = Math.max(...want.cam.map((v, i) => Math.abs(v - got.cam[i])));
    console.log(`       max |cam diff| ${d.toExponential(2)}`);
    assert.ok(d < 1e-4);
    assert.ok(Math.min(...got.cam) >= 0 && Math.max(...got.cam) <= 1.000001);
  });
  test('head: wrong feature size is rejected', () => assert.throws(() => applyHead(new Float32Array(10), head, 49), /expected/));
  test('head: corrupt head file is rejected', () => assert.throws(() => decodeHead({ ...JSON.parse(readFileSync(`${headDir}/head.json`, 'utf8')), classes: 5 }), /does not match/));
  const rawHead = JSON.parse(readFileSync(`${headDir}/head.json`, 'utf8'));
  if (rawHead.norm) {
    test('head: LayerNorm is decoded (not silently skipped)', () => assert.ok(head.norm && head.norm.weight.length === head.channels));
    test('head: unsupported normalisation is rejected', () => assert.throws(() => decodeHead({ ...rawHead, norm: { ...rawHead.norm, type: 'batchnorm' } }), /Unsupported/));
  }
}

console.log(`\n${passed} checks passed${process.exitCode ? ', SOME FAILED' : ''}`);
