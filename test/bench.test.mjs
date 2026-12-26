import test from 'node:test';
import assert from 'node:assert/strict';
import { createRng, quantizeSlice, quantizeMatrix, runAttentionBenchmark, modelRoofline } from '../src/index.mjs';

test('deterministic PRNG produces bit-exact sequences', () => {
  const a = createRng(1337);
  const b = createRng(1337);
  for (let i = 0; i < 50; i++) {
    assert.equal(a.next(), b.next());
  }
});

test('radix16_2slice achieves significantly higher SQNR than 1-slice int4_sym', () => {
  const rng = createRng(42);
  const vals = new Float64Array(256);
  for (let i = 0; i < vals.length; i++) vals[i] = rng.gaussian();

  const q4 = quantizeSlice(vals, 'int4_sym');
  const q2s = quantizeSlice(vals, 'radix16_2slice');
  assert.ok(q2s.sqnrDb > q4.sqnrDb + 15.0, `Expected 2-slice SQNR (${q2s.sqnrDb}) > int4_sym (${q4.sqnrDb}) + 15 dB`);
});

test('KIVI per-channel Key quantization beats per-token under channel outliers', () => {
  const rng = createRng(99);
  const K = rng.kvMatrix(128, 64, { outlierFrac: 0.08, outlierScale: 10.0, channelOutliers: true });
  const perToken = quantizeMatrix(K, 128, 64, 'int4_sym', 'per_token', 0);
  const perChannel = quantizeMatrix(K, 128, 64, 'int4_sym', 'per_channel', 32);
  assert.ok(perChannel.sqnrDb > perToken.sqnrDb + 5.0, `Expected per-channel (${perChannel.sqnrDb} dB) > per-token (${perToken.sqnrDb} dB) + 5 dB`);
});

test('attention benchmark runs all 9 presets with zero NaN and fp32 exact baseline', () => {
  const res = runAttentionBenchmark({ seed: 42, seqLen: 64, headDim: 32, numQueries: 16 });
  assert.equal(res.results.length, 9);
  const fp32 = res.results.find(r => r.name === 'fp32');
  assert.equal(fp32.top1FlipRate, 0);
  assert.equal(fp32.outputRelL2, 0);
  for (const r of res.results) {
    assert.ok(Number.isFinite(r.keySqnrDb));
    assert.ok(Number.isFinite(r.outputCosineSim));
    assert.ok(r.effectiveBits > 0);
  }
});

test('roofline model computes positive VRAM savings for 4-bit KV cache', () => {
  const r = modelRoofline({ modelKey: 'llama3-8b', gpuKey: 'h100-sxm', contextLen: 32768, batchSize: 16, effectiveBits: 4.5 });
  assert.ok(r.vramSavedGiB > 0);
  assert.ok(r.maxBatchSize > 0);
  assert.ok(r.aggregateTokPerSec > 0);
});
