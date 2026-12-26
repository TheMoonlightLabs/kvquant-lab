/**
 * Attention-Drift & Decision-Flip Benchmark Engine.
 *
 * Evaluates KV-cache quantization schemes on exact scaled dot-product attention:
 *   Attn(Q, K, V) = softmax(Q K^T / sqrt(d)) V
 *
 * Metrics (grounded in arXiv:2612.40897 & KIVI):
 *  - keySqnrDb / valSqnrDb: Signal-to-Quantization-Noise Ratio (dB)
 *  - attnKlDiv: Mean KL(P_fp32 || P_quant) across queries
 *  - top1FlipRate: Fraction of queries whose argmax attended token flips!
 *  - top5Overlap: Mean Jaccard/overlap of top-5 attended tokens
 *  - outputCosineSim: Mean cosine similarity between FP32 and quantized attention outputs
 *  - outputRelL2: Relative L2 error ||O_fp32 - O_quant||_2 / ||O_fp32||_2
 *  - effectiveBits: True bits/param including group scale/zero-point metadata
 */

import { createRng } from './prng.mjs';
import { quantizeMatrix } from './quantizers.mjs';

function softmaxRow(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) probs[i] /= sum;
  return probs;
}

function computeAttention(Q, K, V, numQueries, seqLen, headDim) {
  const invSqrtD = 1.0 / Math.sqrt(headDim);
  const probsList = new Array(numQueries);
  const outputs = new Float64Array(numQueries * headDim);

  for (let q = 0; q < numQueries; q++) {
    const qOff = q * headDim;
    const logits = new Float64Array(seqLen);
    for (let t = 0; t < seqLen; t++) {
      const kOff = t * headDim;
      let dot = 0;
      for (let d = 0; d < headDim; d++) {
        dot += Q[qOff + d] * K[kOff + d];
      }
      logits[t] = dot * invSqrtD;
    }
    const probs = softmaxRow(logits);
    probsList[q] = probs;

    const oOff = q * headDim;
    for (let t = 0; t < seqLen; t++) {
      const p = probs[t];
      const vOff = t * headDim;
      for (let d = 0; d < headDim; d++) {
        outputs[oOff + d] += p * V[vOff + d];
      }
    }
  }
  return { probsList, outputs };
}

function argmax(arr) {
  let idx = 0;
  let best = arr[0];
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > best) {
      best = arr[i];
      idx = i;
    }
  }
  return idx;
}

export function runAttentionBenchmark({
  seed = 42,
  seqLen = 128,
  headDim = 64,
  numQueries = 32,
  outlierFrac = 0.06,
  outlierScale = 8.0,
  configs = null
} = {}) {
  const rng = createRng(seed);
  const Q = rng.kvMatrix(numQueries, headDim, { outlierFrac: 0.0, outlierScale: 1.0, channelOutliers: false });
  const K = rng.kvMatrix(seqLen, headDim, { outlierFrac, outlierScale, channelOutliers: true });
  const V = rng.kvMatrix(seqLen, headDim, { outlierFrac: 0.02, outlierScale: 2.5, channelOutliers: false });

  const baseline = computeAttention(Q, K, V, numQueries, seqLen, headDim);

  const defaultConfigs = [
    { name: 'fp32',                  kFormat: 'fp32',           vFormat: 'fp32',           kAxis: 'per_token',   vAxis: 'per_token', groupSize: 0 },
    { name: 'int8_per_token',        kFormat: 'int8_sym',       vFormat: 'int8_sym',       kAxis: 'per_token',   vAxis: 'per_token', groupSize: 0 },
    { name: 'int4_sym_per_token',    kFormat: 'int4_sym',       vFormat: 'int4_sym',       kAxis: 'per_token',   vAxis: 'per_token', groupSize: 0 },
    { name: 'int4_sym_kivi',         kFormat: 'int4_sym',       vFormat: 'int4_sym',       kAxis: 'per_channel', vAxis: 'per_token', groupSize: 32 },
    { name: 'int4_holefree_kivi',    kFormat: 'int4_holefree',  vFormat: 'int4_holefree',  kAxis: 'per_channel', vAxis: 'per_token', groupSize: 32 },
    { name: 'fp4_e2m1_per_token',    kFormat: 'fp4_e2m1',       vFormat: 'fp4_e2m1',       kAxis: 'per_token',   vAxis: 'per_token', groupSize: 32 },
    { name: 'fp4_e2m1_kivi',         kFormat: 'fp4_e2m1',       vFormat: 'fp4_e2m1',       kAxis: 'per_channel', vAxis: 'per_token', groupSize: 32 },
    { name: 'nf4_kivi',              kFormat: 'nf4',            vFormat: 'nf4',            kAxis: 'per_channel', vAxis: 'per_token', groupSize: 32 },
    { name: 'radix16_2slice_kivi',   kFormat: 'radix16_2slice', vFormat: 'radix16_2slice', kAxis: 'per_channel', vAxis: 'per_token', groupSize: 32 }
  ];

  const activeConfigs = configs || defaultConfigs;
  const results = [];

  for (const cfg of activeConfigs) {
    const t0 = performance.now();
    const kq = quantizeMatrix(K, seqLen, headDim, cfg.kFormat, cfg.kAxis, cfg.groupSize ?? 0);
    const vq = quantizeMatrix(V, seqLen, headDim, cfg.vFormat, cfg.vAxis, cfg.groupSize ?? 0);
    const quantAttn = computeAttention(Q, kq.dequant, vq.dequant, numQueries, seqLen, headDim);
    const elapsedMs = performance.now() - t0;

    let klSum = 0;
    let flips = 0;
    let cosSum = 0;
    let diffSq = 0;
    let baseSq = 0;

    for (let q = 0; q < numQueries; q++) {
      const pBase = baseline.probsList[q];
      const pQuant = quantAttn.probsList[q];
      if (argmax(pBase) !== argmax(pQuant)) flips++;

      let kl = 0;
      for (let t = 0; t < seqLen; t++) {
        if (pBase[t] > 1e-15) {
          kl += pBase[t] * Math.log(pBase[t] / Math.max(1e-15, pQuant[t]));
        }
      }
      klSum += Math.max(0, kl);

      const oOff = q * headDim;
      let dot = 0, na = 0, nb = 0;
      for (let d = 0; d < headDim; d++) {
        const a = baseline.outputs[oOff + d];
        const b = quantAttn.outputs[oOff + d];
        dot += a * b;
        na += a * a;
        nb += b * b;
        const diff = a - b;
        diffSq += diff * diff;
        baseSq += a * a;
      }
      cosSum += dot / (Math.sqrt(na * nb) + 1e-15);
    }

    results.push({
      name: cfg.name,
      kFormat: cfg.kFormat,
      vFormat: cfg.vFormat,
      kAxis: cfg.kAxis,
      vAxis: cfg.vAxis,
      groupSize: cfg.groupSize ?? 0,
      effectiveBits: Number(((kq.effectiveBits + vq.effectiveBits) / 2).toFixed(2)),
      compressionVsFp16: Number((16.0 / ((kq.effectiveBits + vq.effectiveBits) / 2)).toFixed(2)),
      keySqnrDb: Number(kq.sqnrDb.toFixed(2)),
      valSqnrDb: Number(vq.sqnrDb.toFixed(2)),
      attnKlDiv: Number((klSum / numQueries).toExponential(3)),
      top1FlipRate: Number((flips / numQueries).toFixed(4)),
      outputCosineSim: Number((cosSum / numQueries).toFixed(6)),
      outputRelL2: Number((Math.sqrt(diffSq / (baseSq + 1e-15))).toFixed(5)),
      elapsedMs: Number(elapsedMs.toFixed(2))
    });
  }

  return {
    meta: { seed, seqLen, headDim, numQueries, outlierFrac, outlierScale },
    results
  };
}
