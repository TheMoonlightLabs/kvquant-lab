/**
 * KVQuant-Lab Cloudflare Worker API
 *
 * Self-contained ES module embedding the exact deterministic Mulberry32 PRNG,
 * low-bit quantizers, scaled dot-product attention benchmark, and analytical
 * LLM decode roofline model from src/*.mjs.
 *
 * Endpoints:
 *   GET /
 *   GET /health
 *   GET /api/bench?seed=42&seq=128&dim=64&queries=32&outlierScale=8
 *   GET /api/roofline?model=llama3-8b&gpu=h100-sxm&ctx=32768&batch=16&bits=4.5
 */

// ---------------------------------------------------------------------------
// Deterministic PRNG (src/prng.mjs)
// ---------------------------------------------------------------------------

function createRng(seed = 42) {
  let state = (seed >>> 0) || 1;
  return {
    next() {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    },
    gaussian() {
      const u1 = Math.max(1e-12, this.next());
      const u2 = this.next();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    },
    kvMatrix(seqLen, headDim, { outlierFrac = 0.06, outlierScale = 8.0, channelOutliers = true } = {}) {
      const data = new Float64Array(seqLen * headDim);
      const colScales = new Float64Array(headDim);
      for (let d = 0; d < headDim; d++) {
        colScales[d] = (channelOutliers && this.next() < outlierFrac) ? outlierScale : 1.0;
      }
      for (let t = 0; t < seqLen; t++) {
        const rowOffset = t * headDim;
        for (let d = 0; d < headDim; d++) {
          data[rowOffset + d] = this.gaussian() * colScales[d];
        }
      }
      return data;
    }
  };
}

// ---------------------------------------------------------------------------
// Low-bit Quantizers (src/quantizers.mjs)
// ---------------------------------------------------------------------------

const FP4_E2M1_LEVELS = new Float64Array([
  -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
   0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
]);

const NF4_LEVELS = new Float64Array([
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
   0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
   0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
]);

const FORMAT_META = {
  fp32:           { bits: 32.0, label: 'FP32 Baseline',             family: 'float' },
  int8_sym:       { bits: 8.0,  label: 'INT8 Symmetric',            family: 'int' },
  int4_sym:       { bits: 4.0,  label: 'INT4 Symmetric ([-7,7])',   family: 'int' },
  int4_holefree:  { bits: 4.0,  label: 'INT4 Hole-Free ([-8,7])',   family: 'int' },
  fp4_e2m1:       { bits: 4.0,  label: 'FP4 E2M1 (MXFP4)',          family: 'float' },
  nf4:            { bits: 4.0,  label: 'NF4 (NormalFloat4)',        family: 'quantile' },
  radix16_2slice: { bits: 8.0,  label: 'Radix-16 2-Slice INT4',     family: 'bitplane' }
};

function nearestLevel(val, levels) {
  let best = levels[0];
  let bestDist = Math.abs(val - best);
  for (let i = 1; i < levels.length; i++) {
    const d = Math.abs(val - levels[i]);
    if (d < bestDist) {
      bestDist = d;
      best = levels[i];
    }
  }
  return best;
}

function quantizeSlice(values, format) {
  const n = values.length;
  const out = new Float64Array(n);
  if (format === 'fp32') {
    out.set(values);
    return { dequant: out, sqnrDb: Infinity };
  }

  let absMax = 0;
  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    const av = Math.abs(v);
    if (av > absMax) absMax = av;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
  }

  if (absMax < 1e-15) {
    return { dequant: out, sqnrDb: Infinity };
  }

  if (format === 'int8_sym') {
    const scale = absMax / 127.0;
    for (let i = 0; i < n; i++) {
      const q = Math.max(-127, Math.min(127, Math.round(values[i] / scale)));
      out[i] = q * scale;
    }
  } else if (format === 'int4_sym') {
    const scale = absMax / 7.0;
    for (let i = 0; i < n; i++) {
      const q = Math.max(-7, Math.min(7, Math.round(values[i] / scale)));
      out[i] = q * scale;
    }
  } else if (format === 'int4_holefree') {
    const span = maxVal - minVal;
    if (span < 1e-15) {
      out.fill(minVal);
    } else {
      const scale = span / 15.0;
      for (let i = 0; i < n; i++) {
        const q = Math.max(0, Math.min(15, Math.round((values[i] - minVal) / scale)));
        out[i] = minVal + q * scale;
      }
    }
  } else if (format === 'fp4_e2m1') {
    const scale = absMax / 6.0;
    for (let i = 0; i < n; i++) {
      out[i] = nearestLevel(values[i] / scale, FP4_E2M1_LEVELS) * scale;
    }
  } else if (format === 'nf4') {
    const scale = absMax;
    for (let i = 0; i < n; i++) {
      out[i] = nearestLevel(values[i] / scale, NF4_LEVELS) * scale;
    }
  } else if (format === 'radix16_2slice') {
    const span = maxVal - minVal;
    if (span < 1e-15) {
      out.fill(minVal);
    } else {
      const scale1 = span / 15.0;
      const scale2 = scale1 / 16.0;
      for (let i = 0; i < n; i++) {
        const shifted = values[i] - minVal;
        const q1 = Math.max(0, Math.min(15, Math.floor(shifted / scale1)));
        const rem = shifted - q1 * scale1;
        const q2 = Math.max(0, Math.min(15, Math.round(rem / scale2)));
        out[i] = minVal + q1 * scale1 + q2 * scale2;
      }
    }
  } else {
    throw new Error(`Unknown quantization format: ${format}`);
  }

  let sigPow = 0;
  let errPow = 0;
  for (let i = 0; i < n; i++) {
    sigPow += values[i] * values[i];
    const e = values[i] - out[i];
    errPow += e * e;
  }
  const sqnrDb = errPow < 1e-30 ? 120.0 : 10.0 * Math.log10(sigPow / errPow);
  return { dequant: out, sqnrDb };
}

function quantizeMatrix(matrix, rows, cols, format, axis = 'per_token', groupSize = 0) {
  const out = new Float64Array(rows * cols);
  if (format === 'fp32') {
    out.set(matrix);
    return { dequant: out, sqnrDb: 120.0, effectiveBits: 32.0 };
  }

  const baseBits = FORMAT_META[format]?.bits ?? 4.0;
  let numGroups = 0;

  if (axis === 'per_token') {
    const gSize = groupSize > 0 ? Math.min(groupSize, cols) : cols;
    for (let r = 0; r < rows; r++) {
      const rowOff = r * cols;
      for (let c = 0; c < cols; c += gSize) {
        const len = Math.min(gSize, cols - c);
        const slice = matrix.subarray(rowOff + c, rowOff + c + len);
        const { dequant } = quantizeSlice(slice, format);
        out.set(dequant, rowOff + c);
        numGroups++;
      }
    }
  } else if (axis === 'per_channel') {
    const gSize = groupSize > 0 ? Math.min(groupSize, rows) : rows;
    const buf = new Float64Array(gSize);
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r += gSize) {
        const len = Math.min(gSize, rows - r);
        const slice = len === gSize ? buf : new Float64Array(len);
        for (let i = 0; i < len; i++) slice[i] = matrix[(r + i) * cols + c];
        const { dequant } = quantizeSlice(slice, format);
        for (let i = 0; i < len; i++) out[(r + i) * cols + c] = dequant[i];
        numGroups++;
      }
    }
  } else {
    throw new Error(`Unknown axis: ${axis}`);
  }

  let sigPow = 0;
  let errPow = 0;
  for (let i = 0; i < matrix.length; i++) {
    sigPow += matrix[i] * matrix[i];
    const e = matrix[i] - out[i];
    errPow += e * e;
  }
  const sqnrDb = errPow < 1e-30 ? 120.0 : 10.0 * Math.log10(sigPow / errPow);
  const metaBitsPerGroup = (format === 'int4_holefree' || format === 'radix16_2slice') ? 32 : 16;
  const effectiveBits = baseBits + (numGroups * metaBitsPerGroup) / (rows * cols);
  return { dequant: out, sqnrDb, effectiveBits };
}

// ---------------------------------------------------------------------------
// Attention-Drift & Decision-Flip Benchmark Engine (src/attention_bench.mjs)
// ---------------------------------------------------------------------------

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

function runAttentionBenchmark({
  seed = 42,
  seqLen = 128,
  headDim = 64,
  numQueries = 32,
  outlierFrac = 0.06,
  outlierScale = 8.0,
  configs = null
} = {}) {
  const now = () => (typeof performance !== 'undefined' && typeof performance.now === 'function' ? performance.now() : Date.now());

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
    const t0 = now();
    const kq = quantizeMatrix(K, seqLen, headDim, cfg.kFormat, cfg.kAxis, cfg.groupSize ?? 0);
    const vq = quantizeMatrix(V, seqLen, headDim, cfg.vFormat, cfg.vAxis, cfg.groupSize ?? 0);
    const quantAttn = computeAttention(Q, kq.dequant, vq.dequant, numQueries, seqLen, headDim);
    const elapsedMs = now() - t0;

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

// ---------------------------------------------------------------------------
// Analytical Roofline & KV-Cache Bandwidth Model (src/roofline.mjs)
// ---------------------------------------------------------------------------

const MODEL_PRESETS = {
  'llama3-8b': {
    name: 'Llama-3 8B (GQA 8 KV heads)',
    layers: 32,
    kvHeads: 8,
    headDim: 128,
    paramBytesFp16GiB: 16.0
  },
  'llama3-70b': {
    name: 'Llama-3 70B (GQA 8 KV heads)',
    layers: 80,
    kvHeads: 8,
    headDim: 128,
    paramBytesFp16GiB: 140.0
  },
  'qwen2.5-32b': {
    name: 'Qwen2.5 32B (GQA 8 KV heads)',
    layers: 64,
    kvHeads: 8,
    headDim: 128,
    paramBytesFp16GiB: 65.0
  }
};

const GPU_PRESETS = {
  'h100-sxm':  { name: 'NVIDIA H100 SXM (80GB)',   vramGiB: 80,  bandwidthGBs: 3350 },
  'a100-80gb': { name: 'NVIDIA A100 SXM (80GB)',   vramGiB: 80,  bandwidthGBs: 2039 },
  'rtx-4090':  { name: 'NVIDIA RTX 4090 (24GB)',   vramGiB: 24,  bandwidthGBs: 1008 }
};

function modelRoofline({
  modelKey = 'llama3-8b',
  gpuKey = 'h100-sxm',
  contextLen = 32768,
  batchSize = 16,
  effectiveBits = 4.5
} = {}) {
  const model = Object.prototype.hasOwnProperty.call(MODEL_PRESETS, modelKey)
    ? MODEL_PRESETS[modelKey]
    : MODEL_PRESETS['llama3-8b'];
  const gpu = Object.prototype.hasOwnProperty.call(GPU_PRESETS, gpuKey)
    ? GPU_PRESETS[gpuKey]
    : GPU_PRESETS['h100-sxm'];

  const kvBytesPerToken = 2 * model.layers * model.kvHeads * model.headDim * (effectiveBits / 8);
  const totalKvGiB = (kvBytesPerToken * contextLen * batchSize) / (1024 ** 3);
  const fp16KvGiB = (2 * model.layers * model.kvHeads * model.headDim * 2 * contextLen * batchSize) / (1024 ** 3);

  const availKvGiB = Math.max(0, gpu.vramGiB - model.paramBytesFp16GiB);
  const kvPerSeqGiB = (kvBytesPerToken * contextLen) / (1024 ** 3);
  const maxBatchSize = kvPerSeqGiB > 0 ? Math.floor(availKvGiB / kvPerSeqGiB) : 0;

  const totalReadGB = (model.paramBytesFp16GiB + totalKvGiB) * 1.073741824;
  const decodeMsPerToken = (totalReadGB / gpu.bandwidthGBs) * 1000;
  const tokensPerSec = decodeMsPerToken > 0 ? (batchSize * 1000) / decodeMsPerToken : 0;

  return {
    model: model.name,
    gpu: gpu.name,
    contextLen,
    batchSize,
    effectiveBits,
    totalKvGiB: Number(totalKvGiB.toFixed(3)),
    fp16KvGiB: Number(fp16KvGiB.toFixed(3)),
    vramSavedGiB: Number((fp16KvGiB - totalKvGiB).toFixed(3)),
    maxBatchSize,
    decodeMsPerToken: Number(decodeMsPerToken.toFixed(3)),
    aggregateTokPerSec: Number(tokensPerSec.toFixed(1))
  };
}

// ---------------------------------------------------------------------------
// HTTP Helpers & Cloudflare Worker Fetch Handler
// ---------------------------------------------------------------------------

const SERVICE_NAME = 'kvquant-lab';
const SERVICE_VERSION = '1.2.1';

const CORS_HEADERS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers': 'Content-Type'
};

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      ...CORS_HEADERS,
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store'
    }
  });
}

function parseNumberParam(raw, fallback, min, max, isInt = false) {
  if (raw === null || raw === '') return fallback;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  const val = isInt ? Math.trunc(parsed) : parsed;
  return Math.max(min, Math.min(max, val));
}

export default {
  async fetch(request) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    if (request.method !== 'GET' && request.method !== 'POST') {
      return jsonResponse({ error: 'Method not allowed', allowed: ['GET', 'POST', 'OPTIONS'] }, 405);
    }

    const url = new URL(request.url);
    const pathname = url.pathname.length > 1 && url.pathname.endsWith('/')
      ? url.pathname.slice(0, -1)
      : url.pathname;

    if (pathname === '/health') {
      return jsonResponse({
        status: 'ok',
        service: SERVICE_NAME,
        version: SERVICE_VERSION
      });
    }

    if (pathname === '/openapi.json') {
      return jsonResponse({
        openapi: '3.1.0',
        info: {
          title: 'KVQuant-Lab API',
          version: SERVICE_VERSION,
          description: 'Deterministic KV-cache quantization benchmark, HBM roofline, speculative decoding & side-by-side comparison API.'
        },
        paths: {
          '/health': { get: { summary: 'Health check', responses: { '200': { description: 'OK' } } } },
          '/api/bench': { get: { summary: 'Run 9-scheme deterministic KV-cache quantization benchmark', responses: { '200': { description: 'Benchmark results' } } } },
          '/api/roofline': { get: { summary: 'Analytical HBM roofline & VRAM model', responses: { '200': { description: 'Roofline metrics' } } } },
          '/api/speculative': { get: { summary: 'Speculative decoding speedup & optimal draft length K*', responses: { '200': { description: 'Speedup metrics' } } } },
          '/api/compare': { post: { summary: 'Side-by-side comparison of two quantization schemes', responses: { '200': { description: 'Delta comparison' } } } }
        }
      });
    }

    if (pathname === '/') {
      return jsonResponse({
        service: SERVICE_NAME,
        version: SERVICE_VERSION,
        description: 'Reproducible KV-Cache & Low-Bit Quantization Benchmark and Roofline API',
        endpoints: {
          health: '/health',
          bench: '/api/bench?seed=42&seq=128&dim=64&queries=32&outlierScale=8',
          roofline: '/api/roofline?model=llama3-8b&gpu=h100-sxm&ctx=32768&batch=16&bits=4.5',
          speculative: '/api/speculative?alpha=0.75&k=5&costRatio=0.12',
          compare: 'POST /api/compare { seed, seqLen, headDim, schemeA, schemeB }'
        },
        limits: {
          seq: [4, 256],
          dim: [4, 128],
          queries: [1, 64],
          outlierScale: [1, 32]
        },
        formats: Object.keys(FORMAT_META),
        models: Object.keys(MODEL_PRESETS),
        gpus: Object.keys(GPU_PRESETS)
      });
    }

    if (pathname === '/api/bench') {
      const q = url.searchParams;
      const seed = parseNumberParam(q.get('seed'), 42, 0, 0xffffffff, true);
      const seqLen = parseNumberParam(q.get('seq'), 128, 4, 256, true);
      const headDim = parseNumberParam(q.get('dim'), 64, 4, 128, true);
      const numQueries = parseNumberParam(q.get('queries'), 32, 1, 64, true);
      const outlierScale = parseNumberParam(q.get('outlierScale'), 8.0, 1.0, 32.0, false);
      const outlierFrac = parseNumberParam(q.get('outlierFrac'), 0.06, 0.0, 0.5, false);

      const bench = runAttentionBenchmark({
        seed,
        seqLen,
        headDim,
        numQueries,
        outlierFrac,
        outlierScale
      });
      return jsonResponse(bench);
    }

    if (pathname === '/api/roofline') {
      const q = url.searchParams;
      const rawModel = q.get('model') || 'llama3-8b';
      const rawGpu = q.get('gpu') || 'h100-sxm';

      if (!Object.prototype.hasOwnProperty.call(MODEL_PRESETS, rawModel)) {
        return jsonResponse({
          error: `Unknown model: ${rawModel}`,
          validModels: Object.keys(MODEL_PRESETS)
        }, 400);
      }
      if (!Object.prototype.hasOwnProperty.call(GPU_PRESETS, rawGpu)) {
        return jsonResponse({
          error: `Unknown gpu: ${rawGpu}`,
          validGpus: Object.keys(GPU_PRESETS)
        }, 400);
      }

      const contextLen = parseNumberParam(q.get('ctx'), 32768, 128, 1048576, true);
      const batchSize = parseNumberParam(q.get('batch'), 16, 1, 4096, true);
      const effectiveBits = parseNumberParam(q.get('bits'), 4.5, 1.0, 32.0, false);

      const roofline = modelRoofline({
        modelKey: rawModel,
        gpuKey: rawGpu,
        contextLen,
        batchSize,
        effectiveBits
      });
      return jsonResponse(roofline);
    }

    if (pathname === '/api/speculative') {
      const q = url.searchParams;
      const alpha = parseNumberParam(q.get('alpha'), 0.75, 0.05, 0.99, false);
      const k = parseNumberParam(q.get('k'), 5, 1, 16, true);
      const costRatio = parseNumberParam(q.get('costRatio'), 0.12, 0.01, 1.0, false);

      const expectedTokens = (1 - Math.pow(alpha, k + 1)) / (1 - alpha);
      const stepCost = k * costRatio + 1.0;
      const speedup = expectedTokens / stepCost;

      let bestK = 1;
      let bestSpeedup = 0;
      for (let cand = 1; cand <= 16; cand++) {
        const et = (1 - Math.pow(alpha, cand + 1)) / (1 - alpha);
        const sp = et / (cand * costRatio + 1.0);
        if (sp > bestSpeedup) {
          bestSpeedup = sp;
          bestK = cand;
        }
      }

      return jsonResponse({
        model: 'speculative-decoding-analytical',
        reference: 'arXiv:2612.40677v1 (TorchSpec) & Leviathan et al.',
        alpha,
        draftLengthK: k,
        draftToTargetCostRatio: costRatio,
        expectedTokensPerStep: Number(expectedTokens.toFixed(3)),
        wallClockSpeedup: Number(speedup.toFixed(3)),
        optimalDraftLengthK: bestK,
        optimalSpeedup: Number(bestSpeedup.toFixed(3))
      });
    }

    if (pathname === '/api/compare' && request.method === 'POST') {
      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse({ error: 'Invalid JSON body' }, 400);
      }
      const seed = parseNumberParam(body.seed ?? 42, 42, 0, 0xffffffff, true);
      const seqLen = parseNumberParam(body.seqLen ?? 128, 128, 4, 256, true);
      const headDim = parseNumberParam(body.headDim ?? 64, 64, 4, 128, true);
      const numQueries = parseNumberParam(body.numQueries ?? 32, 32, 1, 64, true);
      const outlierScale = parseNumberParam(body.outlierScale ?? 8.0, 8.0, 1.0, 32.0, false);

      const bench = runAttentionBenchmark({ seed, seqLen, headDim, numQueries, outlierScale });
      const nameA = String(body.schemeA || 'int4_sym_per_token');
      const nameB = String(body.schemeB || 'int4_holefree_kivi');
      const a = bench.results.find(r => r.name === nameA);
      const b = bench.results.find(r => r.name === nameB);
      if (!a || !b) {
        return jsonResponse({
          error: 'Unknown schemeA or schemeB',
          validSchemes: bench.results.map(r => r.name)
        }, 400);
      }
      return jsonResponse({
        meta: bench.meta,
        schemeA: a,
        schemeB: b,
        delta: {
          keySqnrDb: Number((b.keySqnrDb - a.keySqnrDb).toFixed(2)),
          valSqnrDb: Number((b.valSqnrDb - a.valSqnrDb).toFixed(2)),
          top1FlipRate: Number((b.top1FlipRate - a.top1FlipRate).toFixed(4)),
          effectiveBits: Number((b.effectiveBits - a.effectiveBits).toFixed(2)),
          outputCosineSim: Number((b.outputCosineSim - a.outputCosineSim).toFixed(6))
        }
      });
    }

    return jsonResponse({ error: 'Not found', path: pathname }, 404);
  }
};
