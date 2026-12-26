/**
 * Analytical Roofline & KV-Cache Memory Bandwidth Model for LLM Decode.
 *
 * Models memory footprint (GiB), HBM bandwidth-bound decode latency (ms/token),
 * and maximum concurrent batch size under VRAM caps for real open-weight architectures.
 */

export const MODEL_PRESETS = {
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

export const GPU_PRESETS = {
  'h100-sxm':  { name: 'NVIDIA H100 SXM (80GB)',   vramGiB: 80,  bandwidthGBs: 3350 },
  'a100-80gb': { name: 'NVIDIA A100 SXM (80GB)',   vramGiB: 80,  bandwidthGBs: 2039 },
  'rtx-4090':  { name: 'NVIDIA RTX 4090 (24GB)',   vramGiB: 24,  bandwidthGBs: 1008 }
};

export function modelRoofline({
  modelKey = 'llama3-8b',
  gpuKey = 'h100-sxm',
  contextLen = 32768,
  batchSize = 16,
  effectiveBits = 4.5
} = {}) {
  const model = MODEL_PRESETS[modelKey] || MODEL_PRESETS['llama3-8b'];
  const gpu = GPU_PRESETS[gpuKey] || GPU_PRESETS['h100-sxm'];

  // 2 tensors (K + V) * layers * kvHeads * headDim * contextLen * batchSize * (bits / 8)
  const kvBytesPerToken = 2 * model.layers * model.kvHeads * model.headDim * (effectiveBits / 8);
  const totalKvGiB = (kvBytesPerToken * contextLen * batchSize) / (1024 ** 3);
  const fp16KvGiB = (2 * model.layers * model.kvHeads * model.headDim * 2 * contextLen * batchSize) / (1024 ** 3);

  const availKvGiB = Math.max(0, gpu.vramGiB - model.paramBytesFp16GiB);
  const kvPerSeqGiB = (kvBytesPerToken * contextLen) / (1024 ** 3);
  const maxBatchSize = kvPerSeqGiB > 0 ? Math.floor(availKvGiB / kvPerSeqGiB) : 0;

  // Decode step reads weights + full active KV cache once per generated token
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
