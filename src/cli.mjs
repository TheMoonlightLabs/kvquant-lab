#!/usr/bin/env node
import { runAttentionBenchmark } from './attention_bench.mjs';
import { modelRoofline } from './roofline.mjs';

const args = process.argv.slice(2);
const getArg = (flag, def) => {
  const idx = args.indexOf(flag);
  return idx >= 0 && idx + 1 < args.length ? args[idx + 1] : def;
};

const seed = Number(getArg('--seed', 42));
const seqLen = Number(getArg('--seq', 256));
const headDim = Number(getArg('--dim', 64));
const numQueries = Number(getArg('--queries', 64));
const outlierScale = Number(getArg('--outlier-scale', 8.0));
const asJson = args.includes('--json');

const bench = runAttentionBenchmark({ seed, seqLen, headDim, numQueries, outlierScale });
const roofline = bench.results.map(r => ({
  name: r.name,
  ...modelRoofline({ modelKey: 'llama3-8b', gpuKey: 'h100-sxm', contextLen: 32768, batchSize: 16, effectiveBits: r.effectiveBits })
}));

if (asJson) {
  console.log(JSON.stringify({ bench, roofline }, null, 2));
} else {
  console.log(`\nKVQuant-Lab Reproducible Benchmark (seed=${seed}, seq=${seqLen}, dim=${headDim}, queries=${numQueries}, outlierScale=${outlierScale}x)\n`);
  console.table(bench.results.map(r => ({
    Scheme: r.name,
    'Eff.Bits': r.effectiveBits,
    'vs FP16': `${r.compressionVsFp16}x`,
    'K SQNR(dB)': r.keySqnrDb,
    'V SQNR(dB)': r.valSqnrDb,
    'Attn KL': r.attnKlDiv,
    'Top1 Flip': `${(r.top1FlipRate * 100).toFixed(1)}%`,
    'Out Cos': r.outputCosineSim,
    'Rel L2': r.outputRelL2
  })));
}
