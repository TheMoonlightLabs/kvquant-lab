/**
 * Low-bit Quantizers for KV-Cache & Activation Benchmarking.
 *
 * Implements:
 *  - fp32 (identity baseline)
 *  - int8_sym (symmetric 8-bit integer, [-127, 127])
 *  - int4_sym (holey symmetric 4-bit integer, [-7, 7])
 *  - int4_holefree (asymmetric/hole-free 4-bit integer, [-8, 7], 16 levels)
 *  - fp4_e2m1 (MXFP4-style E2M1 codebook: ±{0, 0.5, 1, 1.5, 2, 3, 4, 6})
 *  - nf4 (NormalFloat4 quantile codebook for N(0,1))
 *  - radix16_2slice (2-slice hole-free Radix-16 INT4 residual bit-plane, inspired by arXiv:2612.40897)
 *
 * Supports both per-token (row-wise) and per-channel (column-wise, KIVI-style) scaling,
 * plus optional group_size quantization.
 */

export const FP4_E2M1_LEVELS = new Float64Array([
  -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
   0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0
]);

export const NF4_LEVELS = new Float64Array([
  -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
  -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
   0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
   0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0
]);

export const FORMAT_META = {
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

/**
 * Quantize and dequantize a single 1D slice (in-place write to `out`).
 */
export function quantizeSlice(values, format) {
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
    // Hole-free 16-level asymmetric/offset uniform quantization spanning [minVal, maxVal]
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
    // 2-slice hole-free Radix-16 INT4: coarse 4-bit plane + residual 4-bit plane (256 effective levels)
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

/**
 * Quantize a 2D matrix [rows x cols] along 'per_token' (row-wise) or 'per_channel' (col-wise)
 * with optional groupSize (0 = full axis).
 */
export function quantizeMatrix(matrix, rows, cols, format, axis = 'per_token', groupSize = 0) {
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
  // Effective bits including FP16 scale + optional zero-point overhead per group
  const metaBitsPerGroup = (format === 'int4_holefree' || format === 'radix16_2slice') ? 32 : 16;
  const effectiveBits = baseBits + (numGroups * metaBitsPerGroup) / (rows * cols);
  return { dequant: out, sqnrDb, effectiveBits };
}
