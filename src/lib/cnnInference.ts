import { ClassProbability, ModelPrediction } from "@/lib/rfInference";

export interface ConvBlockJson {
  in_channels: number;
  out_channels: number;
  weight: number[][][][]; // [outC][inC][3][3]
  bias: number[];
}

export interface ConvNet2DModel {
  model_type: "ConvNet2D";
  architecture: string;
  input_size: number;
  classes: string[];
  parameter_count: number;
  conv_blocks: ConvBlockJson[];
  fc: {
    weight: number[][]; // [numClasses][channels]
    bias: number[];
  };
}

export interface CnnLocalization {
  gridSize: number;
  heatmap: number[][]; // 8x8 normalized [0..1]
  bbox: {
    x: number; // normalized [0..1]
    y: number;
    width: number;
    height: number;
  };
}

export interface CnnPredictionResult {
  prediction: ModelPrediction;
  localization: CnnLocalization;
}

function conv2dRelu(
  input: Float32Array,
  inC: number,
  h: number,
  w: number,
  weight: number[][][][],
  bias: number[],
  outC: number
): Float32Array {
  const out = new Float32Array(outC * h * w);
  const planeSize = h * w;

  for (let oc = 0; oc < outC; oc++) {
    const ocOffset = oc * planeSize;
    const bVal = bias[oc];
    const wOc = weight[oc];

    for (let y = 0; y < h; y++) {
      const yOffset = ocOffset + y * w;
      for (let x = 0; x < w; x++) {
        let sum = bVal;
        for (let ic = 0; ic < inC; ic++) {
          const icOffset = ic * planeSize;
          const k = wOc[ic];
          for (let ky = 0; ky < 3; ky++) {
            const iy = y + ky - 1;
            if (iy < 0 || iy >= h) continue;
            const rowOffset = icOffset + iy * w;
            const kRow = k[ky];
            for (let kx = 0; kx < 3; kx++) {
              const ix = x + kx - 1;
              if (ix < 0 || ix >= w) continue;
              sum += input[rowOffset + ix] * kRow[kx];
            }
          }
        }
        out[yOffset + x] = sum > 0 ? sum : 0;
      }
    }
  }
  return out;
}

function maxPool2d(
  input: Float32Array,
  channels: number,
  h: number,
  w: number
): Float32Array {
  const outH = h >> 1;
  const outW = w >> 1;
  const out = new Float32Array(channels * outH * outW);
  const inPlane = h * w;
  const outPlane = outH * outW;

  for (let c = 0; c < channels; c++) {
    const inOff = c * inPlane;
    const outOff = c * outPlane;
    for (let oy = 0; oy < outH; oy++) {
      const iy = oy << 1;
      for (let ox = 0; ox < outW; ox++) {
        const ix = ox << 1;
        const idx0 = inOff + iy * w + ix;
        const idx1 = idx0 + 1;
        const idx2 = idx0 + w;
        const idx3 = idx2 + 1;
        let m = input[idx0];
        if (input[idx1] > m) m = input[idx1];
        if (input[idx2] > m) m = input[idx2];
        if (input[idx3] > m) m = input[idx3];
        out[outOff + oy * outW + ox] = m;
      }
    }
  }
  return out;
}

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / Math.max(sum, 1e-12));
}

export function rgbBytesToChwTensor(
  rgbBytes: Uint8Array,
  size: number
): Float32Array {
  const plane = size * size;
  const tensor = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const off = i * 3;
    tensor[i] = rgbBytes[off] / 255;
    tensor[plane + i] = rgbBytes[off + 1] / 255;
    tensor[2 * plane + i] = rgbBytes[off + 2] / 255;
  }
  return tensor;
}

export function predictConvNet(
  model: ConvNet2DModel,
  chwTensor: Float32Array
): CnnPredictionResult {
  let x = chwTensor;
  let h = model.input_size;
  let w = model.input_size;

  for (const block of model.conv_blocks) {
    x = conv2dRelu(
      x,
      block.in_channels,
      h,
      w,
      block.weight,
      block.bias,
      block.out_channels
    );
    x = maxPool2d(x, block.out_channels, h, w);
    h = h >> 1;
    w = w >> 1;
  }

  const lastC = model.conv_blocks[model.conv_blocks.length - 1].out_channels;
  const spatialSize = h * w;
  const gap = new Array<number>(lastC).fill(0);

  for (let c = 0; c < lastC; c++) {
    let sum = 0;
    const offset = c * spatialSize;
    for (let i = 0; i < spatialSize; i++) {
      sum += x[offset + i];
    }
    gap[c] = sum / spatialSize;
  }

  const logits = model.classes.map((_, clsIdx) => {
    const weights = model.fc.weight[clsIdx];
    let z = model.fc.bias[clsIdx];
    for (let c = 0; c < lastC; c++) {
      z += weights[c] * gap[c];
    }
    return z;
  });

  const probs = softmax(logits);
  const probabilities: ClassProbability[] = model.classes
    .map((label, idx) => ({
      label,
      probability: Number(probs[idx].toFixed(4)),
    }))
    .sort((a, b) => b.probability - a.probability);

  const bestClassIdx = model.classes.indexOf(probabilities[0].label);
  const camWeights = model.fc.weight[bestClassIdx];

  // Compute spatial Class Activation Map (CAM) over final 8x8 feature maps
  const heatmap: number[][] = [];
  let maxCam = 1e-6;
  for (let py = 0; py < h; py++) {
    const row: number[] = [];
    for (let px = 0; px < w; px++) {
      let score = 0;
      for (let c = 0; c < lastC; c++) {
        score += camWeights[c] * x[c * spatialSize + py * w + px];
      }
      const val = Math.max(0, score);
      if (val > maxCam) maxCam = val;
      row.push(val);
    }
    heatmap.push(row);
  }

  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let py = 0; py < h; py++) {
    for (let px = 0; px < w; px++) {
      const norm = Number((heatmap[py][px] / maxCam).toFixed(3));
      heatmap[py][px] = norm;
      if (norm >= 0.5) {
        if (px < minX) minX = px;
        if (py < minY) minY = py;
        if (px > maxX) maxX = px;
        if (py > maxY) maxY = py;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    minX = 1;
    minY = 1;
    maxX = w - 2;
    maxY = h - 2;
  }

  return {
    prediction: {
      predictedClass: probabilities[0].label,
      confidence: probabilities[0].probability,
      probabilities,
    },
    localization: {
      gridSize: h,
      heatmap,
      bbox: {
        x: Number((minX / w).toFixed(3)),
        y: Number((minY / h).toFixed(3)),
        width: Number(((maxX - minX + 1) / w).toFixed(3)),
        height: Number(((maxY - minY + 1) / h).toFixed(3)),
      },
    },
  };
}
