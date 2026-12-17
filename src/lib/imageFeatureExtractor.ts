/**
 * Browser-side Canvas 2D feature extractor matching ml/image_features.py 1-to-1.
 */

export const IMAGE_SIZE = 128;
export const CNN_INPUT_SIZE = 64;

export interface ExtractedImageFeatures {
  vector: number[];
  cnnRgbBase64: string;
  summary: {
    exgMean: number;
    greenPct: number;
    yellowPct: number;
    brownSpotPct: number;
    paleDryPct: number;
    edgeDensity: number;
  };
}

function encodeCnnRgbBase64(img: HTMLImageElement): string {
  const c = document.createElement("canvas");
  c.width = CNN_INPUT_SIZE;
  c.height = CNN_INPUT_SIZE;
  const ctx = c.getContext("2d");
  if (!ctx) {
    throw new Error("Could not initialize 2D canvas context for CNN tensor.");
  }
  ctx.drawImage(img, 0, 0, CNN_INPUT_SIZE, CNN_INPUT_SIZE);
  const rgba = ctx.getImageData(0, 0, CNN_INPUT_SIZE, CNN_INPUT_SIZE).data;
  const n = CNN_INPUT_SIZE * CNN_INPUT_SIZE;
  const rgb = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    rgb[i * 3] = rgba[i * 4];
    rgb[i * 3 + 1] = rgba[i * 4 + 1];
    rgb[i * 3 + 2] = rgba[i * 4 + 2];
  }
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < rgb.length; i += chunk) {
    binary += String.fromCharCode(...rgb.subarray(i, i + chunk));
  }
  return btoa(binary);
}

export async function extractImageFeaturesFromSrc(
  src: string
): Promise<ExtractedImageFeatures> {
  const img = await loadImage(src);
  const canvas = document.createElement("canvas");
  canvas.width = IMAGE_SIZE;
  canvas.height = IMAGE_SIZE;

  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not initialize 2D canvas context for image analysis.");
  }

  ctx.drawImage(img, 0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const { data } = ctx.getImageData(0, 0, IMAGE_SIZE, IMAGE_SIZE);
  const n = IMAGE_SIZE * IMAGE_SIZE;

  const rArr = new Float32Array(n);
  const gArr = new Float32Array(n);
  const bArr = new Float32Array(n);
  const exgArr = new Float32Array(n);
  const lumArr = new Float32Array(n);

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumExg = 0;
  let sumLum = 0;

  let greenCount = 0;
  let yellowCount = 0;
  let brownCount = 0;
  let paleCount = 0;

  for (let i = 0; i < n; i++) {
    const off = i * 4;
    const r = data[off] / 255;
    const g = data[off + 1] / 255;
    const b = data[off + 2] / 255;

    rArr[i] = r;
    gArr[i] = g;
    bArr[i] = b;

    const exg = 2 * g - r - b;
    exgArr[i] = exg;

    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    lumArr[i] = lum;

    sumR += r;
    sumG += g;
    sumB += b;
    sumExg += exg;
    sumLum += lum;

    if (g > r + 0.04 && g > b + 0.04 && g > 0.22) greenCount++;
    if (r > 0.44 && g > 0.38 && b < 0.36 && Math.abs(r - g) < 0.18 && g >= b + 0.08)
      yellowCount++;
    if (r < 0.4 && g < 0.32 && b < 0.26 && (r + g + b) / 3 > 0.03 && r >= g * 0.88)
      brownCount++;

    const maxRgb = Math.max(r, g, b);
    const minRgb = Math.min(r, g, b);
    if (r > 0.56 && g > 0.52 && b > 0.44 && maxRgb - minRgb < 0.18) paleCount++;
  }

  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const exgMean = sumExg / n;
  const meanLum = sumLum / n;

  let varR = 0;
  let varG = 0;
  let varB = 0;
  let varExg = 0;
  let spotCount = 0;

  for (let i = 0; i < n; i++) {
    const dr = rArr[i] - meanR;
    const dg = gArr[i] - meanG;
    const db = bArr[i] - meanB;
    const de = exgArr[i] - exgMean;
    varR += dr * dr;
    varG += dg * dg;
    varB += db * db;
    varExg += de * de;
    if (Math.abs(lumArr[i] - meanLum) > 0.16) spotCount++;
  }

  const stdR = Math.sqrt(varR / n);
  const stdG = Math.sqrt(varG / n);
  const stdB = Math.sqrt(varB / n);
  const exgStd = Math.sqrt(varExg / n);

  let dxSum = 0;
  for (let y = 0; y < IMAGE_SIZE; y++) {
    const rowOff = y * IMAGE_SIZE;
    for (let x = 0; x < IMAGE_SIZE - 1; x++) {
      dxSum += Math.abs(lumArr[rowOff + x + 1] - lumArr[rowOff + x]);
    }
  }
  const dxMean = dxSum / (IMAGE_SIZE * (IMAGE_SIZE - 1));

  let dySum = 0;
  for (let y = 0; y < IMAGE_SIZE - 1; y++) {
    const rowOff = y * IMAGE_SIZE;
    for (let x = 0; x < IMAGE_SIZE; x++) {
      dySum += Math.abs(lumArr[rowOff + IMAGE_SIZE + x] - lumArr[rowOff + x]);
    }
  }
  const dyMean = dySum / ((IMAGE_SIZE - 1) * IMAGE_SIZE);
  const edgeDensity = (dxMean + dyMean) * 0.5;

  const greenRatio = greenCount / n;
  const yellowRatio = yellowCount / n;
  const brownDarkRatio = brownCount / n;
  const paleDryRatio = paleCount / n;
  const spotContrast = spotCount / n;

  const grvi = (meanG - meanR) / (meanG + meanR + 1e-6);
  const variRaw = (meanG - meanR) / (meanG + meanR - meanB + 1e-6);
  const vari = Math.max(-2.0, Math.min(2.0, variRaw));

  const vector = [
    meanR,
    meanG,
    meanB,
    stdR,
    stdG,
    stdB,
    exgMean,
    exgStd,
    greenRatio,
    yellowRatio,
    brownDarkRatio,
    paleDryRatio,
    edgeDensity,
    spotContrast,
    grvi,
    vari,
  ];

  const cnnRgbBase64 = encodeCnnRgbBase64(img);

  return {
    vector,
    cnnRgbBase64,
    summary: {
      exgMean: Number(exgMean.toFixed(3)),
      greenPct: Number((greenRatio * 100).toFixed(1)),
      yellowPct: Number((yellowRatio * 100).toFixed(1)),
      brownSpotPct: Number((brownDarkRatio * 100).toFixed(1)),
      paleDryPct: Number((paleDryRatio * 100).toFixed(1)),
      edgeDensity: Number(edgeDensity.toFixed(4)),
    },
  };
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to load image for AI analysis."));
    img.src = src;
  });
}
