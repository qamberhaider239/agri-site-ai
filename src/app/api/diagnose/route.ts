import { NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";
import {
  CnnLocalization,
  ConvNet2DModel,
  predictConvNet,
  rgbBytesToChwTensor,
} from "@/lib/cnnInference";
import {
  combineAssessments,
  ExportedMLModel,
  ModelPrediction,
  predictModel,
  SensorInput,
  sensorInputToVector,
} from "@/lib/rfInference";

let cachedSensorModel: ExportedMLModel | null = null;
let cachedImageModel: ExportedMLModel | null = null;
let cachedCnnModel: ConvNet2DModel | null = null;

function loadJson<T>(filename: string): T {
  const filePath = path.join(process.cwd(), "public", "models", filename);
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw) as T;
}

function getModels() {
  if (!cachedSensorModel) {
    cachedSensorModel = loadJson<ExportedMLModel>("sensor_model.json");
  }
  if (!cachedImageModel) {
    cachedImageModel = loadJson<ExportedMLModel>("image_model.json");
  }
  if (!cachedCnnModel) {
    const cnnPath = path.join(process.cwd(), "public", "models", "image_cnn_model.json");
    if (fs.existsSync(cnnPath)) {
      cachedCnnModel = loadJson<ConvNet2DModel>("image_cnn_model.json");
    }
  }
  return {
    sensorModel: cachedSensorModel,
    imageModel: cachedImageModel,
    cnnModel: cachedCnnModel,
  };
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as {
      sensorReading?: SensorInput;
      imageFeatures?: number[];
      cnnRgbBase64?: string;
    };

    const { sensorModel, imageModel, cnnModel } = getModels();

    const sensorPrediction = body.sensorReading
      ? predictModel(sensorModel, sensorInputToVector(body.sensorReading))
      : null;

    let imagePrediction: ModelPrediction | null = null;
    let imageLocalization: CnnLocalization | null = null;
    let visionModelType = "MLPClassifier";

    if (cnnModel && typeof body.cnnRgbBase64 === "string" && body.cnnRgbBase64.length > 0) {
      const rgbBuffer = Buffer.from(body.cnnRgbBase64, "base64");
      const expectedBytes = cnnModel.input_size * cnnModel.input_size * 3;
      if (rgbBuffer.length === expectedBytes) {
        const chw = rgbBytesToChwTensor(new Uint8Array(rgbBuffer), cnnModel.input_size);
        const cnnRes = predictConvNet(cnnModel, chw);
        imagePrediction = cnnRes.prediction;
        imageLocalization = cnnRes.localization;
        visionModelType = "CNN (PyTorch Conv2D)";
      }
    }

    if (
      !imagePrediction &&
      Array.isArray(body.imageFeatures) &&
      body.imageFeatures.length === imageModel.features.length
    ) {
      imagePrediction = predictModel(imageModel, body.imageFeatures);
    }

    const combined = combineAssessments(imagePrediction, sensorPrediction);

    return NextResponse.json({
      imagePrediction,
      imageLocalization,
      visionModelType,
      sensorPrediction,
      combined,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Prediction error";
    return NextResponse.json({ error: message }, { status: 400 });
  }
}
