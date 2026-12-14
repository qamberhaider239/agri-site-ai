import { NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";
import {
  combineAssessments,
  ExportedMLModel,
  predictModel,
  SensorInput,
  sensorInputToVector,
} from "@/lib/rfInference";

let cachedSensorModel: ExportedMLModel | null = null;
let cachedImageModel: ExportedMLModel | null = null;

function loadModel(filename: string): ExportedMLModel {
  const filePath = path.join(process.cwd(), "public", "models", filename);
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw) as ExportedMLModel;
}

function getModels() {
  if (!cachedSensorModel) {
    cachedSensorModel = loadModel("sensor_model.json");
  }
  if (!cachedImageModel) {
    cachedImageModel = loadModel("image_model.json");
  }
  return { sensorModel: cachedSensorModel, imageModel: cachedImageModel };
}

export async function POST(request: Request) {
  try {
    const body = (await request.json()) as {
      sensorReading?: SensorInput;
      imageFeatures?: number[];
    };

    const { sensorModel, imageModel } = getModels();

    const sensorPrediction = body.sensorReading
      ? predictModel(sensorModel, sensorInputToVector(body.sensorReading))
      : null;

    const imagePrediction =
      Array.isArray(body.imageFeatures) &&
      body.imageFeatures.length === imageModel.features.length
        ? predictModel(imageModel, body.imageFeatures)
        : null;

    const combined = combineAssessments(imagePrediction, sensorPrediction);

    return NextResponse.json({
      imagePrediction,
      sensorPrediction,
      combined,
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Prediction error";
    return NextResponse.json({ error: message }, { status: 400 });
  }
}
