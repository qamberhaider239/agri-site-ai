import { NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";
import {
  combineAssessments,
  predictRandomForest,
  RandomForestModel,
  SensorInput,
  sensorInputToVector,
} from "@/lib/rfInference";

let cachedSensorModel: RandomForestModel | null = null;
let cachedImageModel: RandomForestModel | null = null;

function loadModel(filename: string): RandomForestModel {
  const filePath = path.join(process.cwd(), "public", "models", filename);
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw) as RandomForestModel;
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
      ? predictRandomForest(sensorModel, sensorInputToVector(body.sensorReading))
      : null;

    const imagePrediction =
      Array.isArray(body.imageFeatures) &&
      body.imageFeatures.length === imageModel.features.length
        ? predictRandomForest(imageModel, body.imageFeatures)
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
