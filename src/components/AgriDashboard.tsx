"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Camera,
  CheckCircle2,
  Cpu,
  Droplets,
  GitBranch,
  Layers,
  Leaf,
  ShieldAlert,
  Sliders,
  Sparkles,
  Upload,
} from "lucide-react";
import { CnnLocalization } from "@/lib/cnnInference";
import {
  ExtractedImageFeatures,
  extractImageFeaturesFromSrc,
} from "@/lib/imageFeatureExtractor";
import {
  CombinedAssessment,
  DIAGNOSIS_KB,
  formatClassLabel,
  ModelPrediction,
  SensorInput,
  TrainingSummary,
} from "@/lib/rfInference";

interface Props {
  trainingSummary: TrainingSummary;
}

interface SamplePreset {
  id: string;
  label: string;
  src: string;
}

const IMAGE_SAMPLES: SamplePreset[] = [
  { id: "healthy_crop", label: "Healthy Leaf", src: "/samples/healthy_crop.png" },
  {
    id: "leaf_blight_fungal",
    label: "Fungal Blight",
    src: "/samples/leaf_blight_fungal.png",
  },
  {
    id: "nutrient_deficiency_chlorosis",
    label: "Chlorosis (NPK)",
    src: "/samples/nutrient_deficiency_chlorosis.png",
  },
  { id: "pest_damage", label: "Pest Damage", src: "/samples/pest_damage.png" },
  {
    id: "drought_wilting",
    label: "Drought Wilting",
    src: "/samples/drought_wilting.png",
  },
];

const SENSOR_PRESETS: { name: string; values: SensorInput }[] = [
  {
    name: "Optimal Field",
    values: {
      soil_moisture: 52,
      soil_ph: 6.5,
      nitrogen_ppm: 68,
      phosphorus_ppm: 48,
      potassium_ppm: 165,
      temperature_c: 23,
      humidity_pct: 58,
      rainfall_mm: 42,
    },
  },
  {
    name: "Drought Site",
    values: {
      soil_moisture: 15,
      soil_ph: 7.0,
      nitrogen_ppm: 46,
      phosphorus_ppm: 34,
      potassium_ppm: 132,
      temperature_c: 36,
      humidity_pct: 24,
      rainfall_mm: 4,
    },
  },
  {
    name: "Waterlogged",
    values: {
      soil_moisture: 86,
      soil_ph: 5.7,
      nitrogen_ppm: 40,
      phosphorus_ppm: 36,
      potassium_ppm: 118,
      temperature_c: 20,
      humidity_pct: 87,
      rainfall_mm: 138,
    },
  },
  {
    name: "NPK Deficient",
    values: {
      soil_moisture: 48,
      soil_ph: 4.9,
      nitrogen_ppm: 16,
      phosphorus_ppm: 13,
      potassium_ppm: 54,
      temperature_c: 24,
      humidity_pct: 54,
      rainfall_mm: 35,
    },
  },
  {
    name: "Fungal Risk",
    values: {
      soil_moisture: 69,
      soil_ph: 6.2,
      nitrogen_ppm: 62,
      phosphorus_ppm: 42,
      potassium_ppm: 140,
      temperature_c: 25,
      humidity_pct: 90,
      rainfall_mm: 86,
    },
  },
  {
    name: "Pest Risk",
    values: {
      soil_moisture: 36,
      soil_ph: 6.7,
      nitrogen_ppm: 85,
      phosphorus_ppm: 40,
      potassium_ppm: 112,
      temperature_c: 32,
      humidity_pct: 46,
      rainfall_mm: 15,
    },
  },
];

const SENSOR_FIELDS: {
  key: keyof SensorInput;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
}[] = [
  { key: "soil_moisture", label: "Soil Moisture", unit: "%", min: 5, max: 96, step: 1 },
  { key: "soil_ph", label: "Soil pH", unit: "pH", min: 4.0, max: 8.8, step: 0.1 },
  { key: "nitrogen_ppm", label: "Nitrogen (N)", unit: "ppm", min: 4, max: 130, step: 1 },
  { key: "phosphorus_ppm", label: "Phosphorus (P)", unit: "ppm", min: 4, max: 90, step: 1 },
  { key: "potassium_ppm", label: "Potassium (K)", unit: "ppm", min: 15, max: 290, step: 1 },
  { key: "temperature_c", label: "Temperature", unit: "°C", min: 6, max: 46, step: 0.5 },
  { key: "humidity_pct", label: "Relative Humidity", unit: "%", min: 12, max: 99, step: 1 },
  { key: "rainfall_mm", label: "7-Day Rainfall", unit: "mm", min: 0, max: 200, step: 1 },
];

function severityBadgeClasses(severity?: string): string {
  switch (severity) {
    case "Optimal":
      return "bg-emerald-100 text-emerald-800 border-emerald-200";
    case "Moderate":
      return "bg-amber-100 text-amber-800 border-amber-200";
    case "High":
      return "bg-orange-100 text-orange-800 border-orange-200";
    case "Critical":
      return "bg-rose-100 text-rose-800 border-rose-200";
    default:
      return "bg-slate-100 text-slate-700 border-slate-200";
  }
}

export default function AgriDashboard({ trainingSummary }: Props) {
  const [activeTab, setActiveTab] = useState<"diagnose" | "metrics" | "pipeline">("diagnose");
  const [selectedImageSrc, setSelectedImageSrc] = useState<string>(IMAGE_SAMPLES[1].src);
  const [selectedImageLabel, setSelectedImageLabel] = useState<string>(IMAGE_SAMPLES[1].label);
  const [extractedImage, setExtractedImage] = useState<ExtractedImageFeatures | null>(null);
  const [sensorInput, setSensorInput] = useState<SensorInput>(SENSOR_PRESETS[4].values);

  const [imagePrediction, setImagePrediction] = useState<ModelPrediction | null>(null);
  const [imageLocalization, setImageLocalization] = useState<CnnLocalization | null>(null);
  const [visionModelType, setVisionModelType] = useState<string>("CNN (PyTorch Conv2D)");
  const [showOverlay, setShowOverlay] = useState<boolean>(true);
  const [sensorPrediction, setSensorPrediction] = useState<ModelPrediction | null>(null);
  const [combined, setCombined] = useState<CombinedAssessment | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runDiagnosis = useCallback(
    async (imgSrc: string, sensors: SensorInput) => {
      setIsAnalyzing(true);
      setErrorMsg(null);
      try {
        const feats = await extractImageFeaturesFromSrc(imgSrc);
        setExtractedImage(feats);

        const res = await fetch("/api/diagnose", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sensorReading: sensors,
            imageFeatures: feats.vector,
            cnnRgbBase64: feats.cnnRgbBase64,
          }),
        });
        if (!res.ok) {
          throw new Error(`API error (${res.status})`);
        }
        const data = (await res.json()) as {
          imagePrediction: ModelPrediction | null;
          imageLocalization?: CnnLocalization | null;
          visionModelType?: string;
          sensorPrediction: ModelPrediction | null;
          combined: CombinedAssessment;
        };
        setImagePrediction(data.imagePrediction);
        setImageLocalization(data.imageLocalization ?? null);
        if (data.visionModelType) setVisionModelType(data.visionModelType);
        setSensorPrediction(data.sensorPrediction);
        setCombined(data.combined);
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : "Failed to run AI diagnosis.");
      } finally {
        setIsAnalyzing(false);
      }
    },
    []
  );

  useEffect(() => {
    const timer = setTimeout(() => {
      void runDiagnosis(selectedImageSrc, sensorInput);
    }, 120);
    return () => clearTimeout(timer);
  }, [selectedImageSrc, sensorInput, runDiagnosis]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setSelectedImageSrc(reader.result);
        setSelectedImageLabel(file.name);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleSensorChange = (key: keyof SensorInput, value: number) => {
    setSensorInput((prev) => ({ ...prev, [key]: value }));
  };

  const imageInfo = imagePrediction ? DIAGNOSIS_KB[imagePrediction.predictedClass] : null;
  const sensorInfo = sensorPrediction ? DIAGNOSIS_KB[sensorPrediction.predictedClass] : null;

  return (
    <div className="min-h-screen bg-gradient-to-b from-emerald-50/70 via-[#f4f7f4] to-slate-100">
      {/* Top Header */}
      <header className="border-b border-emerald-200/70 bg-white/90 backdrop-blur sticky top-0 z-20">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="h-11 w-11 rounded-xl bg-emerald-700 text-white flex items-center justify-center shadow-sm">
              <Leaf className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-bold tracking-tight text-slate-900">
                AgriSite AI
              </h1>
              <p className="text-xs text-slate-600">
                Introduction to AI • Agricultural Site Problem Detection (Vision + Telemetry)
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-2 bg-slate-100 p-1 rounded-xl w-fit">
            <button
              type="button"
              onClick={() => setActiveTab("diagnose")}
              className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "diagnose"
                  ? "bg-white text-emerald-800 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Activity className="h-4 w-4" />
              Live Diagnosis
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("metrics")}
              className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "metrics"
                  ? "bg-white text-emerald-800 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <BarChart3 className="h-4 w-4" />
              Model Metrics
            </button>
            <button
              type="button"
              onClick={() => setActiveTab("pipeline")}
              className={`px-3.5 py-2 rounded-lg text-sm font-medium flex items-center gap-2 transition ${
                activeTab === "pipeline"
                  ? "bg-white text-emerald-800 shadow-sm"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              <Layers className="h-4 w-4" />
              AI Pipeline
            </button>
          </nav>
        </div>
      </header>

      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">
        {errorMsg && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800 flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {activeTab === "diagnose" && (
          <>
            {/* Combined Site Assessment Banner */}
            {combined && (
              <section className="rounded-2xl border border-emerald-200/80 bg-white p-5 shadow-sm">
                <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                  <div className="flex items-start gap-4">
                    <div
                      className={`h-16 w-16 rounded-2xl flex flex-col items-center justify-center shrink-0 font-bold ${
                        combined.healthScore >= 85
                          ? "bg-emerald-100 text-emerald-800"
                          : combined.healthScore >= 65
                          ? "bg-amber-100 text-amber-800"
                          : "bg-rose-100 text-rose-800"
                      }`}
                    >
                      <span className="text-2xl leading-none">{combined.healthScore}</span>
                      <span className="text-[10px] uppercase tracking-wider mt-0.5">Score</span>
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-lg font-bold text-slate-900">
                          Site Status: {combined.overallStatus}
                        </h2>
                        {isAnalyzing && (
                          <span className="text-xs px-2 py-0.5 rounded-full bg-slate-100 text-slate-600">
                            Analyzing...
                          </span>
                        )}
                      </div>
                      <div className="mt-1.5 space-y-1 text-sm text-slate-700">
                        {combined.primaryFindings.map((finding) => (
                          <p key={finding} className="flex items-center gap-1.5">
                            <Sparkles className="h-3.5 w-3.5 text-emerald-600 shrink-0" />
                            <span>{finding}</span>
                          </p>
                        ))}
                      </div>
                    </div>
                  </div>

                  <div className="lg:max-w-md w-full bg-emerald-50/70 border border-emerald-200/70 rounded-xl p-3.5">
                    <p className="text-xs font-semibold uppercase tracking-wider text-emerald-900 mb-2">
                      Recommended Field Actions
                    </p>
                    <ul className="space-y-1.5 text-xs text-slate-700">
                      {combined.actionPlan.map((action) => (
                        <li key={action} className="flex items-start gap-2">
                          <CheckCircle2 className="h-3.5 w-3.5 text-emerald-700 shrink-0 mt-0.5" />
                          <span>{action}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </section>
            )}

            {/* Two-Column Interactive Detectors */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* LEFT: Crop Image Vision Detector */}
              <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm flex flex-col gap-5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="p-2 rounded-lg bg-emerald-100 text-emerald-800">
                      <Camera className="h-5 w-5" />
                    </div>
                    <div>
                      <h3 className="font-semibold text-slate-900">
                        1. Crop &amp; Field Vision Model
                      </h3>
                      <p className="text-xs text-slate-500">
                        {visionModelType} • 64×64 RGB Conv2D + CAM problem localization
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowOverlay((v) => !v)}
                    className={`text-xs px-2.5 py-1 rounded-lg border transition ${
                      showOverlay
                        ? "bg-emerald-50 border-emerald-300 text-emerald-800"
                        : "bg-slate-50 border-slate-200 text-slate-600"
                    }`}
                  >
                    {showOverlay ? "CAM Box: ON" : "CAM Box: OFF"}
                  </button>
                </div>

                {/* Upload + Preview */}
                <div className="grid grid-cols-1 sm:grid-cols-5 gap-4 items-center">
                  <div className="sm:col-span-2">
                    <div className="relative aspect-square rounded-xl border border-slate-200 bg-slate-950/5 overflow-hidden flex items-center justify-center">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={selectedImageSrc}
                        alt={selectedImageLabel}
                        className="w-full h-full object-cover"
                      />
                      {showOverlay && imageLocalization && (
                        <>
                          <div
                            className="absolute inset-0 grid pointer-events-none"
                            style={{
                              gridTemplateColumns: `repeat(${imageLocalization.gridSize}, minmax(0, 1fr))`,
                              gridTemplateRows: `repeat(${imageLocalization.gridSize}, minmax(0, 1fr))`,
                            }}
                          >
                            {imageLocalization.heatmap.flatMap((row, ry) =>
                              row.map((val, rx) => (
                                <div
                                  key={`${ry}-${rx}`}
                                  style={{
                                    backgroundColor:
                                      val >= 0.45
                                        ? imagePrediction?.predictedClass === "healthy_crop"
                                          ? `rgba(16, 185, 129, ${(val * 0.35).toFixed(2)})`
                                          : `rgba(244, 63, 94, ${(val * 0.42).toFixed(2)})`
                                        : "transparent",
                                  }}
                                />
                              ))
                            )}
                          </div>
                          <div
                            className={`absolute pointer-events-none border-2 rounded-md shadow-sm ${
                              imagePrediction?.predictedClass === "healthy_crop"
                                ? "border-emerald-400"
                                : "border-rose-400"
                            }`}
                            style={{
                              left: `${imageLocalization.bbox.x * 100}%`,
                              top: `${imageLocalization.bbox.y * 100}%`,
                              width: `${imageLocalization.bbox.width * 100}%`,
                              height: `${imageLocalization.bbox.height * 100}%`,
                            }}
                          >
                            {imagePrediction && (
                              <span
                                className={`absolute -top-5 left-0 text-[10px] font-semibold px-1.5 py-0.5 rounded whitespace-nowrap text-white ${
                                  imagePrediction.predictedClass === "healthy_crop"
                                    ? "bg-emerald-600"
                                    : "bg-rose-600"
                                }`}
                              >
                                {formatClassLabel(imagePrediction.predictedClass).split(" ")[0]}{" "}
                                {(imagePrediction.confidence * 100).toFixed(0)}%
                              </span>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-500 mt-1.5 truncate text-center">
                      Active: {selectedImageLabel}
                    </p>
                  </div>

                  <div className="sm:col-span-3 space-y-3">
                    <label className="flex flex-col items-center justify-center rounded-xl border-2 border-dashed border-emerald-300 bg-emerald-50/50 hover:bg-emerald-50 transition cursor-pointer p-4 text-center">
                      <Upload className="h-5 w-5 text-emerald-700 mb-1" />
                      <span className="text-sm font-medium text-emerald-900">
                        Upload Crop / Leaf Photo
                      </span>
                      <span className="text-xs text-slate-500 mt-0.5">
                        PNG, JPG, or WEBP analyzed in real time
                      </span>
                      <input
                        type="file"
                        accept="image/*"
                        onChange={handleFileUpload}
                        className="hidden"
                      />
                    </label>

                    <div>
                      <p className="text-xs font-medium text-slate-600 mb-1.5">
                        Or test a labeled dataset sample:
                      </p>
                      <div className="flex flex-wrap gap-1.5">
                        {IMAGE_SAMPLES.map((sample) => (
                          <button
                            key={sample.id}
                            type="button"
                            onClick={() => {
                              setSelectedImageSrc(sample.src);
                              setSelectedImageLabel(sample.label);
                            }}
                            className={`text-xs px-2.5 py-1.5 rounded-lg border transition ${
                              selectedImageSrc === sample.src
                                ? "bg-emerald-700 text-white border-emerald-700"
                                : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                            }`}
                          >
                            {sample.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Extracted CV Indices */}
                {extractedImage && (
                  <div className="grid grid-cols-3 sm:grid-cols-5 gap-2 text-center">
                    <div className="rounded-lg bg-slate-50 border border-slate-200 p-2">
                      <div className="text-[10px] text-slate-500">ExG Index</div>
                      <div className="text-sm font-bold text-slate-900">
                        {extractedImage.summary.exgMean}
                      </div>
                    </div>
                    <div className="rounded-lg bg-emerald-50/70 border border-emerald-200 p-2">
                      <div className="text-[10px] text-emerald-700">Green Canopy</div>
                      <div className="text-sm font-bold text-emerald-900">
                        {extractedImage.summary.greenPct}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-amber-50/70 border border-amber-200 p-2">
                      <div className="text-[10px] text-amber-700">Chlorosis</div>
                      <div className="text-sm font-bold text-amber-900">
                        {extractedImage.summary.yellowPct}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-rose-50/70 border border-rose-200 p-2">
                      <div className="text-[10px] text-rose-700">Dark Lesions</div>
                      <div className="text-sm font-bold text-rose-900">
                        {extractedImage.summary.brownSpotPct}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-orange-50/70 border border-orange-200 p-2">
                      <div className="text-[10px] text-orange-700">Dry / Pale</div>
                      <div className="text-sm font-bold text-orange-900">
                        {extractedImage.summary.paleDryPct}%
                      </div>
                    </div>
                  </div>
                )}

                {/* Vision Prediction & Probabilities */}
                {imagePrediction && imageInfo && (
                  <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="text-xs text-slate-500">Predicted Visual Issue</span>
                        <h4 className="font-bold text-slate-900">{imageInfo.title}</h4>
                      </div>
                      <span
                        className={`text-xs font-semibold px-2.5 py-1 rounded-full border ${severityBadgeClasses(
                          imageInfo.severity
                        )}`}
                      >
                        {imageInfo.severity} • {(imagePrediction.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-xs text-slate-600">{imageInfo.summary}</p>
                    <div className="space-y-1.5 pt-1">
                      {imagePrediction.probabilities.map((p) => (
                        <div key={p.label} className="flex items-center gap-2 text-xs">
                          <span className="w-44 truncate text-slate-700">
                            {formatClassLabel(p.label)}
                          </span>
                          <div className="flex-1 h-2 bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-emerald-600 rounded-full transition-all"
                              style={{ width: `${Math.round(p.probability * 100)}%` }}
                            />
                          </div>
                          <span className="w-12 text-right font-mono text-slate-700">
                            {(p.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>

              {/* RIGHT: Soil & Environment Sensor Detector */}
              <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm flex flex-col gap-5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="p-2 rounded-lg bg-sky-100 text-sky-800">
                      <Sliders className="h-5 w-5" />
                    </div>
                    <div>
                      <h3 className="font-semibold text-slate-900">
                        2. Field Sensor &amp; Climate Model
                      </h3>
                      <p className="text-xs text-slate-500">
                        Logistic Regression trained on 2,400 soil &amp; microclimate telemetry rows
                      </p>
                    </div>
                  </div>
                </div>

                {/* Quick Presets */}
                <div>
                  <p className="text-xs font-medium text-slate-600 mb-1.5">
                    Load realistic site scenario:
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {SENSOR_PRESETS.map((preset) => (
                      <button
                        key={preset.name}
                        type="button"
                        onClick={() => setSensorInput(preset.values)}
                        className="text-xs px-2.5 py-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-sky-50 hover:border-sky-300 text-slate-700 transition"
                      >
                        {preset.name}
                      </button>
                    ))}
                  </div>
                </div>

                {/* Sensor Sliders */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
                  {SENSOR_FIELDS.map((field) => (
                    <div
                      key={field.key}
                      className="rounded-xl border border-slate-200 bg-slate-50/70 p-3"
                    >
                      <div className="flex items-center justify-between text-xs mb-1.5">
                        <span className="font-medium text-slate-700">{field.label}</span>
                        <span className="font-mono font-semibold text-slate-900">
                          {sensorInput[field.key]} {field.unit}
                        </span>
                      </div>
                      <input
                        type="range"
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        value={sensorInput[field.key]}
                        onChange={(e) =>
                          handleSensorChange(field.key, parseFloat(e.target.value))
                        }
                        className="w-full accent-emerald-700 cursor-pointer"
                      />
                    </div>
                  ))}
                </div>

                {/* Sensor Prediction */}
                {sensorPrediction && sensorInfo && (
                  <div className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <span className="text-xs text-slate-500">Predicted Site Risk</span>
                        <h4 className="font-bold text-slate-900">{sensorInfo.title}</h4>
                      </div>
                      <span
                        className={`text-xs font-semibold px-2.5 py-1 rounded-full border ${severityBadgeClasses(
                          sensorInfo.severity
                        )}`}
                      >
                        {sensorInfo.severity} • {(sensorPrediction.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-xs text-slate-600">{sensorInfo.summary}</p>
                    <div className="space-y-1.5 pt-1">
                      {sensorPrediction.probabilities.map((p) => (
                        <div key={p.label} className="flex items-center gap-2 text-xs">
                          <span className="w-44 truncate text-slate-700">{p.label}</span>
                          <div className="flex-1 h-2 bg-slate-200 rounded-full overflow-hidden">
                            <div
                              className="h-full bg-sky-600 rounded-full transition-all"
                              style={{ width: `${Math.round(p.probability * 100)}%` }}
                            />
                          </div>
                          <span className="w-12 text-right font-mono text-slate-700">
                            {(p.probability * 100).toFixed(1)}%
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </section>
            </div>
          </>
        )}

        {activeTab === "metrics" && (
          <div className="space-y-6">
            {/* Summary Cards */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="rounded-2xl bg-white border border-slate-200 p-4 shadow-sm">
                <p className="text-xs text-slate-500">Sensor Dataset</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">
                  {trainingSummary.sensor_pipeline.dataset_rows.toLocaleString()} rows
                </p>
                <p className="text-xs text-emerald-700 mt-1">
                  80/20 split ({trainingSummary.sensor_pipeline.train_rows} train /{" "}
                  {trainingSummary.sensor_pipeline.test_rows} test)
                </p>
              </div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4 shadow-sm">
                <p className="text-xs text-slate-500">Crop Image Dataset</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">
                  {trainingSummary.image_pipeline.dataset_images.toLocaleString()} images
                </p>
                <p className="text-xs text-emerald-700 mt-1">
                  80/20 split ({trainingSummary.image_pipeline.train_images} train /{" "}
                  {trainingSummary.image_pipeline.test_images} test)
                </p>
              </div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4 shadow-sm">
                <p className="text-xs text-slate-500">Best Sensor Benchmark</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">
                  {(
                    Math.max(
                      ...trainingSummary.sensor_pipeline.models.map((m) => m.accuracy)
                    ) * 100
                  ).toFixed(1)}
                  %
                </p>
                <p className="text-xs text-slate-600 mt-1">
                  Top: {trainingSummary.sensor_pipeline.best_model}
                </p>
              </div>
              <div className="rounded-2xl bg-white border border-slate-200 p-4 shadow-sm">
                <p className="text-xs text-slate-500">Best Image Benchmark</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">
                  {(
                    Math.max(
                      ...trainingSummary.image_pipeline.models.map((m) => m.accuracy)
                    ) * 100
                  ).toFixed(1)}
                  %
                </p>
                <p className="text-xs text-slate-600 mt-1">
                  Top: {trainingSummary.image_pipeline.best_model}
                </p>
              </div>
            </div>

            {trainingSummary.image_pipeline.cnn_details && (
              <section className="rounded-2xl bg-white border border-emerald-200/80 p-5 shadow-sm">
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div>
                    <span className="text-xs font-semibold uppercase tracking-wider text-emerald-700">
                      Deep Learning Vision Model (Active)
                    </span>
                    <h3 className="text-lg font-bold text-slate-900 mt-0.5">
                      PyTorch Conv2D CNN + Class Activation Map (CAM)
                    </h3>
                    <p className="text-xs text-slate-600 mt-1 font-mono">
                      {trainingSummary.image_pipeline.cnn_details.architecture}
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-3 text-center">
                    <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-3.5 py-2">
                      <div className="text-[10px] text-emerald-700 uppercase">Test Acc</div>
                      <div className="text-base font-bold text-emerald-900">
                        {(trainingSummary.image_pipeline.cnn_details.accuracy * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2">
                      <div className="text-[10px] text-slate-500 uppercase">Macro F1</div>
                      <div className="text-base font-bold text-slate-900">
                        {(trainingSummary.image_pipeline.cnn_details.f1_macro * 100).toFixed(2)}%
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2">
                      <div className="text-[10px] text-slate-500 uppercase">Parameters</div>
                      <div className="text-base font-bold text-slate-900">
                        {trainingSummary.image_pipeline.cnn_details.parameter_count.toLocaleString()}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2">
                      <div className="text-[10px] text-slate-500 uppercase">Epochs</div>
                      <div className="text-base font-bold text-slate-900">
                        {trainingSummary.image_pipeline.cnn_details.epochs}
                      </div>
                    </div>
                  </div>
                </div>
              </section>
            )}

            {/* Model Comparison Tables */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {[
                {
                  title: "Site Sensor Model Comparison",
                  rows: trainingSummary.sensor_pipeline.models,
                  importances: trainingSummary.sensor_pipeline.feature_importances,
                },
                {
                  title: "Crop Vision Model Comparison",
                  rows: trainingSummary.image_pipeline.models,
                  importances: trainingSummary.image_pipeline.feature_importances,
                },
              ].map((block) => (
                <section
                  key={block.title}
                  className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm space-y-5"
                >
                  <h3 className="font-semibold text-slate-900">{block.title}</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-sm text-left">
                      <thead>
                        <tr className="border-b border-slate-200 text-xs text-slate-500">
                          <th className="py-2 pr-3">Algorithm</th>
                          <th className="py-2 px-2">Accuracy</th>
                          <th className="py-2 px-2">Precision</th>
                          <th className="py-2 px-2">Recall</th>
                          <th className="py-2 pl-2">Macro F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {block.rows.map((r) => (
                          <tr key={r.name} className="border-b border-slate-100">
                            <td className="py-2.5 pr-3 font-medium text-slate-800">
                              {r.name}
                            </td>
                            <td className="py-2.5 px-2 font-mono">
                              {(r.accuracy * 100).toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-2 font-mono">
                              {(r.precision_macro * 100).toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-2 font-mono">
                              {(r.recall_macro * 100).toFixed(2)}%
                            </td>
                            <td className="py-2.5 pl-2 font-mono font-semibold text-emerald-700">
                              {(r.f1_macro * 100).toFixed(2)}%
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <div>
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-2.5">
                      Random Forest Feature Importance
                    </h4>
                    <div className="space-y-1.5">
                      {Object.entries(block.importances)
                        .sort((a, b) => b[1] - a[1])
                        .slice(0, 8)
                        .map(([feat, imp]) => (
                          <div key={feat} className="flex items-center gap-2 text-xs">
                            <span className="w-36 truncate font-mono text-slate-700">
                              {feat}
                            </span>
                            <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                              <div
                                className="h-full bg-emerald-600 rounded-full"
                                style={{ width: `${Math.min(100, Math.round(imp * 250))}%` }}
                              />
                            </div>
                            <span className="w-12 text-right font-mono text-slate-600">
                              {(imp * 100).toFixed(1)}%
                            </span>
                          </div>
                        ))}
                    </div>
                  </div>
                </section>
              ))}
            </div>

            {/* Confusion Matrices */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {[
                {
                  title: "Sensor Test Set Confusion Matrix (480 samples)",
                  classes: trainingSummary.sensor_pipeline.classes,
                  matrix: trainingSummary.sensor_pipeline.confusion_matrix,
                },
                {
                  title: "Image Test Set Confusion Matrix (180 samples)",
                  classes: trainingSummary.image_pipeline.classes,
                  matrix:
                    trainingSummary.image_pipeline.cnn_details?.confusion_matrix ??
                    trainingSummary.image_pipeline.confusion_matrix,
                },
              ].map((cm) => (
                <section
                  key={cm.title}
                  className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm overflow-x-auto"
                >
                  <h3 className="font-semibold text-slate-900 mb-3">{cm.title}</h3>
                  <table className="text-xs border-collapse w-full">
                    <thead>
                      <tr>
                        <th className="p-2 text-left text-slate-500">True \ Pred</th>
                        {cm.classes.map((c) => (
                          <th key={c} className="p-2 text-center text-slate-600 font-medium">
                            {formatClassLabel(c).split(" ")[0]}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {cm.matrix.map((row, i) => (
                        <tr key={cm.classes[i]} className="border-t border-slate-100">
                          <td className="p-2 font-medium text-slate-700 whitespace-nowrap">
                            {formatClassLabel(cm.classes[i])}
                          </td>
                          {row.map((val, j) => (
                            <td
                              key={`${i}-${j}`}
                              className={`p-2 text-center font-mono rounded ${
                                i === j
                                  ? "bg-emerald-100 text-emerald-900 font-bold"
                                  : val > 0
                                  ? "bg-amber-50 text-amber-800"
                                  : "text-slate-400"
                              }`}
                            >
                              {val}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              ))}
            </div>
          </div>
        )}

        {activeTab === "pipeline" && (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <section className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 text-emerald-800 font-semibold">
                <Cpu className="h-5 w-5" />
                <h3>1. Dataset &amp; Feature Engineering (Python)</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                The training pipeline in <code className="bg-slate-100 px-1.5 py-0.5 rounded">ml/generate_datasets.py</code>{" "}
                builds two labeled agricultural datasets: 2,400 multi-sensor site telemetry
                records across 6 field problem classes and 900 labeled crop foliage images across
                5 visual health classes.
              </p>
              <p className="text-sm text-slate-600 leading-relaxed">
                For computer vision, <code className="bg-slate-100 px-1.5 py-0.5 rounded">ml/image_features.py</code>{" "}
                extracts 16 domain features including Excess Green Index (ExG), Green-Red
                Vegetation Index (GRVI), VARI, chlorosis yellowing ratio, necrotic dark spot
                ratio, and edge density.
              </p>
            </section>

            <section className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 text-sky-800 font-semibold">
                <Droplets className="h-5 w-5" />
                <h3>2. Model Training &amp; Comparison (scikit-learn)</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                <code className="bg-slate-100 px-1.5 py-0.5 rounded">ml/train_models.py</code>{" "}
                performs an 80/20 stratified train/test split and benchmarks Decision Trees,
                Logistic Regression, Multi-Layer Perceptron Neural Networks, and Random Forest
                ensembles.
              </p>
              <p className="text-sm text-slate-600 leading-relaxed">
                Evaluation metrics (Accuracy, Precision, Recall, Macro-F1, and Confusion Matrices)
                are saved to <code className="bg-slate-100 px-1.5 py-0.5 rounded">public/metrics/training_summary.json</code>{" "}
                and matplotlib charts are saved to <code className="bg-slate-100 px-1.5 py-0.5 rounded">ml/artifacts/</code>.
              </p>
            </section>

            <section className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 text-purple-800 font-semibold">
                <ShieldAlert className="h-5 w-5" />
                <h3>3. Portable JSON Tree Inference on Vercel</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                Trained 40-tree Random Forest models are exported into compact JSON decision trees
                (<code className="bg-slate-100 px-1.5 py-0.5 rounded">public/models/</code>). The
                Next.js API route <code className="bg-slate-100 px-1.5 py-0.5 rounded">/api/diagnose</code>{" "}
                evaluates incoming image feature vectors and sensor telemetry with zero heavy Python
                binary overhead, staying well below Vercel serverless size limits.
              </p>
            </section>

            <section className="rounded-2xl bg-white border border-slate-200 p-5 shadow-sm space-y-3">
              <div className="flex items-center gap-2 text-amber-800 font-semibold">
                <GitBranch className="h-5 w-5" />
                <h3>4. GitHub &amp; Vercel Deployment Workflow</h3>
              </div>
              <p className="text-sm text-slate-600 leading-relaxed">
                Push the repository to GitHub and connect it to Vercel for automatic builds on
                every commit. Every deployment serves both the interactive React dashboard and
                the live <code className="bg-slate-100 px-1.5 py-0.5 rounded">/api/diagnose</code>{" "}
                ML inference endpoint.
              </p>
            </section>
          </div>
        )}
      </main>
    </div>
  );
}
