export interface DecisionTreeJson {
  children_left: number[];
  children_right: number[];
  feature: number[];
  threshold: number[];
  value: number[][];
}

export interface LogisticRegressionModel {
  model_type: "LogisticRegression";
  features: string[];
  classes: string[];
  feature_importances: Record<string, number>;
  scaler_mean: number[];
  scaler_scale: number[];
  coef: number[][];
  intercept: number[];
}

export interface MLPClassifierModel {
  model_type: "MLPClassifier";
  activation: string;
  features: string[];
  classes: string[];
  feature_importances: Record<string, number>;
  scaler_mean: number[];
  scaler_scale: number[];
  coefs: number[][][];
  intercepts: number[][];
}

export interface RandomForestModel {
  model_type: "RandomForestClassifier";
  n_estimators: number;
  features: string[];
  classes: string[];
  feature_importances: Record<string, number>;
  trees: DecisionTreeJson[];
}

export type ExportedMLModel =
  | LogisticRegressionModel
  | MLPClassifierModel
  | RandomForestModel;

export interface ClassProbability {
  label: string;
  probability: number;
}

export interface ModelPrediction {
  predictedClass: string;
  confidence: number;
  probabilities: ClassProbability[];
}

export interface SensorInput {
  soil_moisture: number;
  soil_ph: number;
  nitrogen_ppm: number;
  phosphorus_ppm: number;
  potassium_ppm: number;
  temperature_c: number;
  humidity_pct: number;
  rainfall_mm: number;
}

export interface DiagnosisInfo {
  title: string;
  severity: "Optimal" | "Moderate" | "High" | "Critical";
  summary: string;
  causes: string;
  actions: string[];
}

export interface ModelComparisonRow {
  name: string;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
}

export interface TrainingSummary {
  sensor_pipeline: {
    dataset_rows: number;
    train_rows: number;
    test_rows: number;
    features: string[];
    classes: string[];
    models: ModelComparisonRow[];
    best_model: string;
    feature_importances: Record<string, number>;
    confusion_matrix: number[][];
  };
  image_pipeline: {
    dataset_images: number;
    train_images: number;
    test_images: number;
    features: string[];
    classes: string[];
    models: ModelComparisonRow[];
    best_model: string;
    feature_importances: Record<string, number>;
    confusion_matrix: number[][];
    cnn_details?: {
      architecture: string;
      input_size: number;
      parameter_count: number;
      epochs: number;
      accuracy: number;
      f1_macro: number;
      confusion_matrix: number[][];
      history: {
        epoch: number;
        train_loss: number;
        train_acc: number;
        test_acc: number;
      }[];
    };
  };
}

export const DIAGNOSIS_KB: Record<string, DiagnosisInfo> = {
  // Sensor classes
  Healthy: {
    title: "Healthy Site Conditions",
    severity: "Optimal",
    summary: "Soil moisture, pH, NPK nutrients, and microclimate are within optimal agricultural ranges.",
    causes: "Balanced irrigation, fertile soil chemistry, and low disease/pest pressure.",
    actions: [
      "Maintain current drip or scheduled irrigation intervals.",
      "Continue routine weekly soil and leaf scouting.",
      "Log baseline readings for seasonal yield benchmarking.",
    ],
  },
  "Drought Stress": {
    title: "Drought & Moisture Deficit",
    severity: "Critical",
    summary: "Critically low soil moisture combined with high temperature and low recent rainfall.",
    causes: "Insufficient irrigation, prolonged dry spell, or high evapotranspiration.",
    actions: [
      "Initiate immediate deep-root irrigation during early morning or late evening.",
      "Apply organic mulch around crop rows to reduce surface evaporation.",
      "Pause high-salt synthetic fertilization until soil moisture recovers.",
    ],
  },
  "Waterlogging Risk": {
    title: "Waterlogging & Root Hypoxia Risk",
    severity: "High",
    summary: "Excessive soil saturation and heavy rainfall risk suffocating crop roots and triggering root rot.",
    causes: "Over-irrigation, poor field drainage, or heavy consecutive rainfall.",
    actions: [
      "Halt all scheduled irrigation immediately and inspect drainage trenches.",
      "Clear blocked runoff channels or install temporary surface drainage furrows.",
      "Monitor lower stems for Pythium/Phytophthora root rot once soil drains.",
    ],
  },
  "Nutrient Deficiency": {
    title: "Soil Nutrient & pH Imbalance",
    severity: "High",
    summary: "Depleted Nitrogen, Phosphorus, or Potassium levels—often compounded by sub-optimal soil pH.",
    causes: "Soil nutrient exhaustion, leaching from rain, or pH locking out mineral uptake.",
    actions: [
      "Perform targeted NPK side-dressing based on crop growth stage.",
      "Adjust soil pH toward 6.2–6.8 (agricultural lime if acidic, elemental sulfur if alkaline).",
      "Incorporate compost or slow-release organic fertilizer to stabilize retention.",
    ],
  },
  "Fungal Blight Risk": {
    title: "High Fungal & Blight Risk",
    severity: "High",
    summary: "Sustained high humidity with wet soil creates ideal conditions for fungal spores and leaf blight.",
    causes: "High canopy humidity (>80%), warm temperatures, and prolonged leaf wetness.",
    actions: [
      "Switch from overhead sprinklers to drip irrigation to keep foliage dry.",
      "Prune dense lower foliage to increase airflow across plant rows.",
      "Apply preventive copper-based or approved biological fungicide if lesions appear.",
    ],
  },
  "Pest Infestation Risk": {
    title: "Elevated Pest Infestation Risk",
    severity: "Moderate",
    summary: "Warm conditions with high foliar nitrogen often attract sap-sucking and chewing insects.",
    causes: "High nitrogen flush combined with warm dry-to-moderate weather favoring pest reproduction.",
    actions: [
      "Deploy yellow/blue sticky traps and inspect leaf undersides for aphids, mites, or larvae.",
      "Avoid excess nitrogen top-dressing that produces overly soft pest-prone shoots.",
      "Introduce beneficial predators or targeted neem-oil IPM treatment if thresholds are exceeded.",
    ],
  },

  // Image classes
  healthy_crop: {
    title: "Healthy Crop Foliage",
    severity: "Optimal",
    summary: "Strong green canopy index (ExG) with uniform pigmentation and intact leaf surfaces.",
    causes: "Active chlorophyll synthesis with no significant necrotic lesions, chlorosis, or chewing marks.",
    actions: [
      "Keep regular scouting cadence across neighboring field blocks.",
      "Maintain balanced nutrition and moisture schedule.",
      "Capture reference images for longitudinal crop health tracking.",
    ],
  },
  leaf_blight_fungal: {
    title: "Leaf Blight / Fungal Spot Infection",
    severity: "Critical",
    summary: "Detected dark necrotic lesions surrounded by chlorotic halos characteristic of fungal/bacterial blight.",
    causes: "Pathogen spread (e.g., Alternaria, Cercospora, or Phytophthora) driven by humid microclimates.",
    actions: [
      "Isolate and safely remove heavily infected leaves to reduce spore load.",
      "Apply targeted fungicide/bactericide per local extension guidelines.",
      "Avoid working in wet rows to prevent mechanical pathogen transfer.",
    ],
  },
  nutrient_deficiency_chlorosis: {
    title: "Foliar Chlorosis (Nutrient Deficiency)",
    severity: "High",
    summary: "Widespread yellowing and reduced Excess Green Index point to Nitrogen, Magnesium, or Iron deficiency.",
    causes: "Insufficient mobile/immobile nutrients or root uptake restriction from pH/compaction.",
    actions: [
      "Apply foliar urea/micronutrient spray for rapid green-up recovery.",
      "Verify soil pH and root-zone NPK levels before bulk fertilization.",
      "Inspect roots to confirm yellowing is not secondary to root damage.",
    ],
  },
  pest_damage: {
    title: "Physical Pest Feeding Damage",
    severity: "High",
    summary: "High edge contrast and perforated leaf regions indicate caterpillar, beetle, or weevil chewing.",
    causes: "Active herbivorous insect feeding on foliage.",
    actions: [
      "Scout crops at dusk/dawn to identify the specific pest species and life stage.",
      "Use targeted Bt (Bacillus thuringiensis) or neem-based biopesticide for caterpillars/beetles.",
      "Remove weed hosts along field borders that harbor pest populations.",
    ],
  },
  drought_wilting: {
    title: "Wilting & Desiccation Stress",
    severity: "Critical",
    summary: "Pale, dry brownish-tan foliage and low greenness index indicate severe moisture loss or scorch.",
    causes: "Prolonged water deficit, heatwave stress, or vascular transport blockage.",
    actions: [
      "Irrigate root zone promptly and verify drip emitters or lines are not clogged.",
      "Provide temporary shade netting for sensitive seedlings if heat exceeds 35°C.",
      "Check stem bases to rule out vascular wilt pathogens.",
    ],
  },
};

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => v / Math.max(sum, 1e-12));
}

export function predictModel(
  model: ExportedMLModel,
  featureVector: number[]
): ModelPrediction {
  let rawProbs: number[];

  if (model.model_type === "LogisticRegression") {
    const z = featureVector.map(
      (v, i) => (v - model.scaler_mean[i]) / Math.max(model.scaler_scale[i], 1e-9)
    );
    const logits = model.coef.map(
      (row, cIdx) =>
        row.reduce((sum, w, fIdx) => sum + w * z[fIdx], 0) +
        model.intercept[cIdx]
    );
    rawProbs = softmax(logits);
  } else if (model.model_type === "MLPClassifier") {
    let act = featureVector.map(
      (v, i) => (v - model.scaler_mean[i]) / Math.max(model.scaler_scale[i], 1e-9)
    );
    for (let layer = 0; layer < model.coefs.length; layer++) {
      const weights = model.coefs[layer];
      const bias = model.intercepts[layer];
      const next = new Array<number>(bias.length).fill(0);
      for (let j = 0; j < bias.length; j++) {
        let sum = bias[j];
        for (let i = 0; i < act.length; i++) {
          sum += act[i] * weights[i][j];
        }
        next[j] = layer < model.coefs.length - 1 ? Math.max(0, sum) : sum;
      }
      act = next;
    }
    rawProbs = softmax(act);
  } else {
    const nClasses = model.classes.length;
    const probs = new Array<number>(nClasses).fill(0);

    for (const tree of model.trees) {
      let node = 0;
      while (tree.children_left[node] !== -1) {
        const featIdx = tree.feature[node];
        const threshold = tree.threshold[node];
        if (featureVector[featIdx] <= threshold) {
          node = tree.children_left[node];
        } else {
          node = tree.children_right[node];
        }
      }
      const leafProbs = tree.value[node];
      for (let i = 0; i < nClasses; i++) {
        probs[i] += leafProbs[i];
      }
    }
    const nTrees = Math.max(model.trees.length, 1);
    rawProbs = probs.map((p) => p / nTrees);
  }

  const probabilities: ClassProbability[] = model.classes
    .map((label, idx) => ({
      label,
      probability: Number(rawProbs[idx].toFixed(4)),
    }))
    .sort((a, b) => b.probability - a.probability);

  return {
    predictedClass: probabilities[0].label,
    confidence: probabilities[0].probability,
    probabilities,
  };
}

export function sensorInputToVector(input: SensorInput): number[] {
  return [
    input.soil_moisture,
    input.soil_ph,
    input.nitrogen_ppm,
    input.phosphorus_ppm,
    input.potassium_ppm,
    input.temperature_c,
    input.humidity_pct,
    input.rainfall_mm,
  ];
}

export function formatClassLabel(raw: string): string {
  return raw
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export interface CombinedAssessment {
  healthScore: number;
  overallStatus: "Healthy" | "Attention Needed" | "Action Required" | "Critical Alert";
  primaryFindings: string[];
  actionPlan: string[];
}

export function combineAssessments(
  imagePred: ModelPrediction | null,
  sensorPred: ModelPrediction | null
): CombinedAssessment {
  const penaltyMap: Record<string, number> = {
    Optimal: 0,
    Moderate: 24,
    High: 42,
    Critical: 58,
  };

  let penalty = 0;
  const findings: string[] = [];
  const actions: string[] = [];

  if (imagePred) {
    const info = DIAGNOSIS_KB[imagePred.predictedClass];
    if (info) {
      penalty += penaltyMap[info.severity] * (0.65 + 0.35 * imagePred.confidence);
      findings.push(
        `Vision AI: ${info.title} (${(imagePred.confidence * 100).toFixed(1)}% confidence)`
      );
      if (info.severity !== "Optimal") {
        actions.push(...info.actions.slice(0, 2));
      }
    }
  }

  if (sensorPred) {
    const info = DIAGNOSIS_KB[sensorPred.predictedClass];
    if (info) {
      penalty += penaltyMap[info.severity] * (0.65 + 0.35 * sensorPred.confidence);
      findings.push(
        `Sensor AI: ${info.title} (${(sensorPred.confidence * 100).toFixed(1)}% confidence)`
      );
      if (info.severity !== "Optimal") {
        actions.push(...info.actions.slice(0, 2));
      }
    }
  }

  const divisor = imagePred && sensorPred ? 1.45 : 1.0;
  const healthScore = Math.max(5, Math.min(99, Math.round(100 - penalty / divisor)));

  let overallStatus: CombinedAssessment["overallStatus"] = "Healthy";
  if (healthScore < 45) overallStatus = "Critical Alert";
  else if (healthScore < 68) overallStatus = "Action Required";
  else if (healthScore < 85) overallStatus = "Attention Needed";

  if (actions.length === 0) {
    actions.push(
      "Both visual foliage and field sensors indicate healthy conditions.",
      "Continue standard irrigation and weekly preventive monitoring."
    );
  }

  return {
    healthScore,
    overallStatus,
    primaryFindings: findings,
    actionPlan: Array.from(new Set(actions)).slice(0, 4),
  };
}
