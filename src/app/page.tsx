import fs from "node:fs";
import path from "node:path";
import AgriDashboard from "@/components/AgriDashboard";
import { TrainingSummary } from "@/lib/rfInference";

export default function HomePage() {
  const summaryPath = path.join(
    process.cwd(),
    "public",
    "metrics",
    "training_summary.json"
  );
  const raw = fs.readFileSync(summaryPath, "utf-8");
  const trainingSummary = JSON.parse(raw) as TrainingSummary;

  return <AgriDashboard trainingSummary={trainingSummary} />;
}
