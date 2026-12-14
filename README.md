# AgriSite AI — Agricultural Site Problem Detection

An **Introduction to AI** full-stack machine learning project that detects problems in agricultural sites using **two complementary AI models**:

1. **Crop & Foliage Vision Model** (`RandomForestClassifier` trained on 900 labeled crop images across 5 classes using 16 agronomic computer-vision features such as Excess Green Index `ExG`, `GRVI`, `VARI`, chlorosis ratio, necrotic spot ratio, and edge density).
2. **Site Sensor & Climate Model** (`RandomForestClassifier` trained on 2,400 field telemetry records across 6 site health & risk classes: `Healthy`, `Drought Stress`, `Waterlogging Risk`, `Nutrient Deficiency`, `Fungal Blight Risk`, and `Pest Infestation Risk`).

Both models are trained and benchmarked in Python (`scikit-learn`), with the highest-accuracy models (`Logistic Regression` at 97.29% for sensors and `Neural Net MLP` at 98.89% for crop vision) exported to compact JSON ([public/models/](public/models/)) and served in production through a **Next.js App Router** application (`/api/diagnose`) deployed on **Vercel**.

**Live Demo:** https://agri-site-ai.vercel.app

---

## Model Benchmarks (80/20 Stratified Split)

### Site Sensor & Climate Pipeline (2,400 rows: 1,920 train / 480 test)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 91.04% | 91.13% | 91.04% | 91.05% |
| Logistic Regression (Exported) | 97.29% | 97.32% | 97.29% | 97.30% |
| Neural Net (MLP) | 96.88% | 96.89% | 96.88% | 96.88% |
| Random Forest | 96.04% | 96.12% | 96.04% | 96.06% |

### Crop Image Vision Pipeline (900 images: 720 train / 180 test)
| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 97.78% | 98.00% | 97.78% | 97.80% |
| Neural Net (MLP, Exported) | 98.89% | 98.95% | 98.89% | 98.90% |
| Random Forest | 97.78% | 97.81% | 97.78% | 97.78% |

Evaluation plots (`model_comparison.png`, `sensor_confusion_matrix.png`, `image_confusion_matrix.png`) are generated in `ml/artifacts/`.

---

## Project Structure

```text
agri-site-ai/
├── data/
│   └── agri_site_sensors.csv          # 2,400-row labeled site sensor dataset
├── ml/
│   ├── image_features.py              # 16 agronomic CV features (matches TS Canvas extractor)
│   ├── generate_datasets.py           # Generates sensor CSV + 900 crop images + UI samples
│   ├── train_models.py                # Trains/benchmarks models & exports JSON + PNG plots
│   ├── verify_export.py               # Verifies exported JSON Random Forest predictions
│   └── artifacts/                     # Confusion matrices & accuracy comparison charts
├── public/
│   ├── models/                        # Portable JSON models (sensor_model.json, image_model.json)
│   ├── metrics/training_summary.json  # Benchmark metrics loaded by the dashboard
│   └── samples/                       # Sample crop images for 1-click testing
├── src/
│   ├── app/api/diagnose/route.ts      # Next.js API endpoint for combined AI diagnosis
│   ├── app/page.tsx                   # Server entry loading training metrics
│   ├── components/AgriDashboard.tsx   # Interactive Vision + Sensor AI UI & Metrics tabs
│   └── lib/                           # TypeScript Random Forest inference & Canvas feature extractor
└── requirements.txt                   # Python ML dependencies
```

---

## Run Locally

### 1. Re-train / Evaluate ML Models (Python)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ml\generate_datasets.py
.\.venv\Scripts\python.exe ml\train_models.py
.\.venv\Scripts\python.exe ml\verify_export.py
```

### 2. Run the Next.js Web App
```powershell
npm.cmd install
npm.cmd run dev
```
Open `http://localhost:3000`.

---

## Push to GitHub & Deploy on Vercel

### 1. Push to Your GitHub Account
Create an empty repository on GitHub (e.g., `agri-site-ai`), then run:
```powershell
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/agri-site-ai.git
git branch -M main
git push -u origin main
```

### 2. Deploy to Vercel
1. Go to [https://vercel.com/new](https://vercel.com/new) and sign in with your GitHub account.
2. Import your `agri-site-ai` repository.
3. Keep the default **Next.js** framework preset and click **Deploy**.
4. Vercel automatically builds the app and exposes both the interactive UI and the `/api/diagnose` serverless endpoint.
