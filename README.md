# MediGuard AI — Multi-Disease Health Prediction Web App

## One-Line Summary
A full-stack Flask web application that lets users run three pre-trained scikit-learn models (Liver, Kidney, Diabetes) through a clean modal-based UI, with optional Gemini AI–generated health guidance (possible causes, precautions, when to seek help) on the result page.

---

## 1. Project Overview
- **Name:** MediGuard AI
- **Type:** End-to-end ML deployment project (ML + Backend + Frontend)
- **Goal:** Give users a single dashboard where they can pick a disease model, enter clinical/lab-style inputs in a popup form, and instantly get a prediction plus an AI-generated explanation.
- **Domain:** Healthcare / Clinical Decision Support (educational, non-diagnostic)
- **Mode of use:** Local Flask dev server (`python app.py`) and production-ready via Gunicorn

## 2. Tech Stack

### Languages & Frameworks
- **Python 3.10**
- **Flask 3.1.3** — routing, templates, form handling, flash messages
- **HTML5, CSS3, Vanilla JavaScript** — frontend
- **Jinja2** — templating (Flask's default engine)

### Machine Learning & Data
- **scikit-learn 1.7.1** — model training and inference
- **NumPy 2.2.6** — numerical arrays, input reshaping
- **pandas 2.2.3** — data wrangling (in notebooks)
- **sciPy 1.15.3** — scientific computing
- **joblib 1.5.1** — model serialization (`.pkl` files)

### AI / LLM Integration
- **google-genai (Gemini AI)** — generates human-readable health analysis (possible reasons, precautions, when to seek help, summary)

### UI / Frontend Libraries (CDN)
- **Bootstrap 5.3.3** — layout, modals, responsive grid
- **Bootstrap Icons 1.11.3**

### Deployment & Config
- **Gunicorn 23.0.0** — production WSGI server
- **python-dotenv** — `.env` based configuration (`SECRET_KEY`, `MODEL_DIR`, `FLASK_DEBUG`)
- **Pillow 11.3.0** — image handling (utility)

## 3. Machine Learning Models (Three Pre-trained Models)

| Model | File | Inputs | Source Notebook | Dataset |
|------|------|--------|-----------------|---------|
| Liver Disease | `models/liver.pkl` | 10 (Age, Bilirubin, Proteins, Enzymes, Gender) | `Liver_Disease_Prediction.ipynb` | `indian_liver_patient.csv` |
| Kidney Disease | `models/kidney.pkl` | 18 (age, bp, lab values, comorbidity flags) | `Kidney_Disease_Prediction.ipynb` | `kidney_disease.csv` |
| Diabetes | `models/diabetes.pkl` | 8 (pregnancies, glucose, BP, insulin, BMI, DPF, age) | `Diabetes_Prediction.ipynb` | `diabetes.csv` |

- All three models are **trained in Jupyter notebooks** (kept inside the repo for reproducibility) and serialized to `.pkl` files for inference.
- Inputs cover numerical lab values, categorical medical history, and binary clinical flags (yes/no, present/absent).
- Output is a binary classification — `0` (no disease detected) or `1` (disease likely detected) — mapped to friendly labels.

## 4. Architecture & Backend Design

### Project Structure
```
disease-prediction/
├── app.py                  # Flask app, model specs, prediction pipeline
├── requirements.txt        # Pinned dependencies
├── instructions.txt        # Setup runbook
├── .gitignore
├── models/                 # Trained scikit-learn pickles
│   ├── diabetes.pkl
│   ├── kidney.pkl
│   └── liver.pkl
├── Python Notebooks/       # Model training notebooks + raw CSVs
│   ├── Diabetes_Prediction.ipynb
│   ├── Kidney_Disease_Prediction.ipynb
│   ├── Liver_Disease_Prediction.ipynb
│   ├── diabetes.csv
│   ├── indian_liver_patient.csv
│   └── kidney_disease.csv
├── static/
│   ├── app.js              # Mobile nav toggle
│   └── style.css           # Custom glass / pill UI theme
└── templates/              # Jinja2 templates
    ├── index.html          # Dashboard
    ├── services.html       # Disease selection + 3 modal forms
    ├── form.html           # Generic form (driven by ModelSpec)
    └── result.html         # Prediction + Gemini AI analysis
```

### Data-Driven Model Configuration
Instead of hardcoding three separate routes, the app defines a **single `MODELS` registry** using `@dataclass`-based specs:

- `FieldSpec` — describes one input field (name, label, kind, placeholder, step, min, options for selects)
- `ModelSpec` — describes one disease model (slug, title, model file, list of fields, positive/negative labels)

This means **adding a fourth disease model requires only adding one entry to the `MODELS` dict** — routes, forms, and validation are all auto-driven from this registry.

### Performance: LRU Model Caching
- `@lru_cache(maxsize=16)` decorates `load_model_pickle` so each `.pkl` is loaded only once per process, then served from memory.
- Includes a defensive `encoding="latin1"` fallback for older pickles, making the loader compatible across pickle versions.

### Prediction Pipeline
- Form data is validated and cast to `float64`.
- Reshaped to `(1, n_features)` for scikit-learn's `model.predict`.
- Output `0/1` is mapped to a human-readable label.
- Errors are caught and surfaced to the user as `flash` messages on the Services page.

### Environment-Based Config
- `SECRET_KEY`, `MODEL_DIR`, `FLASK_DEBUG` are all read from `.env` via `python-dotenv`, with safe defaults — so the app works out of the box but is production-configurable.

### Routes
| Route | Method | Purpose |
|-------|--------|---------|
| `/` | GET | Dashboard / landing page |
| `/services` | GET | Disease selection grid + 3 modal forms |
| `/predict/<slug>` | POST | Run the model for `liver` / `kidney` / `diabetes` |
| 404 handler | — | Custom not-found page rendered with the same template |

## 5. Frontend / UX Features
- **Custom UI theme** in `style.css` (glassmorphism cards, pill-shaped buttons, soft badges, gradient logo).
- **Bootstrap 5 modals** for each disease form — users don't leave the services page to enter inputs.
- **Responsive grid** (`col-md-6 col-lg-4`) for inputs across desktop, tablet, and mobile.
- **Mobile nav toggle** in `app.js` (hamburger menu opens/closes the nav links).
- **Result page** with:
  - Color-coded alert (success / danger) based on prediction
  - Gemini AI section with **Possible Reason, Precautions, When To Seek Medical Help, and Summary** cards
  - Clear medical disclaimer banner
- **Accessibility-friendly**: semantic labels, `aria-label` on toggle and close buttons, `required` validation on every input.

## 6. AI Integration (Gemini)
- The result page conditionally renders an `ai_info` block when Gemini-generated content is available.
- Output is structured into four sections (possible reason, precautions, when-to-seek-help, summary) and rendered into the four UI cards.
- A medical disclaimer is shown alongside the AI analysis to make it clear the output is educational, not a diagnosis.

## 7. Engineering Highlights (for resume bullets)
- Designed a **data-driven model registry** using Python `@dataclass` so that adding a new disease model requires zero route/form code changes — only a new `ModelSpec` entry.
- Implemented an **LRU-cached model loader** with pickle-version fallbacks (`encoding="latin1"`) to keep cold-start fast and resilient to older model files.
- Built a **modular Flask backend** with environment-based config (`python-dotenv`), flash-based validation, and custom 404 handling.
- Trained and serialized **three scikit-learn classification models** (Liver, Kidney, Diabetes) on publicly available medical datasets, keeping the training notebooks in the repo for full reproducibility.
- Integrated **Google's Gemini AI** to transform raw predictions into structured, user-friendly health guidance (causes, precautions, red-flag symptoms, summary) while clearly surfacing a medical disclaimer.
- Built a **responsive, modal-based UI** with Bootstrap 5, a custom glassmorphism theme, mobile-friendly navigation, and accessible form validation.
- Wrote **production-ready packaging** with `gunicorn`, pinned dependencies in `requirements.txt`, and a clean `.gitignore` covering venvs, caches, and secrets.

## 8. How to Run Locally
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py                   # opens on http://127.0.0.1:5000
```

For production:
```bash
gunicorn app:app
```

## 9. What I Personally Built
- **Backend:** Flask app, model specs, prediction pipeline, caching, env config, error handling — all in `app.py`.
- **Frontend:** All four Jinja2 templates, the custom CSS theme, the mobile nav JS.
- **ML:** Trained all three models in the included notebooks and serialized them as `.pkl` files.
- **AI Layer:** Wired Gemini to enrich the result page with structured health analysis.
- **Repo Hygiene:** Pinned `requirements.txt`, `.env`-based secrets, clean `.gitignore`, runbook in `instructions.txt`.

## 10. Key Skills Demonstrated
Python • Flask • scikit-learn • NumPy • pandas • Data Preprocessing • Feature Engineering • Model Serialization (Pickle/Joblib) • HTML5 • CSS3 • JavaScript • Bootstrap 5 • Responsive Web Design • Jinja2 Templating • REST-style Form Handling • Google Gemini API • Environment-based Configuration • Caching (LRU) • Error Handling • Production Deployment (Gunicorn) • Jupyter Notebooks
