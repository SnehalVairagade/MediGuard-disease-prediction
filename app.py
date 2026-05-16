from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from flask import Flask, abort, flash, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "change-this-in-env")
app.config["DEBUG"] = os.getenv("FLASK_DEBUG", "0") == "1"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    label: str
    kind: str = "number"
    placeholder: str = ""
    step: str = "any"
    min_value: str = ""
    options: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    title: str
    subtitle: str
    model_file: str
    fields: tuple[FieldSpec, ...]
    positive_label: str = "Disease likely detected"
    negative_label: str = "No disease detected"


MODELS: dict[str, ModelSpec] = {
    "liver": ModelSpec(
        slug="liver",
        title="Liver Disease Predictor",
        subtitle="Check liver-health related values",
        model_file="liver.pkl",
        fields=(
            FieldSpec("Age", "Age", placeholder="e.g. 45", step="1", min_value="0"),
            FieldSpec("Total_Bilirubin", "Total_Bilirubin", placeholder="e.g. 1.2", step="0.01", min_value="0"),
            FieldSpec("Direct_Bilirubin", "Direct_Bilirubin", placeholder="e.g. 0.3", step="0.01", min_value="0"),
            FieldSpec("Alkaline_Phosphotase", "Alkaline_Phosphotase", placeholder="e.g. 180", step="0.1", min_value="0"),
            FieldSpec("Alamine_Aminotransferase", "Alamine_Aminotransferase", placeholder="e.g. 35", step="0.1", min_value="0"),
            FieldSpec("Aspartate_Aminotransferase", "Aspartate_Aminotransferase", placeholder="e.g. 40", step="0.1", min_value="0"),
            FieldSpec("Total_Protiens", "Total_Protiens", placeholder="e.g. 6.8", step="0.01", min_value="0"),
            FieldSpec("Albumin", "Albumin", placeholder="e.g. 3.5", step="0.01", min_value="0"),
            FieldSpec("Albumin_and_Globulin_Ratio", "Albumin_and_Globulin_Ratio", placeholder="e.g. 1.1", step="0.01", min_value="0"),
            FieldSpec("Gender_Male", "Gender_Male", kind="select", options=(("1", "Male"), ("0", "Female"))),
        ),
    ),
    "kidney": ModelSpec(
        slug="kidney",
        title="Kidney Disease Predictor",
        subtitle="Check kidney-health related values",
        model_file="kidney.pkl",
        fields=(
            FieldSpec("age", "age", placeholder="e.g. 50", step="1", min_value="0"),
            FieldSpec("bp", "bp", placeholder="e.g. 80", step="0.1", min_value="0"),
            FieldSpec("al", "al", kind="select", options=tuple((str(i), str(i)) for i in range(6))),
            FieldSpec("su", "su", kind="select", options=tuple((str(i), str(i)) for i in range(6))),
            FieldSpec("rbc", "rbc", kind="select", options=(("0", "Normal"), ("1", "Abnormal"))),
            FieldSpec("pc", "pc", kind="select", options=(("0", "Normal"), ("1", "Abnormal"))),
            FieldSpec("pcc", "pcc", kind="select", options=(("0", "Not present"), ("1", "Present"))),
            FieldSpec("ba", "ba", kind="select", options=(("0", "Not present"), ("1", "Present"))),
            FieldSpec("bgr", "bgr", placeholder="e.g. 120", step="0.1", min_value="0"),
            FieldSpec("bu", "bu", placeholder="e.g. 40", step="0.1", min_value="0"),
            FieldSpec("sc", "sc", placeholder="e.g. 1.2", step="0.01", min_value="0"),
            FieldSpec("pot", "pot", placeholder="e.g. 4.5", step="0.01", min_value="0"),
            FieldSpec("wc", "wc", placeholder="e.g. 7800", step="1", min_value="0"),
            FieldSpec("htn", "htn", kind="select", options=(("0", "No"), ("1", "Yes"))),
            FieldSpec("dm", "dm", kind="select", options=(("0", "No"), ("1", "Yes"))),
            FieldSpec("cad", "cad", kind="select", options=(("0", "No"), ("1", "Yes"))),
            FieldSpec("pe", "pe", kind="select", options=(("0", "No"), ("1", "Yes"))),
            FieldSpec("ane", "ane", kind="select", options=(("0", "No"), ("1", "Yes"))),
        ),
    ),
    "diabetes": ModelSpec(
        slug="diabetes",
        title="Diabetes Predictor",
        subtitle="Check diabetes-related values",
        model_file="diabetes.pkl",
        fields=(
            FieldSpec("pregnancies", "pregnancies", placeholder="Number of pregnancies", step="1", min_value="0"),
            FieldSpec("glucose", "glucose", placeholder="Glucose level", step="0.1", min_value="0"),
            FieldSpec("bloodpressure", "bloodpressure", placeholder="Blood pressure", step="0.1", min_value="0"),
            FieldSpec("skinthickness", "skinthickness", placeholder="Skin thickness", step="0.1", min_value="0"),
            FieldSpec("insulin", "insulin", placeholder="Insulin level", step="0.1", min_value="0"),
            FieldSpec("bmi", "bmi", placeholder="Body Mass Index", step="0.01", min_value="0"),
            FieldSpec("dpf", "dpf", placeholder="Diabetes Pedigree Function", step="0.001", min_value="0"),
            FieldSpec("age", "age", placeholder="Age", step="1", min_value="0"),
        ),
    ),
}


@lru_cache(maxsize=16)
def load_model_pickle(name: str):
    path = MODEL_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    with open(path, "rb") as f:
        try:
            return pickle.load(f)
        except Exception:
            f.seek(0)
            return pickle.load(f, encoding="latin1")


def convert_value(raw: str, field: FieldSpec) -> float:
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"Missing value for {field.name}")
    return float(raw)


def predict_from_form(spec: ModelSpec, form_data: dict[str, str]):
    values = [convert_value(form_data.get(field.name), field) for field in spec.fields]
    x = np.asarray(values, dtype=np.float64).reshape(1, -1)
    model = load_model_pickle(spec.model_file)
    raw = model.predict(x)
    pred = int(np.ravel(raw)[0])
    label = spec.negative_label if pred == 0 else spec.positive_label
    return pred, label


@app.context_processor
def inject_globals():
    return {"models": MODELS}


@app.route("/")
def dashboard():
    return render_template("index.html", title="MediGuard AI")


@app.route("/services")
def services():
    return render_template("services.html", title="Services")


@app.route("/predict/<slug>", methods=["POST"])
def predict_page(slug: str):
    spec = MODELS.get(slug)
    if spec is None:
        abort(404)

    try:
        pred, label = predict_from_form(spec, request.form.to_dict())
        return render_template(
            "result.html",
            title=spec.title,
            pred=pred,
            label=label,
            risk_class="danger" if pred == 1 else "success",
            back_url=url_for("services"),
        )
    except Exception as exc:
        flash(f"Please enter valid values for every field. ({exc})", "danger")
        return redirect(url_for("services") + f"#{slug}")


@app.errorhandler(404)
def not_found(_):
    return render_template(
        "result.html",
        title="Page not found",
        pred=0,
        label="The requested page does not exist.",
        risk_class="secondary",
        back_url=url_for("services"),
    ), 404


if __name__ == "__main__":
    app.run(debug=app.config["DEBUG"])