
"""
Description-Based Project Generator
-----------------------------------
Generates a standalone ML project from PipelineBuilder output.

Supported:
- Tabular classification
- Tabular regression

Manual Mode is not affected.
"""

from pathlib import Path
import json
import re
import shutil
import textwrap

from rich.console import Console

console = Console()


# ============================================================
# GENERATED PROJECT DEPENDENCIES
# ============================================================

REQUIREMENTS = """streamlit
pandas
numpy
scikit-learn
joblib
"""


# ============================================================
# GENERATED STREAMLIT APPLICATION
# ============================================================

APP_TEMPLATE = r'''
import os
import sys
import subprocess
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

if (
    __name__ == "__main__"
    and os.environ.get("ARCHFORGE_STREAMLIT_CHILD") != "1"
):
    env = os.environ.copy()
    env["ARCHFORGE_STREAMLIT_CHILD"] = "1"

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(Path(__file__).resolve()),
        "--server.address",
        "localhost",
        "--server.port",
        "8501",
    ]

    raise SystemExit(
        subprocess.call(
            command,
            cwd=str(PROJECT_DIR),
            env=env,
        )
    )


import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


PROJECT_NAME = __PROJECT_NAME__
TASK = __TASK__
MODEL_IDS = __MODEL_IDS__

DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "best_model.joblib"
COMPARISON_PATH = ARTIFACT_DIR / "model_comparison.csv"

DATA_DIR.mkdir(exist_ok=True)
ARTIFACT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title=PROJECT_NAME,
    page_icon="📊",
    layout="wide",
)

st.title(PROJECT_NAME)
st.caption(f"Task: {TASK.replace('_', ' ').title()}")


# ============================================================
# MODEL FACTORY
# ============================================================

def get_model(model_id):

    if model_id == "linear_regression" and TASK == "regression":
        return LinearRegression()

    if model_id == "logistic_regression" and TASK == "classification":
        return LogisticRegression(max_iter=2000)

    if model_id == "decision_tree":
        if TASK == "classification":
            return DecisionTreeClassifier(random_state=42)
        return DecisionTreeRegressor(random_state=42)

    if model_id == "random_forest":
        if TASK == "classification":
            return RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            )
        return RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )

    if model_id in (
        "support_vector_classifier",
        "support_vector_machine",
    ):
        if TASK == "classification":
            return SVC()

    if model_id == "support_vector_regression":
        if TASK == "regression":
            return SVR()

    if model_id == "knn":
        if TASK == "classification":
            return KNeighborsClassifier()
        return KNeighborsRegressor()

    if model_id == "gradient_boosting":
        if TASK == "classification":
            return GradientBoostingClassifier(random_state=42)
        return GradientBoostingRegressor(random_state=42)

    return None


# ============================================================
# PREPROCESSING
# ============================================================

def build_pipeline(model, X):

    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No usable feature columns were found.")

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model),
    ])


# ============================================================
# DATASET
# ============================================================

st.header("1. Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"],
)

default_dataset = DATA_DIR / "dataset.csv"

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif default_dataset.exists():
        df = pd.read_csv(default_dataset)
        st.info("Using the dataset included with this project.")
    else:
        st.info("Upload a CSV file to begin.")
        st.stop()

except Exception as error:
    st.error(f"Dataset could not be loaded: {error}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

if len(df.columns) < 2:
    st.error("The dataset must contain at least two columns.")
    st.stop()

if not df.columns.is_unique:
    st.error("The dataset contains duplicate column names.")
    st.stop()

st.write(f"Rows: {len(df)} | Columns: {len(df.columns)}")
st.dataframe(df.head(10), use_container_width=True)


# ============================================================
# TARGET AND FEATURES
# ============================================================

st.header("2. Configure Dataset")

target_column = st.selectbox(
    "Select target column",
    options=df.columns.tolist(),
)

feature_options = [
    column for column in df.columns
    if column != target_column
]

selected_features = st.multiselect(
    "Select feature columns",
    options=feature_options,
    default=feature_options,
)

if not selected_features:
    st.warning("Select at least one feature column.")
    st.stop()

X = df[selected_features].copy()
y = df[target_column].copy()

valid_target = y.notna()
X = X.loc[valid_target]
y = y.loc[valid_target]

if TASK == "regression":
    y = pd.to_numeric(y, errors="coerce")
    valid_target = y.notna()
    X = X.loc[valid_target]
    y = y.loc[valid_target]

elif TASK == "classification":
    y = y.astype(str)

    if y.nunique() < 2:
        st.error("Classification requires at least two target classes.")
        st.stop()

else:
    st.error(f"Unsupported task: {TASK}")
    st.stop()

if len(X) < 5:
    st.error("At least five valid rows are required.")
    st.stop()

if X.empty:
    st.error("No valid training rows remain after target validation.")
    st.stop()

st.write(f"Valid rows available: {len(X)}")


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

st.header("3. Training Configuration")

test_percentage = st.slider(
    "Test dataset percentage",
    min_value=10,
    max_value=40,
    value=20,
)

train_button = st.button(
    "Train and Compare Models",
    type="primary",
)


# ============================================================
# TRAINING AND EVALUATION
# ============================================================

if train_button:

    try:
        stratify_values = None

        if TASK == "classification":
            class_counts = y.value_counts()

            if class_counts.min() < 2:
                st.error(
                    "Every class needs at least two records "
                    "for a stratified split."
                )
                st.stop()

            stratify_values = y

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_percentage / 100,
            random_state=42,
            stratify=stratify_values,
        )

    except ValueError as error:
        st.error(f"Dataset split failed: {error}")
        st.stop()

    if len(X_train) < 3 or len(X_test) < 1:
        st.error("Not enough records for training and testing.")
        st.stop()

    results = []
    trained_models = {}

    progress = st.progress(0)
    status = st.empty()

    compatible_models = []

    for model_id in MODEL_IDS:
        model = get_model(model_id)

        if model is not None:
            compatible_models.append((model_id, model))

    if not compatible_models:
        st.error("No compatible models were configured.")
        st.stop()

    for index, (model_id, model) in enumerate(compatible_models):

        status.write(f"Training: {model_id}")

        try:
            model_pipeline = build_pipeline(model, X_train)

            if TASK == "classification":
                minimum_class_count = int(
                    y_train.value_counts().min()
                )
                cv = min(5, minimum_class_count)
                scoring = "f1_weighted"
            else:
                cv = min(5, len(X_train))
                scoring = "neg_root_mean_squared_error"

            if cv < 2:
                raise ValueError(
                    "Insufficient training samples for cross-validation."
                )

            cv_scores = cross_val_score(
                model_pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                error_score="raise",
            )

            model_pipeline.fit(X_train, y_train)

            predictions = model_pipeline.predict(X_test)

            if TASK == "classification":

                row = {
                    "Algorithm": model_id,
                    "CV F1": float(cv_scores.mean()),
                    "Accuracy": accuracy_score(
                        y_test, predictions
                    ),
                    "Precision": precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "Recall": recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                    "Test F1": f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0,
                    ),
                }

            else:

                rmse = float(
                    np.sqrt(
                        mean_squared_error(y_test, predictions)
                    )
                )

                row = {
                    "Algorithm": model_id,
                    "CV RMSE": float(-cv_scores.mean()),
                    "MAE": mean_absolute_error(
                        y_test, predictions
                    ),
                    "Test RMSE": rmse,
                    "R2": r2_score(y_test, predictions),
                }

            results.append(row)
            trained_models[model_id] = model_pipeline

        except Exception as error:
            st.warning(f"{model_id} was skipped: {error}")

        progress.progress((index + 1) / len(compatible_models))

    status.empty()

    if not results:
        st.error("All configured models failed.")
        st.stop()

    comparison = pd.DataFrame(results)

    if TASK == "classification":
        comparison = comparison.sort_values(
            "CV F1",
            ascending=False,
        )
    else:
        comparison = comparison.sort_values(
            "CV RMSE",
            ascending=True,
        )

    best_model_name = str(
        comparison.iloc[0]["Algorithm"]
    )

    best_model = trained_models[best_model_name]

    joblib.dump(best_model, MODEL_PATH)

    comparison.to_csv(
        COMPARISON_PATH,
        index=False,
    )

    st.session_state["best_model_name"] = best_model_name
    st.session_state["feature_columns"] = selected_features
    st.session_state["target_column"] = target_column
    st.session_state["feature_reference"] = X.copy()
    st.session_state["comparison"] = comparison

    st.success(f"Best model selected: {best_model_name}")


# ============================================================
# MODEL COMPARISON
# ============================================================

if "comparison" in st.session_state:

    st.header("4. Model Comparison")

    st.dataframe(
        st.session_state["comparison"],
        use_container_width=True,
    )

    st.download_button(
        "Download Model Comparison",
        data=st.session_state["comparison"].to_csv(index=False),
        file_name="model_comparison.csv",
        mime="text/csv",
    )


# ============================================================
# PREDICTION
# ============================================================

if (
    MODEL_PATH.exists()
    and "feature_columns" in st.session_state
):

    st.header("5. Make a Prediction")

    feature_columns = st.session_state["feature_columns"]
    feature_reference = st.session_state["feature_reference"]

    input_values = {}

    with st.form("prediction_form"):

        for column in feature_columns:

            series = feature_reference[column]

            if pd.api.types.is_numeric_dtype(series):

                median_value = series.median()

                if pd.isna(median_value):
                    median_value = 0.0

                input_values[column] = st.number_input(
                    column,
                    value=float(median_value),
                )

            else:

                choices = (
                    series.dropna()
                    .astype(str)
                    .value_counts()
                    .head(50)
                    .index.tolist()
                )

                if choices and series.nunique() <= 50:
                    input_values[column] = st.selectbox(
                        column,
                        choices,
                    )
                else:
                    input_values[column] = st.text_input(column)

        predict_button = st.form_submit_button(
            "Predict",
            type="primary",
        )

    if predict_button:

        try:
            prediction_input = pd.DataFrame(
                [input_values],
                columns=feature_columns,
            )

            saved_model = joblib.load(MODEL_PATH)
            prediction = saved_model.predict(prediction_input)[0]

            st.success(
                f"Predicted {st.session_state['target_column']}: "
                f"{prediction}"
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# ============================================================
# SAVED ARTIFACTS
# ============================================================

if MODEL_PATH.exists():
    st.sidebar.success("Trained model saved in artifacts/")

if COMPARISON_PATH.exists():
    st.sidebar.info("Model comparison report saved.")


'''


# ============================================================
# MODEL ID NORMALIZATION
# ============================================================

SUPPORTED_MODELS = {
    "linear_regression",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "support_vector_machine",
    "support_vector_classifier",
    "support_vector_regression",
    "knn",
    "gradient_boosting",
}

MODEL_ALIASES = {
    "svm": "support_vector_machine",
    "svc": "support_vector_classifier",
    "svr": "support_vector_regression",
    "randomforest": "random_forest",
    "decisiontree": "decision_tree",
    "linear_svc": "support_vector_classifier",
    "gradient_boosted_trees": "gradient_boosting",
    "k_nearest_neighbors": "knn",
    "k_nearest_neighbor": "knn",
}


def normalize_model_id(value):
    """Normalize one model identifier."""

    if isinstance(value, dict):
        value = (
            value.get("id")
            or value.get("algorithm_id")
            or value.get("model_id")
            or value.get("name")
            or value.get("algorithm")
        )

    if not isinstance(value, str):
        return None

    model_id = value.strip().lower()
    model_id = model_id.replace("-", "_").replace(" ", "_")

    model_id = MODEL_ALIASES.get(model_id, model_id)

    if model_id in SUPPORTED_MODELS:
        return model_id

    return None


def normalize_algorithms(data):
    """
    Extract model IDs from different supported pipeline structures.

    Supports:
    - List of string IDs
    - List of algorithm dictionaries
    - models.selected_algorithms
    - models.algorithm_details
    - stages.model_training.algorithms
    - recommendation.algorithms
    - Nested model configuration dictionaries
    """

    found = []

    def add(value):
        model_id = normalize_model_id(value)

        if model_id and model_id not in found:
            found.append(model_id)

    def inspect(value, depth=0):

        if value is None or depth > 6:
            return

        if isinstance(value, str):
            add(value)
            return

        if isinstance(value, (list, tuple, set)):
            for item in value:
                inspect(item, depth + 1)
            return

        if not isinstance(value, dict):
            return

        # A single algorithm detail object.
        direct_id = normalize_model_id(value)

        if direct_id:
            add(direct_id)
            return

        # Common pipeline keys containing selected algorithms.
        candidate_keys = (
            "selected_algorithms",
            "selected_models",
            "algorithms",
            "algorithm_details",
            "models",
            "selected",
            "model_ids",
            "algorithm_ids",
            "recommended_algorithms",
        )

        for key in candidate_keys:
            if key in value:
                inspect(value[key], depth + 1)

        # Support nested model-training stages.
        for key in (
            "model_training",
            "stages",
            "recommendation",
            "model_selection",
            "configuration",
        ):
            if key in value:
                inspect(value[key], depth + 1)

    inspect(data)

    return found


# ============================================================
# PROJECT NAME
# ============================================================

def safe_project_name(name):
    """Convert a project name into a safe folder name."""

    name = str(name or "Generated_ML_Project").strip()

    name = re.sub(r"[^\w\s-]", "", name)
    name = re.sub(r"[\s-]+", "_", name)
    name = name.strip("_")

    return name or "Generated_ML_Project"


# ============================================================
# PIPELINE CONFIGURATION EXTRACTION
# ============================================================

def extract_pipeline_configuration(pipeline):
    """Extract and validate project configuration."""

    if not isinstance(pipeline, dict):
        raise ValueError(
            "Pipeline configuration must be a dictionary. "
            f"Received: {type(pipeline).__name__}"
        )

    project = pipeline.get("project") or {}
    generation = pipeline.get("generation") or {}
    validation = pipeline.get("validation") or {}

    if pipeline.get("errors"):
        raise ValueError(
            "Pipeline contains errors: "
            + "; ".join(map(str, pipeline["errors"]))
        )

    if generation.get("generator_ready") is False:
        raise ValueError(
            "Pipeline is not marked as ready for project generation."
        )

    if validation.get("is_valid") is False:
        raise ValueError(
            "Pipeline validation failed."
        )

    domain = str(
        project.get("domain")
        or pipeline.get("domain")
        or "ml"
    ).lower()

    task = str(
        project.get("task")
        or pipeline.get("task")
        or ""
    ).lower()

    supported_tasks = {
        "ml": {"classification", "regression"},
    }

    if task not in supported_tasks.get(domain, set()):
        raise ValueError(
            f"Generation for '{domain}/{task}' is not implemented."
        )

    # Gather model configuration from all known locations.
    model_sources = [
        pipeline.get("models"),
        pipeline.get("algorithms"),
        pipeline.get("recommendation"),
        pipeline.get("model_selection"),
    ]

    stages = pipeline.get("stages") or {}

    if isinstance(stages, dict):
        model_training = stages.get("model_training")

        if model_training is not None:
            model_sources.append(model_training)

    algorithms = []

    for source in model_sources:
        for model_id in normalize_algorithms(source):
            if model_id not in algorithms:
                algorithms.append(model_id)

    if not algorithms:
        diagnostic = {
            "pipeline_keys": list(pipeline.keys()),
            "models_type": type(pipeline.get("models")).__name__,
            "models_value": repr(pipeline.get("models"))[:1500],
            "stages_type": type(pipeline.get("stages")).__name__,
        }

        console.print(
            "\n[bold yellow]Pipeline model diagnostic:[/bold yellow]"
        )
        console.print_json(data=diagnostic)

        raise ValueError(
            "No supported model IDs were found in the pipeline. "
            "Check the diagnostic output above."
        )

    # Filter models according to the task.
    if task == "classification":
        algorithms = [
            model for model in algorithms
            if model not in {
                "linear_regression",
                "support_vector_regression",
            }
        ]

    elif task == "regression":
        algorithms = [
            model for model in algorithms
            if model not in {
                "logistic_regression",
                "support_vector_machine",
                "support_vector_classifier",
            }
        ]

    if not algorithms:
        raise ValueError(
            "No models are compatible with the selected task."
        )

    project_name = (
        project.get("name")
        or project.get("project_name")
        or pipeline.get("project_name")
        or "Generated_ML_Project"
    )

    return {
        "domain": domain,
        "task": task,
        "algorithms": algorithms,
        "project_name": project_name,
    }


# ============================================================
# PROJECT GENERATOR
# ============================================================

def create_project(project: dict, pipeline: dict) -> bool:
    """Generate a standalone project from PipelineBuilder output."""

    if not isinstance(project, dict):
        console.print("[red]Invalid project information.[/red]")
        return False

    try:
        config = extract_pipeline_configuration(pipeline)

    except (ValueError, TypeError) as error:
        console.print(
            f"\n[bold red]Generation blocked:[/bold red] {error}"
        )
        return False

    project_name = safe_project_name(
        project.get("name") or config["project_name"]
    )

    project_location = Path(
        project.get("path", ".")
    ).expanduser().resolve()

    destination = project_location / project_name

    if destination.exists():
        console.print(
            f"[bold red]Project already exists:[/bold red] {destination}"
        )
        return False

    dataset_info = pipeline.get("dataset") or {}

    dataset_path = (
        dataset_info.get("path")
        or dataset_info.get("dataset_path")
        or project.get("dataset_path")
    )

    source_dataset = None

    if dataset_path:
        source_dataset = Path(dataset_path).expanduser().resolve()

        if not source_dataset.is_file():
            console.print("[red]Dataset file does not exist.[/red]")
            return False

        if source_dataset.suffix.lower() != ".csv":
            console.print(
                "[red]The generated application currently supports CSV datasets only.[/red]"
            )
            return False

    app_content = (
        APP_TEMPLATE
        .replace("__PROJECT_NAME__", repr(project_name))
        .replace("__TASK__", repr(config["task"]))
        .replace("__MODEL_IDS__", json.dumps(config["algorithms"]))
    )

    created = False

    try:
        destination.mkdir(parents=True, exist_ok=False)
        created = True

        (destination / "data").mkdir()
        (destination / "artifacts").mkdir()

        if source_dataset:
            shutil.copy2(
                source_dataset,
                destination / "data" / "dataset.csv",
            )

        (destination / "app.py").write_text(
            textwrap.dedent(app_content).lstrip(),
            encoding="utf-8",
        )

        (destination / "requirements.txt").write_text(
            REQUIREMENTS,
            encoding="utf-8",
        )

        readme = f"""# {project_name}

Generated by ArchForge.

## Project configuration

- Domain: {config['domain']}
- Task: {config['task']}
- Algorithms: {', '.join(config['algorithms'])}

## Dataset

{"The supplied dataset is available at `data/dataset.csv`." if source_dataset else "Upload a CSV dataset through the application."}

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the application

```bash
python app.py
```

The generated application starts locally at:

http://localhost:8501

## Project structure

```text
{project_name}/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── dataset.csv
└── artifacts/
    ├── best_model.joblib
    └── model_comparison.csv
```

## Features

- CSV dataset upload
- Target and feature selection
- Numeric and categorical preprocessing
- Multiple model training
- Cross-validation on training data
- Model comparison
- Model persistence
- Prediction using the saved pipeline

Preprocessing is fitted within the training pipeline to avoid fitting
transformations on the held-out test data.
"""

        (destination / "README.md").write_text(
            readme,
            encoding="utf-8",
        )

        console.print()
        console.print(
            "[bold green]Description-Based project created successfully![/bold green]"
        )
        console.print(f"[cyan]Project:[/cyan] {project_name}")
        console.print(f"[cyan]Location:[/cyan] {destination}")
        console.print(
            f"[cyan]Algorithms:[/cyan] {', '.join(config['algorithms'])}"
        )

        console.print()
        console.print("[bold]To run the generated application:[/bold]")
        console.print(f'cd "{destination}"')
        console.print("pip install -r requirements.txt")
        console.print("python app.py")

        return True

    except Exception as error:

        if created and destination.exists():
            shutil.rmtree(destination, ignore_errors=True)

        console.print(
            f"\n[bold red]Project generation failed:[/bold red] {error}"
        )
        return False


# ============================================================
# COMPATIBILITY ENTRY POINT
# ============================================================

def create_description_project(project, pipeline):
    """Compatibility entry point for the root ArchForge application."""

    return create_project(project, pipeline)
