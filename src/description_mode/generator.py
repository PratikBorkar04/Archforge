
import json
import re
import shutil
import textwrap
from pathlib import Path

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

# ------------------------------------------------------------
# Launch Streamlit when the generated app is run with Python
# ------------------------------------------------------------

if __name__ == "__main__" and not os.environ.get(
    "ARCHFORGE_STREAMLIT_CHILD"
):
    environment = os.environ.copy()
    environment["ARCHFORGE_STREAMLIT_CHILD"] = "1"

    app_path = str(Path(__file__).resolve())

    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            app_path,
            "--server.address=127.0.0.1",
            "--server.port=8501",
            "--server.headless=true",
        ],
        env=environment,
        check=False,
    )

    sys.exit(0)


# ------------------------------------------------------------
# Imports
# ------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
)

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)

from sklearn.svm import SVC, SVR

from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

from sklearn.naive_bayes import GaussianNB


# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

DOMAIN = __DOMAIN__
TASK = __TASK__
MODEL_IDS = __MODEL_IDS__

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

ARTIFACT_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACT_DIR / "best_model.pkl"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.pkl"


# ------------------------------------------------------------
# Streamlit page
# ------------------------------------------------------------

st.set_page_config(
    page_title="ArchForge ML Application",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 ArchForge Machine Learning Application")

st.caption(
    "Generated automatically by ArchForge Description-Based Mode"
)

st.write(
    f"**Domain:** {DOMAIN.upper()}  |  "
    f"**Configured Task:** {TASK.replace('_', ' ').title()}"
)

st.divider()


# ------------------------------------------------------------
# Dataset loading
# ------------------------------------------------------------

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def get_initial_dataset():
    dataset_path = DATA_DIR / "dataset.csv"

    if dataset_path.exists():
        try:
            return pd.read_csv(dataset_path)
        except Exception as error:
            st.error(f"Could not load the included dataset: {error}")

    return None


uploaded_file = st.sidebar.file_uploader(
    "Upload CSV Dataset",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        df = load_csv(uploaded_file)
        st.sidebar.success("Dataset uploaded successfully.")
    except Exception as error:
        st.error(f"Dataset loading failed: {error}")
        st.stop()
else:
    df = get_initial_dataset()

if df is None:
    st.info(
        "Upload a CSV dataset from the sidebar to start "
        "building your machine learning model."
    )
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# Remove accidental spaces from CSV column names.
df.columns = df.columns.astype(str).str.strip()

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isna().sum().sum()))

with st.expander("Preview Dataset", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

with st.expander("Dataset Information"):
    information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isna().sum().values,
        "Unique Values": df.nunique().values,
    })

    st.dataframe(information, use_container_width=True)


# ------------------------------------------------------------
# Task configuration
# ------------------------------------------------------------

if TASK not in ("regression", "classification"):
    st.error(
        "This generated application currently supports "
        "tabular regression and classification."
    )
    st.stop()

target_column = st.selectbox(
    "Select Target Column",
    options=list(df.columns),
)

if target_column not in df.columns:
    st.stop()

if df[target_column].isna().all():
    st.error("The selected target column contains only missing values.")
    st.stop()

X = df.drop(columns=[target_column]).copy()
y = df[target_column].copy()

if X.empty:
    st.error("No feature columns are available.")
    st.stop()


# ------------------------------------------------------------
# Automatic task detection
# ------------------------------------------------------------

ACTIVE_TASK = TASK

# A regression target must be numeric.
# If the selected target contains categorical text labels,
# automatically switch to classification.

if ACTIVE_TASK == "regression":

    numeric_target = pd.to_numeric(
        y,
        errors="coerce",
    )

    if numeric_target.notna().sum() == 0:
        ACTIVE_TASK = "classification"

        st.warning(
            "The selected target contains categorical labels. "
            "The application has automatically switched to "
            "Classification."
        )

    else:
        y = numeric_target


# Remove rows where the target is missing.
valid_rows = y.notna()

X = X.loc[valid_rows].copy()
y = y.loc[valid_rows].copy()

if len(X) < 2:
    st.error("At least two valid rows are required for training.")
    st.stop()

if ACTIVE_TASK == "classification" and y.nunique() < 2:
    st.error("Classification requires at least two target classes.")
    st.stop()

st.success(
    f"Active task: {ACTIVE_TASK.title()}"
)

st.write("Dataset rows:", len(df))
st.write("Feature rows:", len(X))
st.write("Target classes:", y.nunique() if ACTIVE_TASK == "classification" else "Not applicable")


# ------------------------------------------------------------
# Feature preprocessing
# ------------------------------------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64", "int32", "float32"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

remaining_features = [
    column
    for column in X.columns
    if column not in numeric_features
    and column not in categorical_features
]

categorical_features.extend(remaining_features)

transformers = []

if numeric_features:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers.append(
        ("numeric", numeric_pipeline, numeric_features)
    )

if categorical_features:
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore"),
        ),
    ])

    transformers.append(
        ("categorical", categorical_pipeline, categorical_features)
    )

if not transformers:
    st.error("No usable feature columns were found.")
    st.stop()

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop",
)


# ------------------------------------------------------------
# Available machine learning models
# ------------------------------------------------------------

def get_models(task):

    if task == "regression":

        available_models = {
            "linear_regression": LinearRegression(),

            "decision_tree": DecisionTreeRegressor(
                random_state=42
            ),

            "random_forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42,
            ),

            "support_vector_regression": SVR(),

            "knn": KNeighborsRegressor(),

            "gradient_boosting": GradientBoostingRegressor(
                random_state=42
            ),
        }

    else:

        available_models = {
            "logistic_regression": LogisticRegression(
                max_iter=1000
            ),

            "decision_tree": DecisionTreeClassifier(
                random_state=42
            ),

            "random_forest": RandomForestClassifier(
                n_estimators=100,
                random_state=42,
            ),

            "support_vector_classifier": SVC(),

            "knn": KNeighborsClassifier(),

            "naive_bayes": GaussianNB(),

            "gradient_boosting": GradientBoostingClassifier(
                random_state=42
            ),
        }

    selected_models = {}

    for model_id in MODEL_IDS:
        if model_id in available_models:
            selected_models[model_id] = available_models[model_id]

    # If the recommended model IDs do not match the detected task,
    # use the complete set of models for the active task.
    if not selected_models:
        selected_models = available_models

    return selected_models


models = get_models(ACTIVE_TASK)


# ------------------------------------------------------------
# Training configuration
# ------------------------------------------------------------

st.subheader("Model Training")

st.write(
    "Choose the test dataset size and train the recommended "
    "algorithms to compare their performance."
)

test_size = st.slider(
    "Test Dataset Percentage",
    min_value=10,
    max_value=40,
    value=20,
    step=5,
)

random_state = st.number_input(
    "Random State",
    min_value=0,
    max_value=10000,
    value=42,
)

model_names = list(models.keys())

selected_model_names = st.multiselect(
    "Select Algorithms",
    options=model_names,
    default=model_names,
)

if not selected_model_names:
    st.warning("Select at least one algorithm.")
    st.stop()


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------

if st.button("Train Models", type="primary"):

    stratify = None

    if ACTIVE_TASK == "classification":

        class_counts = y.value_counts()

        if class_counts.min() >= 2:
            stratify = y

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size / 100,
            random_state=int(random_state),
            stratify=stratify,
        )

    except Exception as error:
        st.error(f"Train/test split failed: {error}")
        st.stop()

    results = []
    trained_models = {}

    progress = st.progress(0)

    for index, model_name in enumerate(selected_model_names):

        try:

            pipeline = Pipeline([
                ("preprocessor", preprocessor),
                ("model", models[model_name]),
            ])

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            if ACTIVE_TASK == "regression":

                mae = mean_absolute_error(
                    y_test,
                    predictions,
                )

                mse = mean_squared_error(
                    y_test,
                    predictions,
                )

                rmse = float(np.sqrt(mse))

                r2 = r2_score(
                    y_test,
                    predictions,
                )

                results.append({
                    "Algorithm": model_name,
                    "MAE": round(float(mae), 4),
                    "MSE": round(float(mse), 4),
                    "RMSE": round(rmse, 4),
                    "R2 Score": round(float(r2), 4),
                })

                trained_models[model_name] = {
                    "pipeline": pipeline,
                    "score": r2,
                }

            else:

                accuracy = accuracy_score(
                    y_test,
                    predictions,
                )

                precision = precision_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )

                recall = recall_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )

                f1 = f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )

                results.append({
                    "Algorithm": model_name,
                    "Accuracy": round(float(accuracy), 4),
                    "Precision": round(float(precision), 4),
                    "Recall": round(float(recall), 4),
                    "F1 Score": round(float(f1), 4),
                })

                trained_models[model_name] = {
                    "pipeline": pipeline,
                    "score": accuracy,
                }

        except Exception as error:

            st.warning(
                f"{model_name} could not be trained: {error}"
            )

        progress.progress(
            (index + 1) / len(selected_model_names)
        )

    if not results:
        st.error("None of the selected models could be trained.")
        st.stop()

    results_df = pd.DataFrame(results)

    st.session_state["training_results"] = results_df
    st.session_state["trained_models"] = trained_models
    st.session_state["X_test"] = X_test
    st.session_state["y_test"] = y_test
    st.session_state["active_task"] = ACTIVE_TASK
    st.session_state["target_column"] = target_column


# ------------------------------------------------------------
# Training results
# ------------------------------------------------------------

if "training_results" in st.session_state:

    st.divider()
    st.subheader("Model Comparison")

    results_df = st.session_state["training_results"]

    st.dataframe(
        results_df,
        use_container_width=True,
    )

    trained_models = st.session_state["trained_models"]

    best_model_name = max(
        trained_models,
        key=lambda name: trained_models[name]["score"],
    )

    best_model = trained_models[best_model_name]["pipeline"]

    st.success(
        f"Best Model: {best_model_name}"
    )

    st.metric(
        "Best Model Score",
        round(
            float(trained_models[best_model_name]["score"]),
            4,
        ),
    )

    # Save the best model and metadata.
    joblib.dump(best_model, MODEL_PATH)

    metadata = {
        "model_name": best_model_name,
        "task": st.session_state["active_task"],
        "target_column": st.session_state["target_column"],
        "feature_columns": list(X.columns),
    }

    joblib.dump(metadata, METADATA_PATH)

    st.info(
        f"Best model saved to: {MODEL_PATH}"
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    st.subheader("Best Model Evaluation")

    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]

    predictions = best_model.predict(X_test)

    if st.session_state["active_task"] == "classification":

        st.text(
            classification_report(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        cm = confusion_matrix(
            y_test,
            predictions,
        )

        st.write("Confusion Matrix")

        st.dataframe(
            pd.DataFrame(cm),
            use_container_width=True,
        )

    else:

        evaluation = pd.DataFrame({
            "Actual": np.asarray(y_test),
            "Predicted": predictions,
        })

        st.dataframe(
            evaluation.head(30),
            use_container_width=True,
        )

    # --------------------------------------------------------
    # Download trained model
    # --------------------------------------------------------

    with open(MODEL_PATH, "rb") as model_file:

        st.download_button(
            "Download Best Model",
            data=model_file,
            file_name="best_model.pkl",
            mime="application/octet-stream",
        )


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

st.divider()
st.subheader("Make Predictions")

if not MODEL_PATH.exists() or not METADATA_PATH.exists():

    st.info("Train a model first to enable predictions.")

else:

    try:

        saved_model = joblib.load(MODEL_PATH)
        metadata = joblib.load(METADATA_PATH)

        st.write(
            f"Using saved model: **{metadata['model_name']}**"
        )

        st.write(
            "Enter values for the input features below."
        )

        feature_columns = metadata["feature_columns"]

        input_values = {}

        with st.form("prediction_form"):

            for column in feature_columns:

                if column not in df.columns:
                    continue

                if pd.api.types.is_numeric_dtype(df[column]):

                    median_value = df[column].median()

                    if pd.isna(median_value):
                        median_value = 0

                    input_values[column] = st.number_input(
                        column,
                        value=float(median_value),
                    )

                else:

                    options = (
                        df[column]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    options = sorted(options)

                    if options:

                        input_values[column] = st.selectbox(
                            column,
                            options=options,
                        )

                    else:

                        input_values[column] = st.text_input(
                            column
                        )

            submitted = st.form_submit_button(
                "Predict",
                type="primary",
            )

        if submitted:

            input_df = pd.DataFrame(
                [input_values],
                columns=feature_columns,
            )

            prediction = saved_model.predict(input_df)

            st.success("Prediction completed.")

            st.metric(
                "Predicted Value",
                str(prediction[0]),
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# ------------------------------------------------------------
# Footer
# ------------------------------------------------------------

st.divider()

st.caption(
    "Generated using ArchForge | "
    "Machine Learning Project Architecture Generator"
)
'''


# ============================================================
# ALGORITHM NORMALIZATION
# ============================================================

ALGORITHM_ALIASES = {
    "linear_regression": "linear_regression",
    "linear regression": "linear_regression",

    "logistic_regression": "logistic_regression",
    "logistic regression": "logistic_regression",

    "decision_tree": "decision_tree",
    "decision tree": "decision_tree",

    "random_forest": "random_forest",
    "random forest": "random_forest",

    "support_vector_regression": "support_vector_regression",
    "support vector regression": "support_vector_regression",
    "svr": "support_vector_regression",

    "support_vector_classifier": "support_vector_classifier",
    "support vector classifier": "support_vector_classifier",
    "svc": "support_vector_classifier",

    "svm": "support_vector_classifier",

    "knn": "knn",
    "k nearest neighbors": "knn",
    "k-nearest neighbors": "knn",

    "naive_bayes": "naive_bayes",
    "naive bayes": "naive_bayes",

    "gradient_boosting": "gradient_boosting",
    "gradient boosting": "gradient_boosting",
    "gradient boosting regressor": "gradient_boosting",
    "gradient boosting classifier": "gradient_boosting",
}


def normalize_algorithms(algorithms, domain, task):
    """
    Convert recommendation output into supported model IDs.
    """

    if isinstance(algorithms, dict):
        algorithms = algorithms.get(
            "algorithms",
            algorithms.get("models", []),
        )

    if isinstance(algorithms, str):
        try:
            algorithms = json.loads(algorithms)
        except (ValueError, TypeError):
            algorithms = re.split(r"[,;\n]+", algorithms)

    if not isinstance(algorithms, (list, tuple, set)):
        algorithms = []

    normalized = []

    if domain == "ml" and task == "regression":

        allowed = {
            "linear_regression",
            "decision_tree",
            "random_forest",
            "support_vector_regression",
            "knn",
            "gradient_boosting",
        }

    elif domain == "ml" and task == "classification":

        allowed = {
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "support_vector_classifier",
            "knn",
            "naive_bayes",
            "gradient_boosting",
        }

    else:
        allowed = set()

    for item in algorithms:

        if isinstance(item, dict):

            item = (
                item.get("id")
                or item.get("name")
                or item.get("algorithm")
                or ""
            )

        if not isinstance(item, str):
            continue

        key = item.strip().lower()

        model_id = ALGORITHM_ALIASES.get(key)

        if model_id is None:

            model_id = ALGORITHM_ALIASES.get(
                key.replace("-", " ")
            )

        if model_id and model_id in allowed:

            if model_id not in normalized:
                normalized.append(model_id)

    return normalized


# ============================================================
# PROJECT NAME NORMALIZATION
# ============================================================

def safe_project_name(name):
    """
    Convert project name into a safe directory name.
    """

    name = str(name or "").strip()

    name = re.sub(
        r"[^\w\s-]",
        "",
        name,
    )

    name = re.sub(
        r"[\s-]+",
        "_",
        name,
    )

    name = name.strip("_")

    return name or "Generated_ML_Project"


# ============================================================
# PROJECT GENERATOR
# ============================================================

def create_project(project: dict, recommendation: dict) -> bool:
    """
    Generate a complete standalone machine learning project.

    This function does not launch Streamlit.
    It only creates the generated project's files.
    """

    if not isinstance(project, dict):

        console.print(
            "[bold red]Invalid project information.[/bold red]"
        )

        return False

    if not isinstance(recommendation, dict):

        console.print(
            "[bold red]Invalid recommendation information.[/bold red]"
        )

        return False

    # --------------------------------------------------------
    # Read project information
    # --------------------------------------------------------

    project_name = (
        project.get("project_name")
        or project.get("name")
        or project.get("project")
        or "Generated_ML_Project"
    )

    project_name = safe_project_name(project_name)

    domain = str(
        project.get("domain")
        or project.get("type")
        or "ml"
    ).lower().strip()

    task = str(
        project.get("task")
        or project.get("problem_type")
        or "regression"
    ).lower().strip()

    output_location = (
        project.get("output_path")
        or project.get("output_location")
        or project.get("location")
        or "."
    )

    description = str(
        project.get("description")
        or project.get("project_description")
        or ""
    )

    # --------------------------------------------------------
    # Validate domain and task
    # --------------------------------------------------------

    if domain not in ("ml", "machine_learning"):

        console.print(
            f"[bold red]Unsupported domain: {domain}[/bold red]"
        )

        return False

    domain = "ml"

    if task not in ("regression", "classification"):

        console.print(
            f"[bold red]Unsupported task: {task}[/bold red]"
        )

        return False

    # --------------------------------------------------------
    # Read algorithm recommendations
    # --------------------------------------------------------

    if recommendation.get("success") is False:

        console.print(
            "[bold red]Algorithm recommendation failed.[/bold red]"
        )

        return False

    raw_algorithms = (
        recommendation.get("algorithms")
        or recommendation.get("recommended_algorithms")
        or recommendation.get("models")
        or []
    )

    algorithms = normalize_algorithms(
        raw_algorithms,
        domain,
        task,
    )

    if not algorithms:

        if task == "regression":

            algorithms = [
                "linear_regression",
                "decision_tree",
                "random_forest",
                "support_vector_regression",
                "knn",
            ]

        else:

            algorithms = [
                "logistic_regression",
                "decision_tree",
                "random_forest",
                "support_vector_classifier",
                "knn",
            ]

    console.print(
        f"[cyan]Final algorithms:[/cyan] {algorithms}"
    )

    # --------------------------------------------------------
    # Dataset validation
    # --------------------------------------------------------

    source_dataset = (
        recommendation.get("dataset_path")
        or recommendation.get("dataset")
        or project.get("dataset_path")
        or project.get("dataset")
    )

    if isinstance(source_dataset, dict):

        source_dataset = (
            source_dataset.get("path")
            or source_dataset.get("file_path")
        )

    if source_dataset:

        source_dataset = Path(
            str(source_dataset).strip().strip('"')
        ).expanduser()

        if not source_dataset.exists():

            console.print(
                "[bold red]Dataset file does not exist:[/bold red]"
            )

            console.print(str(source_dataset))

            return False

        if not source_dataset.is_file():

            console.print(
                "[bold red]Dataset path is not a file.[/bold red]"
            )

            return False

        if source_dataset.suffix.lower() != ".csv":

            console.print(
                "[bold red]Only CSV datasets are supported.[/bold red]"
            )

            return False

    # --------------------------------------------------------
    # Resolve output directory
    # --------------------------------------------------------

    try:

        output_directory = Path(
            str(output_location)
        ).expanduser().resolve()

        output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    except Exception as error:

        console.print(
            f"[bold red]Invalid output location: {error}[/bold red]"
        )

        return False

    destination = output_directory / project_name

    if destination.exists():

        console.print()

        console.print(
            "[bold red]A project with this name already exists.[/bold red]"
        )

        console.print(
            f"[yellow]Location: {destination}[/yellow]"
        )

        console.print(
            "Choose another project name or output location."
        )

        return False

    # --------------------------------------------------------
    # Generate application source code
    # --------------------------------------------------------

    app_content = (
        APP_TEMPLATE
        .replace("__DOMAIN__", json.dumps(domain))
        .replace("__TASK__", json.dumps(task))
        .replace(
            "__MODEL_IDS__",
            json.dumps(algorithms),
        )
    )

    # --------------------------------------------------------
    # Create project directory and files
    # --------------------------------------------------------

    directory_created = False

    try:

        destination.mkdir(
            parents=True,
            exist_ok=False,
        )

        directory_created = True

        # Dataset
        if source_dataset:

            data_directory = destination / "data"

            data_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copy2(
                source_dataset,
                data_directory / "dataset.csv",
            )

        # Application entry point
        generated_app = destination / "app.py"

        generated_app.write_text(
            textwrap.dedent(app_content).lstrip(),
            encoding="utf-8",
        )

        # Requirements
        (destination / "requirements.txt").write_text(
            REQUIREMENTS,
            encoding="utf-8",
        )

        # README
        if source_dataset:

            dataset_description = (
                "The supplied dataset is available at "
                "`data/dataset.csv`."
            )

        else:

            dataset_description = (
                "Upload your CSV dataset through the "
                "Streamlit application."
            )

        readme = f"""# {project_name}

Generated automatically by ArchForge.

## Project Description

{description or "Machine learning project generated using ArchForge."}

## Project Configuration

- Domain: {domain}
- Task: {task}
- Algorithms: {", ".join(algorithms)}

## Dataset

{dataset_description}

## Project Structure

```text
{project_name}/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── dataset.csv
└── artifacts/
    └── best_model.pkl
```

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

The application will launch locally using Streamlit at:

http://localhost:8501

## Features

- CSV dataset upload
- Dataset overview
- Missing-value handling
- Numeric and categorical preprocessing
- Multiple machine learning algorithms
- Model comparison
- Model evaluation
- Best model saving
- Prediction using the trained model
"""

        (destination / "README.md").write_text(
            readme,
            encoding="utf-8",
        )

        # Create artifacts directory
        (destination / "artifacts").mkdir(
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Success message
        # ----------------------------------------------------

        console.print()

        console.print(
            "[bold green]Project created successfully![/bold green]"
        )

        console.print(
            f"[cyan]Project name:[/cyan] {project_name}"
        )

        console.print(
            f"[cyan]Project location:[/cyan] {destination}"
        )

        console.print()

        console.print(
            "[bold]To run your generated application:[/bold]"
        )

        console.print(
            f'cd "{destination}"'
        )

        console.print(
            "pip install -r requirements.txt"
        )

        console.print(
            "python app.py"
        )

        return True

    except Exception as error:

        console.print()

        console.print(
            f"[bold red]Project generation failed:[/bold red] {error}"
        )

        if directory_created and destination.exists():

            shutil.rmtree(
                destination,
                ignore_errors=True,
            )

        return False


# ============================================================
# DESCRIPTION MODE COMPATIBILITY
# ============================================================

def create_description_project(project, recommendation):
    """
    Compatibility function for the root ArchForge application.
    """

    return create_project(
        project,
        recommendation,
    )
