
"""
Description-Based Recommender

Selects algorithms compatible with the detected domain and task.
Manual-Based Mode is not affected.
"""

from pathlib import Path
import yaml


BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"


# Fallback candidates are used only if the YAML does not provide
# compatible algorithms.
DEFAULT_CANDIDATES = {
    "ml": {
        "classification": [
            "logistic_regression",
            "decision_tree",
            "random_forest",
            "support_vector_machine",
            "knn",
            "naive_bayes",
            "gradient_boosting",
            "xgboost",
        ],
        "regression": [
            "linear_regression",
            "decision_tree",
            "random_forest",
            "support_vector_regression",
            "knn",
            "gradient_boosting",
            "xgboost",
        ],
        "clustering": ["kmeans", "dbscan"],
        "anomaly_detection": ["isolation_forest"],
    },
    "nlp": {
        "text_classification": [
            "multinomial_naive_bayes",
            "logistic_regression",
            "linear_svc",
            "random_forest",
        ],
        "sentiment_analysis": [
            "multinomial_naive_bayes",
            "logistic_regression",
            "linear_svc",
        ],
        "text_clustering": ["kmeans", "dbscan"],
    },
}


def load_knowledge(domain):
    """Load domain-specific YAML knowledge."""

    file_path = KNOWLEDGE_DIR / f"{domain}.yaml"

    if not file_path.exists():
        return {}

    with open(file_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def normalize_algorithm_name(name, algorithms):
    """Resolve an algorithm ID, display name, or alias."""

    normalized = str(name).strip().lower().replace(" ", "_")

    if normalized in algorithms:
        return normalized

    for algorithm_id, details in algorithms.items():
        if not isinstance(details, dict):
            continue

        display_name = details.get("display_name", "")
        aliases = details.get("aliases", [])

        possible_names = [display_name, *aliases]

        for alias in possible_names:
            if str(alias).strip().lower().replace(" ", "_") == normalized:
                return algorithm_id

    return normalized


def get_compatible_algorithms(knowledge, task):
    """Find algorithms that support the detected task."""

    algorithms = knowledge.get("algorithms", {})

    if not isinstance(algorithms, dict):
        return []

    compatible = []

    for algorithm_id, details in algorithms.items():
        if not isinstance(details, dict):
            continue

        supported_tasks = details.get("supported_tasks", [])

        if task in supported_tasks:
            compatible.append(algorithm_id)

    return compatible


def get_recommendation(architecture):
    """
    Prepare the final recommendation from the analyzed architecture.

    Parameters
    ----------
    architecture : dict
        Architecture returned by description_analyzer.py.

    Returns
    -------
    dict
        Recommendation for the description-based generator.
    """

    domain = architecture.get("domain", "ml")
    task = architecture.get("task")

    if domain not in ("ml", "nlp"):
        return {
            "success": False,
            "message": f"Unsupported domain: {domain}",
        }

    if not task:
        return {
            "success": False,
            "message": "Project task is missing.",
        }

    knowledge = load_knowledge(domain)
    yaml_algorithms = knowledge.get("algorithms", {})

    if not isinstance(yaml_algorithms, dict):
        yaml_algorithms = {}

    # Check whether the user explicitly selected algorithms.
    requested_algorithms = architecture.get("algorithms", [])
    if not isinstance(requested_algorithms, list):
        requested_algorithms = [requested_algorithms]

    algorithm_mode = architecture.get("algorithm_mode", "automatic")

    explicitly_selected = (
        algorithm_mode.lower() in ("manual", "specified", "user_specified")
        or bool(requested_algorithms)
    )

    warnings = []

    if explicitly_selected:
        selected_algorithms = [
            normalize_algorithm_name(name, yaml_algorithms)
            for name in requested_algorithms
        ]

        # Keep the user's selection, but report compatibility problems.
        for algorithm in selected_algorithms:
            details = yaml_algorithms.get(algorithm, {})
            supported_tasks = (
                details.get("supported_tasks", [])
                if isinstance(details, dict)
                else []
            )

            if details and task not in supported_tasks:
                warnings.append(
                    f"{algorithm} may not support the task '{task}'."
                )

    else:
        selected_algorithms = get_compatible_algorithms(
            knowledge, task
        )

        # Use fallback candidates only when YAML has no compatible entries.
        if not selected_algorithms:
            selected_algorithms = DEFAULT_CANDIDATES.get(
                domain, {}
            ).get(task, [])

        if not selected_algorithms:
            warnings.append(
                f"No supported algorithms found for '{task}' in {domain}."
            )

    # Remove duplicate algorithms while preserving order.
    selected_algorithms = list(dict.fromkeys(selected_algorithms))

    # Prepare model comparison configuration.
    model_selection = architecture.get("model_selection", {})

    if not model_selection:
        model_selection = {"enabled": False}

        if domain == "ml" and task == "classification":
            model_selection = {
                "enabled": True,
                "primary_metric": "f1",
                "optimization": "maximize",
                "secondary_metrics": [
                    "accuracy",
                    "precision",
                    "recall",
                ],
            }

        elif domain == "ml" and task == "regression":
            model_selection = {
                "enabled": True,
                "primary_metric": "rmse",
                "optimization": "minimize",
                "secondary_metrics": ["mae", "r2"],
            }

    recommendation = {
        "success": True,
        "project_name": architecture.get("project_name"),
        "domain": domain,
        "task": task,
        "task_description": architecture.get("task_description"),
        "algorithms": selected_algorithms,
        "algorithm_mode": (
            "user_specified" if explicitly_selected else "automatic"
        ),
        "preprocessing": architecture.get("preprocessing", []),
        "representations": architecture.get("representations", []),
        "evaluation_metrics": architecture.get("evaluation_metrics", []),
        "dataset": architecture.get("dataset", {}),
        "interface": architecture.get("interface", "streamlit"),
        "model_selection": model_selection,
        "generation": architecture.get("generation", {}),
        "warnings": warnings,
    }

    return recommendation
