
"""
Description-Based Recommender

Responsibilities:
- Select algorithms compatible with the detected domain and task.
- Validate explicitly requested algorithms.
- Check NLP representation compatibility.
- Carry dataset analysis and pipeline requirements forward.
- Provide structured recommendations for PipelineBuilder.

Manual-Based Mode is not affected.
"""

from pathlib import Path
from copy import deepcopy
import re

import yaml


BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

SUPPORTED_DOMAINS = {"ml", "nlp"}

DEFAULT_MODEL_SELECTION = {
    "classification": {
        "enabled": True,
        "primary_metric": "f1",
        "optimization": "maximize",
        "secondary_metrics": ["accuracy", "precision", "recall"],
    },
    "regression": {
        "enabled": True,
        "primary_metric": "rmse",
        "optimization": "minimize",
        "secondary_metrics": ["mae", "r2"],
    },
    "text_classification": {
        "enabled": True,
        "primary_metric": "f1",
        "optimization": "maximize",
        "secondary_metrics": ["accuracy", "precision", "recall"],
    },
    "sentiment_analysis": {
        "enabled": True,
        "primary_metric": "f1",
        "optimization": "maximize",
        "secondary_metrics": ["accuracy", "precision", "recall"],
    },
}


def _normalize(value):
    """Normalize names for matching IDs, display names and aliases."""
    value = str(value or "").strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def load_knowledge(domain):
    """Load the existing domain knowledge file."""
    if domain not in SUPPORTED_DOMAINS:
        return {}

    file_path = KNOWLEDGE_DIR / f"{domain}.yaml"

    if not file_path.exists():
        return {}

    try:
        with file_path.open("r", encoding="utf-8") as file:
            knowledge = yaml.safe_load(file) or {}

        return knowledge if isinstance(knowledge, dict) else {}

    except yaml.YAMLError as exc:
        raise ValueError(
            f"Invalid YAML knowledge file: {file_path.name}"
        ) from exc


def _normalize_algorithm_name(name, algorithms):
    """Resolve an algorithm ID, display name or alias."""
    normalized = _normalize(name)

    if normalized in algorithms:
        return normalized

    for algorithm_id, details in algorithms.items():
        if not isinstance(details, dict):
            continue

        names = [
            details.get("display_name", ""),
            *details.get("aliases", []),
        ]

        if any(_normalize(alias) == normalized for alias in names):
            return algorithm_id

    return None


def _get_task_details(knowledge, task):
    """Return task metadata from the domain YAML."""
    tasks = knowledge.get("tasks", {})

    if not isinstance(tasks, dict):
        return {}

    return tasks.get(task, {})


def _get_compatible_algorithms(knowledge, task):
    """Return only algorithms explicitly supporting this task."""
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


def _validate_requested_algorithms(
    requested_algorithms,
    algorithms,
    task,
):
    """Validate algorithms explicitly requested by the user."""
    selected = []
    errors = []
    warnings = []

    for requested in requested_algorithms:
        algorithm_id = _normalize_algorithm_name(
            requested,
            algorithms,
        )

        if not algorithm_id:
            errors.append(
                f"Unknown algorithm: '{requested}'. "
                "Check its name against the knowledge base."
            )
            continue

        details = algorithms.get(algorithm_id, {})
        supported_tasks = details.get("supported_tasks", [])

        if task not in supported_tasks:
            errors.append(
                f"Algorithm '{algorithm_id}' does not support "
                f"the task '{task}'."
            )
            continue

        selected.append(algorithm_id)

    selected = list(dict.fromkeys(selected))

    if not selected and not errors:
        errors.append(
            "No valid user-selected algorithms were provided."
        )

    return selected, errors, warnings


def _select_representations(
    knowledge,
    architecture,
    selected_algorithms,
    domain,
):
    """
    Select NLP representations supported by the selected algorithms.

    For multiple algorithms, prefer representations supported by
    every selected algorithm so the same feature pipeline can be
    used consistently.
    """
    if domain != "nlp":
        return []

    representation_config = knowledge.get("representations", {})
    algorithms = knowledge.get("algorithms", {})

    if not isinstance(representation_config, dict):
        representation_config = {}

    requested = architecture.get("representations", [])

    if isinstance(requested, str):
        requested = [requested]

    requested = [
        _normalize(item)
        for item in requested
        if item
    ]

    supported_sets = []

    for algorithm_id in selected_algorithms:
        details = algorithms.get(algorithm_id, {})
        supported = details.get("representations", [])

        if supported:
            supported_sets.append(set(supported))

    if not supported_sets:
        return []

    common_supported = set.intersection(*supported_sets)

    if requested:
        selected = [
            item for item in requested
            if item in common_supported
            and item in representation_config
        ]

        invalid = [
            item for item in requested
            if item not in common_supported
        ]

        if invalid:
            raise ValueError(
                "Requested NLP representation(s) are incompatible "
                "with the selected algorithms: "
                + ", ".join(invalid)
            )

        return list(dict.fromkeys(selected))

    # Prefer TF-IDF as a practical traditional NLP baseline.
    preferred_order = ["tfidf", "bag_of_words"]

    selected = [
        item for item in preferred_order
        if item in common_supported
    ]

    if selected:
        return selected

    # Otherwise preserve the order defined in nlp.yaml.
    return [
        item for item in representation_config
        if item in common_supported
    ][:1]


def _get_metrics(knowledge, task, architecture):
    """Keep only metrics supported by the detected task."""
    metric_config = knowledge.get("metrics", {})

    if not isinstance(metric_config, dict):
        metric_config = {}

    task_details = _get_task_details(knowledge, task)

    requested = architecture.get("evaluation_metrics", [])

    if isinstance(requested, str):
        requested = [requested]

    if not requested:
        requested = task_details.get("default_metrics", [])

    valid_metrics = []
    warnings = []

    for metric in requested:
        metric_id = _normalize(metric)

        if metric_id not in metric_config:
            warnings.append(
                f"Metric '{metric}' is not defined in the knowledge base."
            )
            continue

        supported_tasks = metric_config[metric_id].get(
            "supported_tasks", []
        )

        if task not in supported_tasks:
            warnings.append(
                f"Metric '{metric_id}' does not support task '{task}'."
            )
            continue

        valid_metrics.append(metric_id)

    return list(dict.fromkeys(valid_metrics)), warnings


def _build_algorithm_details(knowledge, selected_algorithms):
    """Create structured metadata for PipelineBuilder."""
    algorithms = knowledge.get("algorithms", {})
    result = []

    for algorithm_id in selected_algorithms:
        details = algorithms.get(algorithm_id, {})

        result.append({
            "id": algorithm_id,
            "display_name": details.get(
                "display_name",
                algorithm_id.replace("_", " ").title(),
            ),
            "supported_tasks": deepcopy(
                details.get("supported_tasks", [])
            ),
            "input_requirements": deepcopy(
                details.get("input_requirements", [])
            ),
            "preprocessing": deepcopy(
                details.get("preprocessing", [])
            ),
            "representations": deepcopy(
                details.get("representations", [])
            ),
            "dependency": deepcopy(
                details.get("dependency", {})
            ),
            "strengths": deepcopy(
                details.get("strengths", [])
            ),
            "limitations": deepcopy(
                details.get("limitations", [])
            ),
        })

    return result


def _build_model_selection(task, architecture):
    """Configure model selection without overriding user settings."""
    existing = architecture.get("model_selection")

    if isinstance(existing, dict) and existing:
        return deepcopy(existing)

    return deepcopy(
        DEFAULT_MODEL_SELECTION.get(
            task,
            {"enabled": False},
        )
    )


def get_recommendation(architecture, dataset_analysis=None):
    """
    Generate a task-compatible recommendation.

    Parameters
    ----------
    architecture : dict
        Output from DescriptionAnalyzer.

    dataset_analysis : dict, optional
        Output from DatasetAnalyzer.

    Returns
    -------
    dict
        Structured recommendation for PipelineBuilder.
    """
    if not isinstance(architecture, dict):
        return {
            "success": False,
            "errors": ["Architecture must be a dictionary."],
            "warnings": [],
        }

    domain = architecture.get("domain")
    task = architecture.get("task")

    if domain not in SUPPORTED_DOMAINS:
        return {
            "success": False,
            "errors": [f"Unsupported domain: {domain}"],
            "warnings": [],
        }

    if not task:
        return {
            "success": False,
            "errors": ["Project task is missing."],
            "warnings": [],
        }

    try:
        knowledge = load_knowledge(domain)
    except ValueError as exc:
        return {
            "success": False,
            "errors": [str(exc)],
            "warnings": [],
        }

    if not knowledge:
        return {
            "success": False,
            "errors": [
                f"Knowledge base for '{domain}' is missing or empty."
            ],
            "warnings": [],
        }

    algorithms = knowledge.get("algorithms", {})

    if not isinstance(algorithms, dict):
        return {
            "success": False,
            "errors": ["Invalid algorithms section in knowledge base."],
            "warnings": [],
        }

    task_details = _get_task_details(knowledge, task)

    if not task_details:
        return {
            "success": False,
            "errors": [
                f"Task '{task}' is not defined in {domain}.yaml."
            ],
            "warnings": [],
        }

    algorithm_mode = _normalize(
        architecture.get("algorithm_mode", "automatic")
    )

    requested_algorithms = architecture.get("algorithms", [])

    if isinstance(requested_algorithms, str):
        requested_algorithms = [requested_algorithms]

    if not isinstance(requested_algorithms, list):
        requested_algorithms = []

    explicit_modes = {
        "manual",
        "specified",
        "user_specified",
        "explicit",
    }

    automatic_modes = {
        "automatic",
        "auto",
        "",
    }

    # The mode is authoritative when supplied.
    # For older architecture objects without a mode, a non-empty
    # algorithm list is treated as an explicit user selection.
    if algorithm_mode in explicit_modes:
        explicitly_selected = True
    elif algorithm_mode in automatic_modes:
        explicitly_selected = (
            bool(requested_algorithms)
            if "algorithm_mode" not in architecture
            else False
        )
    else:
        return {
            "success": False,
            "errors": [
                f"Unknown algorithm selection mode: "
                f"'{algorithm_mode}'."
            ],
            "warnings": [],
        }

    errors = []
    warnings = []

    if explicitly_selected:
        selected_algorithms, selection_errors, selection_warnings = (
            _validate_requested_algorithms(
                requested_algorithms,
                algorithms,
                task,
            )
        )

        errors.extend(selection_errors)
        warnings.extend(selection_warnings)

    else:
        selected_algorithms = _get_compatible_algorithms(
            knowledge,
            task,
        )

        if not selected_algorithms:
            errors.append(
                f"No algorithms in {domain}.yaml currently support "
                f"the task '{task}'. A compatible task-specific "
                "implementation is required."
            )

    if errors:
        return {
            "success": False,
            "domain": domain,
            "task": task,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        selected_representations = _select_representations(
            knowledge=knowledge,
            architecture=architecture,
            selected_algorithms=selected_algorithms,
            domain=domain,
        )
    except ValueError as exc:
        return {
            "success": False,
            "domain": domain,
            "task": task,
            "errors": [str(exc)],
            "warnings": warnings,
        }

    evaluation_metrics, metric_warnings = _get_metrics(
        knowledge,
        task,
        architecture,
    )

    warnings.extend(metric_warnings)

    algorithm_details = _build_algorithm_details(
        knowledge,
        selected_algorithms,
    )

    model_selection = _build_model_selection(
        task,
        architecture,
    )

    dataset = (
        deepcopy(dataset_analysis)
        if isinstance(dataset_analysis, dict)
        else deepcopy(architecture.get("dataset", {}))
    )

    recommendation = {
        "success": True,

        "project_name": architecture.get("project_name"),
        "domain": domain,
        "task": task,
        "task_description": architecture.get("task_description"),

        "algorithm_mode": (
            "user_specified"
            if explicitly_selected
            else "automatic"
        ),

        "algorithms": selected_algorithms,
        "algorithm_details": algorithm_details,

        "representations": selected_representations,

        "preprocessing": deepcopy(
            architecture.get("preprocessing", [])
        ),

        "evaluation_metrics": evaluation_metrics,

        "dataset": dataset,

        "interface": architecture.get(
            "interface",
            "streamlit",
        ),

        "model_selection": model_selection,

        "generation": deepcopy(
            architecture.get("generation", {})
        ),

        "task_metadata": deepcopy(task_details),

        "warnings": warnings,
        "errors": [],
    }

    return recommendation


if __name__ == "__main__":
    example_architecture = {
        "project_name": "Customer_Sentiment_Analysis",
        "domain": "nlp",
        "task": "sentiment_analysis",
        "algorithm_mode": "automatic",
        "algorithms": [],
        "representations": [],
        "preprocessing": [],
        "evaluation_metrics": [],
        "interface": "streamlit",
    }

    result = get_recommendation(example_architecture)

    print(yaml.safe_dump(
        result,
        sort_keys=False,
        allow_unicode=True,
    ))
