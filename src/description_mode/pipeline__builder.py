
"""
Description-Based Pipeline Builder

Responsibilities:
- Combine project architecture, dataset analysis and recommendations.
- Validate task-specific requirements.
- Build an ordered execution specification.
- Define preprocessing, training, evaluation and prediction stages.
- Produce a generator-ready configuration.

Manual-Based Mode is not affected.
"""

from copy import deepcopy


SUPPORTED_DOMAINS = {"ml", "nlp"}

TASK_TYPES = {
    "classification",
    "regression",
    "clustering",
    "anomaly_detection",
    "text_classification",
    "sentiment_analysis",
    "text_regression",
    "text_clustering",
}

UNSUPERVISED_TASKS = {
    "clustering",
    "text_clustering",
}

TEXT_TASKS = {
    "text_classification",
    "sentiment_analysis",
    "text_regression",
    "text_clustering",
}


class PipelineBuilder:
    """Builds a validated execution specification."""

    def build_pipeline(
        self,
        architecture,
        dataset_analysis=None,
        recommendation=None,
    ):
        """
        Build a pipeline specification.

        Parameters
        ----------
        architecture : dict
            Output from DescriptionAnalyzer.

        dataset_analysis : dict, optional
            Output from DatasetAnalyzer.

        recommendation : dict, optional
            Output from Recommender.

        Returns
        -------
        dict
            Structured execution specification.
        """

        if not isinstance(architecture, dict):
            return self._failure(
                "Architecture must be a dictionary."
            )

        if not isinstance(recommendation, dict):
            return self._failure(
                "A valid recommendation is required."
            )

        if not recommendation.get("success"):
            return self._failure(
                "Recommendation failed. Resolve recommendation errors first.",
                recommendation.get("errors", []),
            )

        domain = architecture.get("domain")
        task = architecture.get("task")

        if domain not in SUPPORTED_DOMAINS:
            return self._failure(
                f"Unsupported project domain: {domain}"
            )

        if not task:
            return self._failure("Project task is missing.")

        if task not in TASK_TYPES:
            return self._failure(
                f"Task '{task}' is not currently supported by "
                "the pipeline builder."
            )

        if recommendation.get("domain") != domain:
            return self._failure(
                "Architecture and recommendation domains do not match."
            )

        if recommendation.get("task") != task:
            return self._failure(
                "Architecture and recommendation tasks do not match."
            )

        dataset = self._resolve_dataset(
            architecture,
            dataset_analysis,
            recommendation,
        )

        dataset_status = dataset.get("status")

        if dataset_status in {"failed", "requires_user_input"}:
            return self._failure(
                "Dataset analysis is incomplete. Resolve dataset "
                "issues before building the pipeline."
            )

        if dataset_status == "awaiting_dataset":
            return self._failure(
                "A dataset is required before building the pipeline."
            )

        selected_algorithms = recommendation.get("algorithms", [])

        if not selected_algorithms:
            return self._failure(
                "No compatible algorithms were recommended."
            )

        preprocessing = self._build_preprocessing(
            architecture,
            recommendation,
            dataset,
            domain,
        )

        representation = self._build_representation(
            recommendation,
            domain,
            task,
        )

        validation = self._validate_dataset(
            dataset,
            task,
            domain,
        )

        if validation["errors"]:
            return self._failure(
                "Dataset validation failed.",
                validation["errors"],
                validation["warnings"],
            )

        stages = self._build_stages(
            domain,
            task,
            preprocessing,
            representation,
            selected_algorithms,
        )

        evaluation = self._build_evaluation(
            recommendation,
            task,
            dataset,
        )

        training = self._build_training_config(
            task,
            dataset,
            recommendation,
        )

        prediction = self._build_prediction_config(
            domain,
            task,
            dataset,
        )

        generator_ready = self._is_generator_ready(
            task,
            recommendation,
            dataset,
        )

        warnings = list(recommendation.get("warnings", []))
        warnings.extend(validation["warnings"])

        if not generator_ready:
            warnings.append(
                "The selected task needs a specialized execution "
                "implementation that is not yet supported by the "
                "current generator."
            )

        pipeline = {
            "success": True,

            "project": {
                "name": architecture.get("project_name"),
                "domain": domain,
                "task": task,
                "task_description": architecture.get(
                    "task_description"
                ),
                "interface": recommendation.get(
                    "interface",
                    "streamlit",
                ),
            },

            "dataset": dataset,

            "preprocessing": preprocessing,

            "representation": representation,

            "models": {
                "selection_mode": recommendation.get(
                    "algorithm_mode",
                    "automatic",
                ),
                "selected_algorithms": deepcopy(
                    selected_algorithms
                ),
                "algorithm_details": deepcopy(
                    recommendation.get("algorithm_details", [])
                ),
                "model_selection": deepcopy(
                    recommendation.get("model_selection", {})
                ),
            },

            "training": training,

            "evaluation": evaluation,

            "prediction": prediction,

            "stages": stages,

            "execution": {
                "entrypoint": "app.py",
                "interface": "streamlit",
                "launch_command": "streamlit run app.py",
                "default_port": 8501,
                "run_training_on_demand": True,
                "save_trained_artifacts": True,
                "save_preprocessing_with_model": True,
            },

            "generation": {
                "generator_ready": generator_ready,
                "supported_by_current_generator": generator_ready,
                "output_structure": [
                    "app.py",
                    "requirements.txt",
                    "README.md",
                    "src/",
                    "artifacts/",
                    "data/",
                ],
            },

            "validation": validation,

            "warnings": warnings,
            "errors": [],
        }

        return pipeline

    # ---------------------------------------------------------
    # Dataset handling
    # ---------------------------------------------------------

    @staticmethod
    def _resolve_dataset(
        architecture,
        dataset_analysis,
        recommendation,
    ):
        if isinstance(dataset_analysis, dict):
            return deepcopy(dataset_analysis)

        recommended_dataset = recommendation.get("dataset")

        if isinstance(recommended_dataset, dict):
            return deepcopy(recommended_dataset)

        architecture_dataset = architecture.get("dataset", {})

        if isinstance(architecture_dataset, dict):
            return deepcopy(architecture_dataset)

        return {}

    # ---------------------------------------------------------
    # Dataset validation
    # ---------------------------------------------------------

    def _validate_dataset(self, dataset, task, domain):
        errors = []
        warnings = []

        if not dataset:
            errors.append("Dataset analysis information is missing.")
            return {
                "valid": False,
                "errors": errors,
                "warnings": warnings,
            }

        columns = dataset.get("columns", [])

        if not columns:
            warnings.append(
                "Dataset column metadata is unavailable. "
                "Column-level validation must happen during execution."
            )

        target = dataset.get("target_detection", {})

        if task not in UNSUPERVISED_TASKS:
            target_column = dataset.get("target_column")

            if not target_column and isinstance(target, dict):
                target_column = target.get("selected_column")

            if not target_column:
                warnings.append(
                    "Target column has not been confirmed. "
                    "The generated application must request it "
                    "before supervised training."
                )

        if task in UNSUPERVISED_TASKS:
            if dataset.get("target_column"):
                warnings.append(
                    "This task does not require a target column. "
                    "The selected target will not be used for training."
                )

        if domain == "nlp":
            text_column = dataset.get("text_column")

            if not text_column:
                warnings.append(
                    "Text column has not been confirmed. "
                    "The generated application must request it."
                )

        if task == "regression":
            target_profile = dataset.get("target_analysis", {})

            if isinstance(target_profile, dict):
                target_type = str(
                    target_profile.get("data_type", "")
                ).lower()

                if target_type and not any(
                    item in target_type
                    for item in ("int", "float", "numeric")
                ):
                    errors.append(
                        "Regression requires a numeric target column."
                    )

        return {
            "valid": not errors,
            "errors": errors,
            "warnings": warnings,
        }

    # ---------------------------------------------------------
    # Preprocessing configuration
    # ---------------------------------------------------------

    def _build_preprocessing(
        self,
        architecture,
        recommendation,
        dataset,
        domain,
    ):
        requested = deepcopy(
            recommendation.get("preprocessing", [])
        )

        if isinstance(requested, str):
            requested = [requested]

        operations = []

        for item in requested:
            if isinstance(item, str):
                operations.append({
                    "operation": item,
                    "enabled": True,
                    "source": "user_requested",
                })

            elif isinstance(item, dict):
                operation = deepcopy(item)
                operation.setdefault("enabled", True)
                operations.append(operation)

        if domain == "ml":
            defaults = [
                "missing_value_handling",
                "categorical_encoding",
            ]
        else:
            defaults = [
                "text_cleaning",
                "tokenization",
            ]

        existing = {
            item.get("operation")
            for item in operations
        }

        for operation in defaults:
            if operation not in existing:
                operations.append({
                    "operation": operation,
                    "enabled": True,
                    "source": "pipeline_default",
                })

        return {
            "operations": operations,
            "fit_strategy": "training_data_only",
            "apply_to": [
                "training",
                "validation",
                "test",
                "prediction",
            ],
            "prevent_data_leakage": True,
        }

    # ---------------------------------------------------------
    # NLP representation
    # ---------------------------------------------------------

    @staticmethod
    def _build_representation(recommendation, domain, task):
        if domain != "nlp":
            return {
                "enabled": False,
                "method": None,
            }

        representations = recommendation.get(
            "representations",
            [],
        )

        if isinstance(representations, str):
            representations = [representations]

        if not representations:
            return {
                "enabled": False,
                "method": None,
                "required": True,
                "error": (
                    "No compatible NLP representation was selected."
                ),
            }

        return {
            "enabled": True,
            "method": representations[0],
            "alternatives": representations[1:],
            "fit_strategy": "training_data_only",
            "reuse_for_prediction": True,
            "task": task,
        }

    # ---------------------------------------------------------
    # Training configuration
    # ---------------------------------------------------------

    @staticmethod
    def _build_training_config(task, dataset, recommendation):
        supervised = task not in UNSUPERVISED_TASKS

        imbalance = dataset.get("class_distribution", {})
        imbalance_detected = False

        if isinstance(imbalance, dict):
            imbalance_detected = bool(
                imbalance.get("is_imbalanced", False)
            )

        return {
            "supervised": supervised,
            "validation_split": 0.2,
            "test_split": 0.2,
            "random_state": 42,
            "stratify": task in {
                "classification",
                "text_classification",
                "sentiment_analysis",
            },
            "handle_class_imbalance": (
                imbalance_detected
                and task in {
                    "classification",
                    "text_classification",
                    "sentiment_analysis",
                }
            ),
            "class_imbalance_strategy": (
                "class_weight_or_resampling"
                if imbalance_detected
                else None
            ),
            "cross_validation": {
                "enabled": True,
                "strategy": (
                    "stratified"
                    if task in {
                        "classification",
                        "text_classification",
                        "sentiment_analysis",
                    }
                    else "standard"
                ),
            },
            "model_selection": deepcopy(
                recommendation.get("model_selection", {})
            ),
        }

    # ---------------------------------------------------------
    # Evaluation configuration
    # ---------------------------------------------------------

    @staticmethod
    def _build_evaluation(recommendation, task, dataset):
        metrics = deepcopy(
            recommendation.get("evaluation_metrics", [])
        )

        if isinstance(metrics, str):
            metrics = [metrics]

        return {
            "metrics": metrics,
            "evaluate_on": "test_set",
            "compare_models": len(
                recommendation.get("algorithms", [])
            ) > 1,
            "report_confusion_matrix": task in {
                "classification",
                "text_classification",
                "sentiment_analysis",
            },
            "report_classification_metrics": task in {
                "classification",
                "text_classification",
                "sentiment_analysis",
            },
            "report_regression_metrics": task in {
                "regression",
                "text_regression",
            },
            "report_clustering_metrics": task in {
                "clustering",
                "text_clustering",
            },
            "ground_truth_available": bool(
                dataset.get("target_column")
            ),
        }

    # ---------------------------------------------------------
    # Prediction configuration
    # ---------------------------------------------------------

    @staticmethod
    def _build_prediction_config(domain, task, dataset):
        return {
            "enabled": True,
            "input_type": (
                "text"
                if domain == "nlp"
                else "tabular"
            ),
            "text_column": dataset.get("text_column"),
            "target_column": dataset.get("target_column"),
            "load_saved_model": True,
            "reuse_fitted_preprocessing": True,
            "batch_prediction": True,
            "single_prediction": True,
        }

    # ---------------------------------------------------------
    # Execution stages
    # ---------------------------------------------------------

    @staticmethod
    def _build_stages(
        domain,
        task,
        preprocessing,
        representation,
        algorithms,
    ):
        stages = [
            {
                "order": 1,
                "name": "dataset_validation",
                "description": "Validate uploaded dataset and selected columns.",
            },
            {
                "order": 2,
                "name": "dataset_analysis",
                "description": "Inspect data types, missing values and data quality.",
            },
            {
                "order": 3,
                "name": "data_split",
                "description": "Split data before fitting preprocessing transformations.",
            },
            {
                "order": 4,
                "name": "preprocessing",
                "configuration": deepcopy(preprocessing),
            },
        ]

        if domain == "nlp":
            stages.append({
                "order": 5,
                "name": "text_representation",
                "configuration": deepcopy(representation),
            })

        stages.extend([
            {
                "order": len(stages) + 1,
                "name": "model_training",
                "algorithms": deepcopy(algorithms),
            },
            {
                "order": len(stages) + 2,
                "name": "model_evaluation",
                "description": "Evaluate trained models on held-out test data.",
            },
            {
                "order": len(stages) + 3,
                "name": "model_selection",
                "description": "Select the best model using the configured primary metric.",
            },
            {
                "order": len(stages) + 4,
                "name": "artifact_persistence",
                "description": "Save the fitted model and preprocessing pipeline.",
            },
            {
                "order": len(stages) + 5,
                "name": "prediction",
                "description": "Load the saved pipeline for new predictions.",
            },
        ])

        return stages

    # ---------------------------------------------------------
    # Generator compatibility
    # ---------------------------------------------------------

    @staticmethod
    def _is_generator_ready(task, recommendation, dataset):
        """
        Current generator supports tabular classification/regression.

        NLP and unsupervised tasks need their corresponding execution
        implementations before they can be generated safely.
        """
        supported_tasks = {
            "classification",
            "regression",
        }

        return (
            task in supported_tasks
            and recommendation.get("domain") == "ml"
            and bool(recommendation.get("algorithms"))
        )

    # ---------------------------------------------------------
    # Failure response
    # ---------------------------------------------------------

    @staticmethod
    def _failure(message, errors=None, warnings=None):
        return {
            "success": False,
            "generator_ready": False,
            "errors": [message] + list(errors or []),
            "warnings": list(warnings or []),
        }


if __name__ == "__main__":
    print(
        "PipelineBuilder module loaded. "
        "Use PipelineBuilder().build_pipeline(...) to build a pipeline."
    )
