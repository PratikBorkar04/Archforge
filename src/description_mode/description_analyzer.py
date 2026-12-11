
"""Description-based project analyzer for ArchForge.

The knowledge YAML files remain the source of truth for available domains,
tasks, aliases, algorithms, preprocessing operations and representations.
This module ranks task candidates from the user's description and returns a
clarification payload when the evidence is insufficient or ambiguous.

The percentage scores are relative heuristic scores, not calibrated
probabilities. The analyzer does not choose or recommend final algorithms.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


class DescriptionAnalyzer:
    SUPPORTED_DOMAINS = ("ml", "nlp")

    INTERFACE_ALIASES = {
        "streamlit": ("streamlit",),
        "fastapi": ("fastapi", "fast api"),
        "flask": ("flask",),
        "none": (
            "no interface", "without interface", "without a website",
            "cli only", "command line only",
        ),
    }

    SPELLING_CORRECTIONS = {
        "predicition": "prediction",
        "prediciton": "prediction",
        "predicit": "predict",
        "classifer": "classifier",
        "classificaton": "classification",
        "regresion": "regression",
        "regresssion": "regression",
        "summarisation": "summarization",
        "summarise": "summarize",
        "tokenisation": "tokenization",
        "categorisation": "categorization",
    }

    # Dataset names are treated as weak hints, not as a closed supported list.
    # Unknown names are still extracted and handled using the description or
    # uploaded dataset's own schema in DatasetAnalyzer.
    DATASET_DOMAIN_HINTS = {
        "imdb": ("nlp", "sentiment_analysis"),
        "amazon reviews": ("nlp", "sentiment_analysis"),
        "yelp reviews": ("nlp", "sentiment_analysis"),
        "20 newsgroups": ("nlp", "text_classification"),
        "ag news": ("nlp", "text_classification"),
        "iris": ("ml", "classification"),
        "titanic": ("ml", "classification"),
        "wine quality": ("ml", "classification"),
        "house prices": ("ml", "regression"),
        "boston housing": ("ml", "regression"),
        "california housing": ("ml", "regression"),
    }

    # Phrases with clear task semantics. Generic "predict" is deliberately
    # absent: prediction alone does not distinguish classification/regression.
    TASK_CUES = {
        "classification": (
            "classification", "classify", "classifier", "categorize",
            "categorise", "predict the class", "predict a class",
            "predict the category", "predict a category", "species",
            "class label", "target class", "discrete label",
        ),
        "regression": (
            "regression", "regressor", "continuous value", "numerical value",
            "predict price", "price prediction", "house price", "estimate price",
            "predict sales", "sales prediction", "forecast demand",
            "demand forecasting", "predict a score", "predict rating",
        ),
        "clustering": (
            "clustering", "cluster", "group similar", "customer segmentation",
            "segment customers", "discover groups", "without labels",
            "unlabelled data", "unsupervised grouping",
        ),
        "anomaly_detection": (
            "anomaly detection", "outlier detection", "detect anomalies",
            "identify anomalies", "find outliers", "unusual transactions",
            "fraud outlier detection",
        ),
        "text_classification": (
            "text classification", "document classification", "classify text",
            "classify documents", "spam classifier", "news classifier",
            "topic classification",
        ),
        "sentiment_analysis": (
            "sentiment analysis", "sentiment classification", "sentiment detection",
            "opinion mining", "review sentiment", "customer sentiment",
            "positive or negative", "positive negative classification",
            "emotion classification", "polarity detection",
        ),
        "text_regression": (
            "text regression", "predict score from text", "predict rating from text",
            "review score prediction", "continuous value from text",
        ),
        "text_clustering": (
            "text clustering", "document clustering", "cluster documents",
            "group similar documents", "group similar texts",
        ),
        "named_entity_recognition": (
            "named entity recognition", "entity extraction", "extract entities",
            "identify named entities", "ner",
        ),
        "keyword_extraction": (
            "keyword extraction", "extract keywords", "identify keywords",
            "key phrase extraction", "phrase extraction",
        ),
        "text_summarization": (
            "text summarization", "document summarization", "summarize text",
            "summarize documents", "generate summary", "automatic summarization",
        ),
    }

    DOMAIN_CUES = {
        "nlp": (
            "nlp", "natural language processing", "text data", "text dataset",
            "text classification", "sentiment", "reviews", "documents",
            "news articles", "emails", "tweets", "messages", "corpus",
            "tokenization", "embeddings", "tfidf", "word2vec", "bert",
        ),
        "ml": (
            "ml", "machine learning", "tabular data", "structured data", "csv dataset",
            "numerical features", "customer data", "sales data", "financial data",
            "sensor data", "transaction data", "time series", "house price",
            "iris dataset", "titanic dataset",
        ),
    }

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent.parent
        self.knowledge_dir = self.base_dir / "knowledge"
        self.common = self._load_yaml("common.yaml")
        self.ml = self._load_yaml("ml.yaml")
        self.nlp = self._load_yaml("nlp.yaml")
        self.knowledge = {"ml": self.ml, "nlp": self.nlp}

    # ------------------------------------------------------------------
    # Knowledge and text helpers
    # ------------------------------------------------------------------
    def _load_yaml(self, filename: str) -> dict:
        path = self.knowledge_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Knowledge file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Knowledge file must contain a YAML mapping: {filename}")
        return data

    @classmethod
    def normalize(cls, value: Any) -> str:
        text = str(value or "").lower().replace("&", " and ")
        for wrong, correct in cls.SPELLING_CORRECTIONS.items():
            text = re.sub(rf"\b{re.escape(wrong)}\b", correct, text)
        text = re.sub(r"[^a-z0-9_+.#\s-]", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def contains_phrase(text: str, phrase: Any) -> bool:
        phrase = str(phrase or "").strip().lower()
        if not phrase:
            return False
        # Permit flexible whitespace while retaining word boundaries.
        escaped = re.escape(phrase)
        escaped = re.sub(r"\\\s+", r"\\s+", escaped)
        return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text.lower()) is not None

    @staticmethod
    def _as_list(value: Any) -> list:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return list(value)
        return [value]

    def _task_definitions(self, domain: str) -> dict:
        tasks = self.knowledge.get(domain, {}).get("tasks", {})
        return tasks if isinstance(tasks, dict) else {}

    def _task_aliases(self, domain: str, task_id: str, info: dict) -> list[str]:
        aliases = [task_id.replace("_", " ")]
        aliases.extend(str(x) for x in self._as_list(info.get("aliases")))
        # YAML may use both IDs and display-like aliases; normalize and dedupe.
        return list(dict.fromkeys(self.normalize(x) for x in aliases if self.normalize(x)))

    # ------------------------------------------------------------------
    # Domain and task inference
    # ------------------------------------------------------------------
    def _strip_algorithm_mentions(self, text: str, domain: str) -> str:
        """Remove full model names before task matching.

        This prevents a requested estimator such as "Logistic Regression"
        from being mistaken for the project's task being regression.
        Standalone task wording (for example, "build a regression model")
        remains available after the model phrase is removed.
        """
        algorithms = self.knowledge.get(domain, {}).get("algorithms", {})
        phrases = []
        if isinstance(algorithms, dict):
            for algorithm_id, info in algorithms.items():
                if not isinstance(info, dict):
                    continue
                phrases.extend([algorithm_id.replace("_", " "), info.get("display_name", "")])
                phrases.extend(str(x) for x in self._as_list(info.get("aliases")))
        for phrase in sorted({self.normalize(x) for x in phrases if self.normalize(x)},
                             key=len, reverse=True):
            text = re.sub(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _yaml_task_evidence(self, text: str, domain: str) -> list[dict]:
        text = self._strip_algorithm_mentions(text, domain)
        results = []
        for task_id, info in self._task_definitions(domain).items():
            if not isinstance(info, dict):
                continue
            matched = [a for a in self._task_aliases(domain, task_id, info)
                       if self.contains_phrase(text, a)]
            if matched:
                # Longer/more specific aliases carry more evidence. A generic
                # single-word alias such as "classification" is still strong.
                score = sum(3 + 2 * len(alias.split()) for alias in matched)
                results.append({"task": task_id, "raw_score": score,
                                "matched_terms": matched, "source": "yaml_alias"})
        return results

    def _cue_evidence(self, text: str, domain: str) -> dict[str, list[str]]:
        text = self._strip_algorithm_mentions(text, domain)
        evidence = {}
        for task_id, phrases in self.TASK_CUES.items():
            if task_id not in self._task_definitions(domain):
                continue
            hits = [p for p in phrases if self.contains_phrase(text, p)]
            if hits:
                evidence[task_id] = hits
        return evidence

    def detect_domain_scores(self, description: str) -> dict[str, int]:
        text = self.normalize(description)
        scores = {d: 0 for d in self.SUPPORTED_DOMAINS}
        for domain, cues in self.DOMAIN_CUES.items():
            for cue in cues:
                if self.contains_phrase(text, cue):
                    scores[domain] += 2 + len(cue.split())
        for domain in self.SUPPORTED_DOMAINS:
            for task_id, info in self._task_definitions(domain).items():
                if not isinstance(info, dict):
                    continue
                for alias in self._task_aliases(domain, task_id, info):
                    if self.contains_phrase(text, alias):
                        scores[domain] += 2 + len(alias.split())
        dataset = self.detect_dataset(description)
        dataset_name = (dataset.get("name") or "").lower()
        for hint_name, (hint_domain, _) in self.DATASET_DOMAIN_HINTS.items():
            if hint_name in dataset_name:
                scores[hint_domain] += 3
        return scores

    def detect_domain(self, description: str) -> str | None:
        scores = self.detect_domain_scores(description)
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return None
        ordered = sorted(scores.values(), reverse=True)
        if len(ordered) > 1 and ordered[0] == ordered[1]:
            return None
        return best

    def rank_tasks(self, description: str, domain: str) -> list[dict]:
        """Return task candidates with relative heuristic percentages."""
        text = self.normalize(description)
        definitions = self._task_definitions(domain)
        yaml_evidence = {x["task"]: x for x in self._yaml_task_evidence(text, domain)}
        cue_evidence = self._cue_evidence(text, domain)
        scores: dict[str, float] = {task: 0.0 for task in definitions}

        for task_id, match in yaml_evidence.items():
            scores[task_id] += match["raw_score"] * 2.0
        for task_id, hits in cue_evidence.items():
            scores[task_id] += sum(10 + 4 * len(p.split()) for p in hits)

        # Generic verbs are intentionally low-weight and never decide between
        # classification and regression by themselves.
        if self.contains_phrase(text, "predict") or self.contains_phrase(text, "prediction"):
            for task_id in ("classification", "regression", "text_classification",
                            "sentiment_analysis", "text_regression"):
                if task_id in scores:
                    scores[task_id] += 2

        if self.contains_phrase(text, "dataset") or self.contains_phrase(text, "data"):
            for task_id in scores:
                scores[task_id] += 0.25

        # A task cue should beat an overlapping generic YAML alias. Example:
        # "classification ... predict species" must not be tied with regression
        # merely because its YAML contains "predict a value".
        strong_tasks = set(cue_evidence)
        if strong_tasks:
            for task_id in list(scores):
                if task_id not in strong_tasks and task_id in {
                    "classification", "regression", "text_classification",
                    "sentiment_analysis", "text_regression",
                }:
                    scores[task_id] *= 0.35

        # Dataset names provide a useful prior, but explicit user wording wins.
        dataset = self.detect_dataset(description)
        dataset_name = (dataset.get("name") or "").lower()
        for hint_name, (hint_domain, hint_task) in self.DATASET_DOMAIN_HINTS.items():
            if hint_name in dataset_name and hint_domain == domain and hint_task in scores:
                scores[hint_task] += 7

        # Keep only candidates that have evidence. If the request is generic,
        # show the domain's available task choices rather than inventing one.
        positive = {k: v for k, v in scores.items() if v > 0}
        if not positive:
            positive = {k: 1.0 for k in scores}
        total = sum(positive.values()) or 1.0
        ranked = [
            {
                "task": task_id,
                "name": self._task_display_name(task_id),
                "score": round(value / total * 100, 1),
                "matched_terms": yaml_evidence.get(task_id, {}).get("matched_terms", [])
                                  + cue_evidence.get(task_id, []),
            }
            for task_id, value in positive.items()
        ]
        ranked.sort(key=lambda item: -item["score"])
        return ranked

    @staticmethod
    def _task_display_name(task_id: str) -> str:
        return task_id.replace("_", " ").title()

    def match_task(self, description: str, domain: str) -> dict | None:
        ranked = self.rank_tasks(description, domain)
        if not ranked:
            return None
        top = ranked[0]
        # A single candidate is accepted only when it has meaningful evidence.
        # Explicitly generic requests should still prompt the user to choose.
        text = self.normalize(description)
        explicit = any(
            self.contains_phrase(text, cue)
            for cues in self.TASK_CUES.values() for cue in cues
        )
        if not explicit and top["score"] < 55:
            return {"ambiguous": True, "candidates": ranked}
        if len(ranked) > 1 and top["score"] - ranked[1]["score"] < 12 and not explicit:
            return {"ambiguous": True, "candidates": ranked}
        return {
            "task": top["task"],
            "score": top["score"],
            "matched_terms": top["matched_terms"],
            "candidates": ranked,
        }

    # ------------------------------------------------------------------
    # Project metadata extraction
    # ------------------------------------------------------------------
    def extract_project_name(self, description: str) -> str:
        text = self.normalize(description)
        text = re.sub(r"^(build|create|develop|make|design|implement|generate)\s+", "", text)
        text = re.sub(r"^(an|a|the)\s+", "", text)
        for phrase in (" using ", " with ", " that ", " where ", " which ",
                       " and compare ", " and include ", " streamlit ", " fastapi ", " flask "):
            if phrase in f" {text} ":
                text = text.split(phrase.strip(), 1)[0]
        text = re.sub(r"\b(project|system|application|app|model)\b", " ", text)
        words = re.sub(r"\s+", " ", text).strip().split()[:6]
        name = "_".join(w.capitalize() for w in words)
        name = re.sub(r"[^A-Za-z0-9_]", "", name)
        return name[:60].strip("_") or "Generated_Project"

    def detect_dataset(self, description: str) -> dict:
        raw = description.strip()
        # Capture arbitrary dataset names in common natural-language forms.
        patterns = (
            r"\b(?:for|using|with|on)\s+([A-Za-z0-9][A-Za-z0-9 _.-]{0,70}?)\s+dataset\b",
            r"\b([A-Za-z0-9][A-Za-z0-9 _.-]{0,70}?)\s+dataset\b",
        )
        name = None
        for pattern in patterns:
            match = re.search(pattern, raw, flags=re.IGNORECASE)
            if match:
                name = re.sub(r"\s+", " ", match.group(1)).strip(" ._-")
                break
        if name:
            # Avoid capturing generic leading words such as "the" or "my".
            name = re.sub(r"^(the|my|uploaded|provided|custom)\s+", "", name, flags=re.I)
            name = name.strip()
        user_provided = bool(re.search(
            r"\b(my|uploaded|provided|custom|own)\s+(?:csv\s+)?dataset\b|\bcsv file\b|\buploaded csv\b",
            raw, flags=re.IGNORECASE,
        ))
        return {
            "name": name or None,
            "provided_by_user": user_provided,
            "path": None,
        }

    def detect_interface(self, description: str) -> str:
        text = self.normalize(description)
        for interface in ("fastapi", "flask", "streamlit"):
            if any(self.contains_phrase(text, alias)
                   for alias in self.INTERFACE_ALIASES[interface]):
                return interface
        if any(self.contains_phrase(text, x) for x in self.INTERFACE_ALIASES["none"]):
            return "none"
        return "streamlit"

    # ------------------------------------------------------------------
    # YAML-driven algorithm / preprocessing / representation extraction
    # ------------------------------------------------------------------
    def detect_algorithms(self, description: str, domain: str) -> list[dict]:
        text = self.normalize(description)
        algorithms = self.knowledge[domain].get("algorithms", {})
        selected = []
        if not isinstance(algorithms, dict):
            return selected
        for algorithm_id, info in algorithms.items():
            if not isinstance(info, dict):
                continue
            names = [algorithm_id.replace("_", " "), info.get("display_name", "")]
            names.extend(str(x) for x in self._as_list(info.get("aliases")))
            if any(self.contains_phrase(text, self.normalize(name))
                   for name in names if name):
                selected.append({
                    "id": algorithm_id,
                    "name": info.get("display_name", algorithm_id),
                    "selection_type": "user_specified",
                })
        return selected

    def validate_algorithms(self, algorithms: list[dict], task: str, domain: str):
        knowledge_algorithms = self.knowledge[domain].get("algorithms", {})
        valid, errors = [], []
        for algorithm in algorithms:
            algorithm_id = algorithm["id"]
            details = knowledge_algorithms.get(algorithm_id, {})
            supported = self._as_list(details.get("supported_tasks"))
            if task not in supported:
                errors.append(
                    f"{details.get('display_name', algorithm_id)} does not support task '{task}'."
                )
            else:
                valid.append(algorithm)
        return valid, errors

    def detect_preprocessing(self, description: str, domain: str) -> list[str]:
        text = self.normalize(description)
        operations = self.knowledge[domain].get("preprocessing", {})
        selected = []
        if isinstance(operations, dict):
            for operation_id, info in operations.items():
                if not isinstance(info, dict):
                    continue
                aliases = [operation_id.replace("_", " ")]
                aliases.extend(str(x) for x in self._as_list(info.get("aliases")))
                if any(self.contains_phrase(text, self.normalize(a)) for a in aliases):
                    selected.append(operation_id)
        if not selected:
            defaults = self.knowledge[domain].get("defaults", {})
            if domain == "nlp":
                selected = [x for x in ("text_cleaning", "tokenization")
                            if x in operations] if isinstance(operations, dict) else []
            else:
                selected = [x for x in ("missing_value_handling", "categorical_encoding")
                            if x in operations] if isinstance(operations, dict) else []
        return list(dict.fromkeys(selected))

    def detect_representations(self, description: str, domain: str) -> list[str]:
        if domain != "nlp":
            return []
        text = self.normalize(description)
        representations = self.nlp.get("representations", {})
        if not isinstance(representations, dict):
            return []
        selected = []
        for representation_id, info in representations.items():
            if not isinstance(info, dict):
                continue
            names = [representation_id.replace("_", " "), info.get("display_name", "")]
            names.extend(str(x) for x in self._as_list(info.get("aliases")))
            if any(self.contains_phrase(text, self.normalize(x)) for x in names if x):
                selected.append(representation_id)
        if not selected and "tfidf" in representations:
            selected = ["tfidf"]
        return list(dict.fromkeys(selected))

    def get_model_selection_config(self, domain: str, task: str, task_info: dict) -> dict:
        # Preserve the existing downstream contract while taking metrics from YAML.
        metrics = self._as_list(task_info.get("default_metrics"))
        primary = None
        direction = None
        if domain == "ml" and task == "classification":
            primary, direction = ("f1" if "f1" in metrics else (metrics[0] if metrics else None)), "maximize"
        elif domain == "ml" and task == "regression":
            primary, direction = ("rmse" if "rmse" in metrics else (metrics[0] if metrics else None)), "minimize"
        enabled = bool(metrics) and task in {"classification", "regression", "text_classification",
                                             "sentiment_analysis", "text_regression", "text_clustering"}
        return {
            "enabled": enabled,
            "strategy": "cross_validation" if enabled else None,
            "primary_metric": primary,
            "optimization_direction": direction,
            "secondary_metrics": [m for m in metrics if m != primary],
            "save_best_model": enabled,
            "compare_models": enabled,
            "use_test_set_for_selection": False,
            **({"metric_selection": "task_compatible"} if domain == "nlp" and enabled else {}),
        }

    # ------------------------------------------------------------------
    # Main analysis
    # ------------------------------------------------------------------
    def analyze(self, description: str, selected_domain: str | None = None,
                selected_task: str | None = None) -> dict:
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Please enter a project description.")

        original = description.strip()
        normalized = self.normalize(original)
        domain_scores = self.detect_domain_scores(original)
        domain = selected_domain or self.detect_domain(original)

        if domain not in self.SUPPORTED_DOMAINS:
            candidates = sorted(domain_scores, key=domain_scores.get, reverse=True)
            if not any(domain_scores.values()):
                display_scores = {d: 1 for d in candidates}
            else:
                display_scores = domain_scores
            total = sum(display_scores.values()) or 1
            domain_candidates = [
                {"domain": d, "name": "Machine Learning" if d == "ml" else "Natural Language Processing",
                 "score": round(display_scores[d] / total * 100, 1)}
                for d in candidates
            ]
            return {
                "success": False, "needs_clarification": True,
                "message": "Which type of input data will the project use?",
                "clarification_type": "domain", "candidates": domain_candidates,
            }

        task_candidates = self.rank_tasks(original, domain)
        if selected_task:
            if selected_task not in self._task_definitions(domain):
                return {
                    "success": False, "needs_clarification": True,
                    "message": f"'{selected_task}' is not a supported task in the {domain} knowledge file.",
                    "clarification_type": "invalid_task", "domain": domain,
                    "candidates": task_candidates,
                }
            task = selected_task
            task_match = next((x for x in task_candidates if x["task"] == task),
                              {"task": task, "score": 0.0, "matched_terms": []})
        else:
            match = self.match_task(original, domain)
            if not match or match.get("ambiguous"):
                return {
                    "success": False, "needs_clarification": True,
                    "message": "Select the primary task so I can build the correct pipeline.",
                    "clarification_type": "task", "domain": domain,
                    "candidates": task_candidates,
                }
            task = match["task"]
            task_match = match

        task_info = self._task_definitions(domain).get(task, {})
        specified = self.detect_algorithms(original, domain)
        valid_algorithms, algorithm_errors = self.validate_algorithms(specified, task, domain)
        if algorithm_errors:
            return {
                "success": False, "needs_clarification": True,
                "message": "One or more requested algorithms are incompatible with the selected task.",
                "clarification_type": "algorithm_compatibility", "domain": domain,
                "task": task, "errors": algorithm_errors,
                "candidates": task_candidates,
            }

        dataset = self.detect_dataset(original)
        preprocessing = self.detect_preprocessing(original, domain)
        representations = self.detect_representations(original, domain)
        project_name = self.extract_project_name(original)

        metrics = self._as_list(task_info.get("default_metrics", []))

        architecture = {
            "project_name": project_name,
            "domain": domain,
            "task": task,
            "task_description": task_info.get("description", ""),
            "original_description": original,
            # The description-mode Recommender consumes algorithm IDs, not
            # the richer detection dictionaries returned by detect_algorithms.
            "algorithms": [item["id"] for item in valid_algorithms],
            "algorithm_mode": "user_specified" if valid_algorithms else "automatic",
            "preprocessing": preprocessing,
            "representations": representations,
            "evaluation_metrics": metrics,
            "dataset": dataset,
            "interface": self.detect_interface(original),
            "model_selection": self.get_model_selection_config(domain, task, task_info),
            "generation": {
                "include_preprocessing": True,
                "include_training": True,
                "include_prediction": True,
                "include_evaluation": True,
                "include_web_app": self.detect_interface(original) != "none",
                "include_readme": True,
                "include_requirements": True,
            },
            "task_detection": {
                "score": task_match.get("score"),
                "matched_terms": task_match.get("matched_terms", []),
                "candidate_scores": task_candidates,
                "score_type": "relative_heuristic_percentage",
            },
            "validation": {"is_valid": True, "errors": [], "warnings": []},
        }
        return {"success": True, "needs_clarification": False, "architecture": architecture}


def analyze_description(description: str, selected_domain: str | None = None,
                         selected_task: str | None = None) -> dict:
    """Public entry point. Optional selections allow a caller to resume after clarification."""
    return DescriptionAnalyzer().analyze(
        description,
        selected_domain=selected_domain,
        selected_task=selected_task,
    )
