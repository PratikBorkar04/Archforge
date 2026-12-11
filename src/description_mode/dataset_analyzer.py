
"""
Dataset Analyzer
----------------
Inspects uploaded datasets and identifies their structure, data quality,
target candidates and text columns.

Supported formats:
    CSV, TSV, TXT, XLSX, JSON, JSONL, Parquet

Responsibilities:
    - Dataset loading and validation
    - Column profiling
    - Target-column detection
    - Text-column detection
    - Classification/regression target analysis
    - Dataset quality inspection

This module does not train models or modify the dataset.
Manual-Based Mode is not affected.
"""

from pathlib import Path

import numpy as np
import pandas as pd


class DatasetAnalyzer:

    SUPPORTED_EXTENSIONS = {
        ".csv",
        ".tsv",
        ".txt",
        ".xlsx",
        ".json",
        ".jsonl",
        ".parquet",
    }

    TEXT_COLUMN_ALIASES = {
        "text",
        "content",
        "document",
        "message",
        "review",
        "comment",
        "sentence",
        "description",
        "body",
        "article",
        "email",
        "tweet",
    }

    TARGET_COLUMN_ALIASES = {
        "target",
        "label",
        "class",
        "category",
        "output",
        "prediction",
        "result",
        "sentiment",
        "rating",
        "price",
        "score",
    }

    IDENTIFIER_ALIASES = {
        "id",
        "index",
        "row_id",
        "record_id",
        "document_id",
        "customer_id",
        "user_id",
        "transaction_id",
        "review_id",
    }

    SUPERVISED_TASKS = {
        "classification",
        "regression",
        "text_classification",
        "sentiment_analysis",
        "text_regression",
    }

    CLUSTERING_TASKS = {
        "clustering",
        "text_clustering",
    }

    NER_TASKS = {
        "named_entity_recognition",
    }

    KEYWORD_TASKS = {
        "keyword_extraction",
    }

    SUMMARIZATION_TASKS = {
        "text_summarization",
    }

    def __init__(self, max_file_size_mb=512):
        self.max_file_size_mb = max_file_size_mb

    # ---------------------------------------------------------
    # GENERAL HELPERS
    # ---------------------------------------------------------

    @staticmethod
    def normalize_name(value):
        return (
            str(value)
            .strip()
            .lower()
            .replace("-", "_")
            .replace(" ", "_")
        )

    @staticmethod
    def is_numeric(series):
        return pd.api.types.is_numeric_dtype(series)

    @staticmethod
    def is_datetime(series):
        return pd.api.types.is_datetime64_any_dtype(series)

    @staticmethod
    def is_text_dtype(series):
        return (
            pd.api.types.is_object_dtype(series)
            or isinstance(series.dtype, pd.StringDtype)
        )

    @staticmethod
    def safe_float(value):
        try:
            value = float(value)
            if np.isfinite(value):
                return value
        except (TypeError, ValueError):
            pass
        return None

    @staticmethod
    def safe_int(value):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None

    def _empty_result(self, status, message, **extra):
        result = {
            "success": status != "failed",
            "status": status,
            "message": message,
        }
        result.update(extra)
        return result

    # ---------------------------------------------------------
    # DATASET LOADING
    # ---------------------------------------------------------

    def load_dataset(self, dataset_path):
        path = Path(dataset_path).expanduser()

        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {path}"
            )

        if not path.is_file():
            raise ValueError(
                "The supplied dataset path is not a file."
            )

        extension = path.suffix.lower()

        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported dataset format: {extension}. "
                f"Supported formats: "
                f"{', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )

        file_size_mb = path.stat().st_size / (1024 * 1024)

        if file_size_mb > self.max_file_size_mb:
            raise ValueError(
                f"Dataset size is {file_size_mb:.2f} MB. "
                f"Maximum supported size is "
                f"{self.max_file_size_mb} MB."
            )

        if extension in {".csv", ".txt"}:
            dataframe = self._read_csv(path)

        elif extension == ".tsv":
            dataframe = self._read_csv(path, sep="\t")

        elif extension == ".xlsx":
            dataframe = pd.read_excel(path)

        elif extension == ".json":
            dataframe = pd.read_json(path)

        elif extension == ".jsonl":
            dataframe = pd.read_json(path, lines=True)

        elif extension == ".parquet":
            dataframe = pd.read_parquet(path)

        else:
            raise ValueError(
                f"Unsupported dataset format: {extension}"
            )

        if not isinstance(dataframe, pd.DataFrame):
            raise ValueError(
                "The dataset could not be loaded as a table."
            )

        if dataframe.empty:
            raise ValueError(
                "The uploaded dataset contains no rows."
            )

        if dataframe.shape[1] == 0:
            raise ValueError(
                "The uploaded dataset contains no columns."
            )

        if dataframe.columns.duplicated().any():
            duplicates = dataframe.columns[
                dataframe.columns.duplicated()
            ].tolist()

            raise ValueError(
                f"Duplicate column names found: {duplicates}"
            )

        if any(
            not str(column).strip()
            for column in dataframe.columns
        ):
            raise ValueError(
                "The dataset contains empty column names. "
                "Please rename them before proceeding."
            )

        dataframe.columns = [
            str(column).strip()
            for column in dataframe.columns
        ]

        return dataframe

    @staticmethod
    def _read_csv(path, sep=None):
        """
        Try common encodings without silently ignoring invalid bytes.
        """
        encodings = [
            "utf-8",
            "utf-8-sig",
            "latin-1",
        ]

        last_error = None

        for encoding in encodings:
            try:
                options = {
                    "filepath_or_buffer": path,
                    "encoding": encoding,
                    "low_memory": False,
                }

                if sep is not None:
                    options["sep"] = sep

                else:
                    options["sep"] = None
                    options["engine"] = "python"

                return pd.read_csv(**options)

            except UnicodeDecodeError as error:
                last_error = error

        raise ValueError(
            f"Could not decode dataset: {last_error}"
        )

    # ---------------------------------------------------------
    # COLUMN PROFILING
    # ---------------------------------------------------------

    def profile_columns(self, dataframe):
        profiles = {}

        for column in dataframe.columns:
            series = dataframe[column]

            missing_count = int(series.isna().sum())
            unique_count = int(series.nunique(dropna=True))

            profile = {
                "column": column,
                "dtype": str(series.dtype),
                "row_count": len(series),
                "missing_count": missing_count,
                "missing_percentage": round(
                    missing_count / len(series) * 100, 2
                ),
                "unique_count": unique_count,
                "unique_ratio": round(
                    unique_count / max(len(series), 1), 4
                ),
                "is_numeric": self.is_numeric(series),
                "is_datetime": self.is_datetime(series),
                "is_text": self.is_text_dtype(series),
            }

            if self.is_numeric(series):
                numeric = pd.to_numeric(
                    series,
                    errors="coerce",
                )

                profile["statistics"] = {
                    "mean": self.safe_float(numeric.mean()),
                    "median": self.safe_float(numeric.median()),
                    "std": self.safe_float(numeric.std()),
                    "min": self.safe_float(numeric.min()),
                    "max": self.safe_float(numeric.max()),
                }

            elif self.is_text_dtype(series):
                non_null = series.dropna().astype(str)

                lengths = non_null.str.len()
                word_counts = non_null.str.split().str.len()

                profile["text_statistics"] = {
                    "average_length": self.safe_float(
                        lengths.mean()
                    ),
                    "median_length": self.safe_float(
                        lengths.median()
                    ),
                    "average_word_count": self.safe_float(
                        word_counts.mean()
                    ),
                    "empty_string_count": int(
                        (non_null.str.strip() == "").sum()
                    ),
                }

            profiles[column] = profile

        return profiles

    # ---------------------------------------------------------
    # TEXT COLUMN DETECTION
    # ---------------------------------------------------------

    def score_text_column(self, column, series):
        score = 0
        reasons = []

        normalized_name = self.normalize_name(column)

        if normalized_name in self.TEXT_COLUMN_ALIASES:
            score += 5
            reasons.append("Recognized text column name")

        elif any(
            alias in normalized_name.split("_")
            for alias in self.TEXT_COLUMN_ALIASES
        ):
            score += 2
            reasons.append("Column name contains a text indicator")

        if not self.is_text_dtype(series):
            return {
                "column": column,
                "score": score,
                "reasons": reasons,
                "is_candidate": False,
            }

        non_null = series.dropna().astype(str)

        if non_null.empty:
            return {
                "column": column,
                "score": score,
                "reasons": reasons,
                "is_candidate": False,
            }

        lengths = non_null.str.len()
        average_length = float(lengths.mean())

        average_words = float(
            non_null.str.split().str.len().mean()
        )

        unique_ratio = (
            non_null.nunique() / len(non_null)
        )

        if average_length >= 30:
            score += 3
            reasons.append("Long text values")

        elif average_length >= 10:
            score += 1
            reasons.append("Moderate text length")

        if average_words >= 5:
            score += 3
            reasons.append("Multiple words per record")

        elif average_words >= 2:
            score += 1
            reasons.append("More than one word per record")

        if unique_ratio >= 0.5:
            score += 1
            reasons.append("High text uniqueness")

        if unique_ratio < 0.05:
            score -= 2
            reasons.append("Very low uniqueness")

        return {
            "column": column,
            "score": score,
            "reasons": reasons,
            "average_length": round(average_length, 2),
            "average_word_count": round(average_words, 2),
            "unique_ratio": round(unique_ratio, 4),
            "is_candidate": score >= 3,
        }

    def detect_text_columns(self, dataframe):
        candidates = []

        for column in dataframe.columns:
            result = self.score_text_column(
                column,
                dataframe[column],
            )

            if result["is_candidate"]:
                candidates.append(result)

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        if not candidates:
            return {
                "status": "not_found",
                "selected_column": None,
                "candidates": [],
                "requires_confirmation": False,
            }

        top_score = candidates[0]["score"]

        tied_candidates = [
            item for item in candidates
            if item["score"] == top_score
        ]

        if len(tied_candidates) > 1:
            return {
                "status": "ambiguous",
                "selected_column": None,
                "candidates": candidates,
                "requires_confirmation": True,
            }

        return {
            "status": "detected",
            "selected_column": candidates[0]["column"],
            "candidates": candidates,
            "requires_confirmation": False,
        }

    # ---------------------------------------------------------
    # TARGET COLUMN DETECTION
    # ---------------------------------------------------------

    def score_target_column(self, column, series, task):
        score = 0
        reasons = []

        normalized_name = self.normalize_name(column)

        if normalized_name in self.TARGET_COLUMN_ALIASES:
            score += 5
            reasons.append("Recognized target column name")

        elif any(
            alias in normalized_name.split("_")
            for alias in self.TARGET_COLUMN_ALIASES
        ):
            score += 2
            reasons.append("Column name contains a target indicator")

        if normalized_name in self.IDENTIFIER_ALIASES:
            score -= 5
            reasons.append("Likely identifier column")

        if series.isna().all():
            return {
                "column": column,
                "score": -100,
                "reasons": ["Column contains only missing values"],
                "is_candidate": False,
            }

        unique_count = int(series.nunique(dropna=True))
        row_count = len(series)
        unique_ratio = unique_count / max(row_count, 1)

        if task in {"classification", "text_classification",
                    "sentiment_analysis"}:

            if 1 < unique_count <= 30:
                score += 3
                reasons.append("Small number of distinct classes")

            if 1 < unique_count <= 10:
                score += 2
                reasons.append("Potential classification target")

            if unique_ratio > 0.9:
                score -= 3
                reasons.append("Very high uniqueness for classification")

        elif task in {"regression", "text_regression"}:

            if self.is_numeric(series):
                score += 4
                reasons.append("Numeric target candidate")

            if unique_count <= 1:
                score -= 5
                reasons.append("Constant column")

            if unique_ratio > 0.95:
                score -= 1
                reasons.append("Very high uniqueness")

        else:
            if unique_count > 1:
                score += 1

        if unique_count <= 1:
            score -= 5

        return {
            "column": column,
            "score": score,
            "reasons": reasons,
            "unique_count": unique_count,
            "unique_ratio": round(unique_ratio, 4),
            "is_candidate": score >= 2,
        }

    def detect_target_column(self, dataframe, task):
        """
        Target detection is based on column characteristics and names.
        It never assumes the last column is the target.
        """
        candidates = []

        for column in dataframe.columns:
            result = self.score_target_column(
                column,
                dataframe[column],
                task,
            )

            if result["is_candidate"]:
                candidates.append(result)

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        if not candidates:
            return {
                "status": "not_found",
                "selected_column": None,
                "candidates": [],
                "requires_confirmation": True,
            }

        if len(candidates) > 1:
            top_score = candidates[0]["score"]
            second_score = candidates[1]["score"]

            # Similar scores mean the target is not sufficiently clear.
            if top_score - second_score <= 1:
                return {
                    "status": "ambiguous",
                    "selected_column": None,
                    "candidates": candidates,
                    "requires_confirmation": True,
                }

        return {
            "status": "detected",
            "selected_column": candidates[0]["column"],
            "candidates": candidates,
            "requires_confirmation": False,
        }

    # ---------------------------------------------------------
    # TARGET ANALYSIS
    # ---------------------------------------------------------

    def analyze_target(self, dataframe, target_column, task):
        if not target_column:
            return {
                "status": "not_applicable",
                "message": "No target column selected.",
            }

        if target_column not in dataframe.columns:
            return {
                "status": "failed",
                "message": (
                    f"Target column '{target_column}' does not exist."
                ),
            }

        series = dataframe[target_column]
        non_null = series.dropna()

        if non_null.empty:
            return {
                "status": "failed",
                "message": "Target column contains only missing values.",
            }

        result = {
            "column": target_column,
            "task": task,
            "missing_count": int(series.isna().sum()),
            "unique_count": int(series.nunique()),
            "data_type": str(series.dtype),
        }

        if task in {
            "classification",
            "text_classification",
            "sentiment_analysis",
        }:
            counts = (
                non_null.astype(str)
                .value_counts()
            )

            distribution = {
                str(label): int(count)
                for label, count in counts.items()
            }

            proportions = counts / counts.sum()

            result.update({
                "problem_type": (
                    "binary" if len(counts) == 2
                    else "multiclass"
                ),
                "class_distribution": distribution,
                "class_percentages": {
                    str(label): round(float(value * 100), 2)
                    for label, value in proportions.items()
                },
                "minority_class_percentage": round(
                    float(proportions.min() * 100), 2
                ),
                "majority_class_percentage": round(
                    float(proportions.max() * 100), 2
                ),
                "imbalance_ratio": round(
                    float(counts.max() / counts.min()), 2
                ),
                "is_imbalanced": (
                    float(counts.max() / counts.min()) >= 3
                ),
            })

        elif task in {"regression", "text_regression"}:
            numeric = pd.to_numeric(
                non_null,
                errors="coerce",
            )

            invalid_count = int(numeric.isna().sum())

            if invalid_count:
                return {
                    "status": "failed",
                    "message": (
                        "The selected regression target contains "
                        "non-numeric values. Please select a valid "
                        "numeric target or clean the dataset."
                    ),
                    "invalid_value_count": invalid_count,
                }

            result.update({
                "problem_type": "regression",
                "mean": self.safe_float(numeric.mean()),
                "median": self.safe_float(numeric.median()),
                "std": self.safe_float(numeric.std()),
                "min": self.safe_float(numeric.min()),
                "max": self.safe_float(numeric.max()),
            })

        result["status"] = "analyzed"
        return result

    # ---------------------------------------------------------
    # TEXT ANALYSIS
    # ---------------------------------------------------------

    def analyze_text_column(self, dataframe, text_column):
        if not text_column:
            return {
                "status": "not_applicable",
                "message": "No text column selected.",
            }

        if text_column not in dataframe.columns:
            return {
                "status": "failed",
                "message": (
                    f"Text column '{text_column}' does not exist."
                ),
            }

        series = dataframe[text_column]
        non_null = series.dropna().astype(str)
        non_empty = non_null[non_null.str.strip() != ""]

        if non_empty.empty:
            return {
                "status": "failed",
                "message": (
                    "The selected text column contains no usable text."
                ),
            }

        lengths = non_empty.str.len()
        word_counts = non_empty.str.split().str.len()

        return {
            "status": "analyzed",
            "column": text_column,
            "total_values": int(len(series)),
            "missing_count": int(series.isna().sum()),
            "empty_text_count": int(
                (non_null.str.strip() == "").sum()
            ),
            "usable_text_count": int(len(non_empty)),
            "duplicate_text_count": int(
                non_empty.duplicated().sum()
            ),
            "average_text_length": round(
                float(lengths.mean()), 2
            ),
            "median_text_length": round(
                float(lengths.median()), 2
            ),
            "maximum_text_length": int(lengths.max()),
            "minimum_text_length": int(lengths.min()),
            "average_word_count": round(
                float(word_counts.mean()), 2
            ),
            "maximum_word_count": int(word_counts.max()),
        }

    # ---------------------------------------------------------
    # DATA QUALITY
    # ---------------------------------------------------------

    def inspect_data_quality(self, dataframe):
        missing_values = {
            column: int(count)
            for column, count in dataframe.isna().sum().items()
            if count > 0
        }

        duplicate_rows = int(
            dataframe.duplicated().sum()
        )

        constant_columns = [
            column
            for column in dataframe.columns
            if dataframe[column].nunique(dropna=True) <= 1
        ]

        all_missing_columns = [
            column
            for column in dataframe.columns
            if dataframe[column].isna().all()
        ]

        warnings = []

        if duplicate_rows:
            warnings.append(
                f"{duplicate_rows} duplicate rows were found."
            )

        if missing_values:
            warnings.append(
                "Missing values were found in one or more columns."
            )

        if constant_columns:
            warnings.append(
                f"Constant columns detected: {constant_columns}"
            )

        if all_missing_columns:
            warnings.append(
                f"Columns containing only missing values: "
                f"{all_missing_columns}"
            )

        return {
            "missing_values": missing_values,
            "duplicate_row_count": duplicate_rows,
            "constant_columns": constant_columns,
            "all_missing_columns": all_missing_columns,
            "warnings": warnings,
        }

    # ---------------------------------------------------------
    # MAIN ANALYSIS
    # ---------------------------------------------------------

    def analyze(
        self,
        dataset_path=None,
        domain="ml",
        task=None,
        target_column=None,
        text_column=None,
    ):
        if domain not in {"ml", "nlp"}:
            return self._empty_result(
                "failed",
                f"Unsupported domain: {domain}",
            )

        if not task:
            return self._empty_result(
                "failed",
                "A project task is required for dataset analysis.",
            )

        if dataset_path is None:
            return self._empty_result(
                "awaiting_dataset",
                "Please upload a dataset to continue.",
                domain=domain,
                task=task,
            )

        try:
            dataframe = self.load_dataset(dataset_path)

        except Exception as error:
            return self._empty_result(
                "failed",
                f"Dataset loading failed: {error}",
                domain=domain,
                task=task,
            )

        # 1. Basic dataset information.
        basic_info = {
            "file_name": Path(dataset_path).name,
            "file_extension": Path(dataset_path).suffix.lower(),
            "row_count": int(dataframe.shape[0]),
            "column_count": int(dataframe.shape[1]),
            "column_names": dataframe.columns.tolist(),
            "memory_usage_mb": round(
                float(
                    dataframe.memory_usage(deep=True).sum()
                    / (1024 * 1024)
                ),
                2,
            ),
        }

        # 2. Column profiles and quality.
        column_profiles = self.profile_columns(dataframe)
        data_quality = self.inspect_data_quality(dataframe)

        # 3. Determine whether this task requires text input.
        is_nlp_text_task = domain == "nlp" or task == "text_regression"

        # 4. Detect text column when applicable.
        text_detection = {
            "status": "not_applicable",
            "selected_column": None,
            "candidates": [],
            "requires_confirmation": False,
        }

        selected_text_column = text_column

        if is_nlp_text_task:
            text_detection = self.detect_text_columns(dataframe)

            if selected_text_column is None:
                selected_text_column = text_detection[
                    "selected_column"
                ]

            elif selected_text_column not in dataframe.columns:
                return self._empty_result(
                    "failed",
                    f"Text column '{selected_text_column}' does not exist.",
                    domain=domain,
                    task=task,
                )

        # 5. Detect target for supervised tasks.
        target_detection = {
            "status": "not_required",
            "selected_column": None,
            "candidates": [],
            "requires_confirmation": False,
        }

        selected_target_column = target_column

        target_required = task in self.SUPERVISED_TASKS

        target_optional = task == "anomaly_detection"

        if target_required or target_optional:
            target_detection = self.detect_target_column(
                dataframe,
                task,
            )

            if selected_target_column is None:
                selected_target_column = target_detection[
                    "selected_column"
                ]

            elif selected_target_column not in dataframe.columns:
                return self._empty_result(
                    "failed",
                    f"Target column '{selected_target_column}' "
                    f"does not exist.",
                    domain=domain,
                    task=task,
                )

        # 6. Analyze target and text data.
        target_analysis = {
            "status": "not_required",
        }

        if target_required and selected_target_column is None:
            target_analysis = {
                "status": "awaiting_target",
                "message": (
                    "A target column must be selected for "
                    "supervised training."
                ),
            }

        elif selected_target_column is not None:
            target_analysis = self.analyze_target(
                dataframe,
                selected_target_column,
                task,
            )

            if target_analysis.get("status") == "failed":
                return self._empty_result(
                    "requires_user_input",
                    target_analysis["message"],
                    domain=domain,
                    task=task,
                    target_detection=target_detection,
                    target_analysis=target_analysis,
                )

        text_analysis = {
            "status": "not_required",
        }

        if is_nlp_text_task and selected_text_column is None:
            text_analysis = {
                "status": "awaiting_text_column",
                "message": (
                    "Please select the column containing the text."
                ),
            }

        elif selected_text_column is not None:
            text_analysis = self.analyze_text_column(
                dataframe,
                selected_text_column,
            )

            if text_analysis.get("status") == "failed":
                return self._empty_result(
                    "requires_user_input",
                    text_analysis["message"],
                    domain=domain,
                    task=task,
                    text_detection=text_detection,
                    text_analysis=text_analysis,
                )

        # 7. Identify remaining feature columns.
        excluded_columns = set()

        if selected_target_column:
            excluded_columns.add(selected_target_column)

        if selected_text_column:
            excluded_columns.add(selected_text_column)

        feature_columns = [
            column
            for column in dataframe.columns
            if column not in excluded_columns
        ]

        # 8. Determine whether user input is needed.
        clarification_reasons = []

        if target_required and selected_target_column is None:
            clarification_reasons.append(
                "Select the target column."
            )

        if target_required and target_detection.get(
            "requires_confirmation"
        ):
            clarification_reasons.append(
                "Confirm the target column because detection is ambiguous."
            )

        if is_nlp_text_task and selected_text_column is None:
            clarification_reasons.append(
                "Select the text column."
            )

        if is_nlp_text_task and text_detection.get(
            "requires_confirmation"
        ) and text_column is None:
            clarification_reasons.append(
                "Confirm the text column because detection is ambiguous."
            )

        if target_required and not feature_columns:
            clarification_reasons.append(
                "The dataset has no remaining feature columns."
            )

        # 9. Construct result.
        result = {
            "success": True,
            "status": (
                "requires_user_input"
                if clarification_reasons
                else "analyzed"
            ),
            "message": (
                "Dataset analysis completed."
                if not clarification_reasons
                else "Dataset analysis needs user confirmation."
            ),

            "domain": domain,
            "task": task,

            "dataset": basic_info,
            "column_profiles": column_profiles,
            "data_quality": data_quality,

            "target_detection": target_detection,
            "target_column": selected_target_column,
            "target_analysis": target_analysis,

            "text_detection": text_detection,
            "text_column": selected_text_column,
            "text_analysis": text_analysis,

            "feature_columns": feature_columns,

            "target_required": target_required,
            "target_optional": target_optional,

            "clarification_reasons": clarification_reasons,
        }

        return result


# -------------------------------------------------------------
# PUBLIC FUNCTION
# -------------------------------------------------------------

def analyze_dataset(
    dataset_path=None,
    domain="ml",
    task=None,
    target_column=None,
    text_column=None,
):
    analyzer = DatasetAnalyzer()

    return analyzer.analyze(
        dataset_path=dataset_path,
        domain=domain,
        task=task,
        target_column=target_column,
        text_column=text_column,
    )
