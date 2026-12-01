"""Módulo de avaliação estatística e hierárquica para classificadores Ultralytics YOLO.

Projetado para classificação multiclasse fortemente desbalanceada e arquiteturas
hierárquicas em cascata (ex.: Ordem -> Família com Ultralytics YOLO26-cls).
"""

from __future__ import annotations

import os
from collections import Counter

import json
import logging
import math
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

VALID_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)

# =============================================================================
# Exceções Customizadas
# =============================================================================


class MetricValidationError(ValueError):
    """Erro lançado quando tensores, rótulos ou probabilidades violam pré-condições."""


class ClassAlignmentError(KeyError):
    """Erro lançado quando o vocabulário do modelo YOLO diverge das classes canônicas."""


# =============================================================================
# Configurações e Estruturas de Resultado
# =============================================================================


@dataclass(frozen=True)
class EvaluationConfig:
    """Parâmetros de rigor numérico, agregação e roteamento hierárquico."""

    eps: float = 1e-15
    exclude_absent_from_macro: bool = True
    strict_probabilities: bool = False
    prob_sum_atol: float = 1e-3
    temperature: float = 1.0
    routing_mode: Literal["hard", "soft_topk"] = "hard"
    soft_routing_topk_orders: int = 5
    batch_size: int = 64
    imgsz: int | None = None
    device: str | int | None = None
    quantize: str | bool | None = None  # ex.: "fp16", "int8" ou None (FP32)
    verbose_yolo: bool = False

    def __post_init__(self) -> None:
        if not (0.0 < self.eps < 1e-2):
            raise MetricValidationError(f"eps deve estar em (0, 1e-2), recebido: {self.eps}")
        if self.temperature <= 0.0:
            raise MetricValidationError(
                f"temperature deve ser estritamente positiva, recebido: {self.temperature}"
            )
        if self.soft_routing_topk_orders < 1:
            raise MetricValidationError("soft_routing_topk_orders deve ser >= 1.")
        if self.batch_size < 1:
            raise MetricValidationError("batch_size deve ser >= 1.")


@dataclass(frozen=True)
class ClassMetricRow:
    """Métricas detalhadas para uma única classe."""

    class_idx: int
    class_name: str
    support: int
    predicted_count: int
    precision: float
    recall: float
    f1: float
    ap: float
    roc_auc: float


@dataclass(frozen=True)
class ConfusionMatrixResult:
    """Encapsula a matriz de confusão bruta e normalizada por classe verdadeira."""

    labels: tuple[str, ...]
    matrix: np.ndarray  # shape (C, C), dtype int64
    normalized_by_true: np.ndarray  # shape (C, C), dtype float64

    def to_dict(self, include_normalized: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "labels": list(self.labels),
            "matrix": self.matrix.tolist(),
        }
        if include_normalized:
            payload["normalized_by_true"] = np.round(self.normalized_by_true, 6).tolist()
        return payload


@dataclass(frozen=True)
class EvaluationDiagnostics:
    """Metadados de sanidade, edge cases e possíveis degradações silenciosas."""

    num_samples: int
    num_classes: int
    effective_top5_k: int
    sanitized_prob_rows: int
    absent_classes: tuple[str, ...]
    never_predicted_classes: tuple[str, ...]
    undefined_auc_classes: tuple[str, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ClassificationMetricsReport:
    """Relatório consolidado de métricas multiclasse + matriz de confusão."""

    top1_accuracy: float
    top5_accuracy: float
    ap_macro: float
    map_weighted: float
    f1_macro: float
    f1_weighted: float
    f1_micro: float
    precision_macro: float
    recall_macro: float
    roc_auc_macro: float
    log_loss: float
    per_class: dict[str, ClassMetricRow]
    confusion_matrix: ConfusionMatrixResult
    diagnostics: EvaluationDiagnostics

    def summary_dict(self) -> dict[str, float]:
        """Retorna dicionário plano apenas com os escalares principais."""
        return {
            "top1_accuracy": self.top1_accuracy,
            "top5_accuracy": self.top5_accuracy,
            "ap_macro": self.ap_macro,
            "map_weighted": self.map_weighted,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "f1_micro": self.f1_micro,
            "precision_macro": self.precision_macro,
            "recall_macro": self.recall_macro,
            "roc_auc_macro": self.roc_auc_macro,
            "log_loss": self.log_loss,
        }

    def to_dict(self, include_confusion_matrix: bool = True) -> dict[str, Any]:
        """Serializa o relatório completo para JSON/tracking (MLflow, W&B)."""
        data: dict[str, Any] = {
            "metrics": self.summary_dict(),
            "per_class": {k: asdict(v) for k, v in self.per_class.items()},
            "diagnostics": asdict(self.diagnostics),
        }
        if include_confusion_matrix:
            data["confusion_matrix"] = self.confusion_matrix.to_dict(include_normalized=True)
        return data

    def to_json(self, indent: int = 2, include_confusion_matrix: bool = True) -> str:
        """Exporta o relatório em JSON válido (convertendo NaN para null)."""
        raw = self.to_dict(include_confusion_matrix=include_confusion_matrix)
        return json.dumps(_sanitize_json_nans(raw), indent=indent, ensure_ascii=False)


@dataclass(frozen=True)
class HierarchicalEvaluationReport:
    """Relatório completo da arquitetura hierárquica (Ordem + Família)."""

    order_metrics: ClassificationMetricsReport
    family_end_to_end_metrics: ClassificationMetricsReport | None = None
    family_conditional_metrics: dict[str, ClassificationMetricsReport] = field(
        default_factory=dict
    )
    error_attribution: dict[str, float] = field(default_factory=dict)

    def to_dict(self, include_confusion_matrix: bool = False) -> dict[str, Any]:
        return {
            "order_metrics": self.order_metrics.to_dict(include_confusion_matrix),
            "family_end_to_end_metrics": (
                self.family_end_to_end_metrics.to_dict(include_confusion_matrix)
                if self.family_end_to_end_metrics is not None
                else None
            ),
            "family_conditional_metrics": {
                ordem: rep.to_dict(include_confusion_matrix)
                for ordem, rep in self.family_conditional_metrics.items()
            },
            "error_attribution": dict(self.error_attribution),
        }


# =============================================================================
# Utilitários Numéricos e de Conversão Segura
# =============================================================================


def _sanitize_json_nans(obj: Any) -> Any:
    """Substitui recursivamente floats NaN/Inf por None para compatibilidade JSON estrita."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_nans(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_nans(v) for v in obj]
    return obj


def to_numpy_float64(tensor_or_array: Any) -> np.ndarray:
    """Converte tensores PyTorch (CUDA/CPU, fp16/bf16/fp32) ou sequências para NumPy float64."""
    if hasattr(tensor_or_array, "detach") and hasattr(tensor_or_array, "cpu"):
        arr = tensor_or_array.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_array)
    return np.asarray(arr, dtype=np.float64)


def to_numpy_int64(tensor_or_array: Any) -> np.ndarray:
    """Converte rótulos inteiros (Torch/NumPy/list) para array 1D int64."""
    if hasattr(tensor_or_array, "detach") and hasattr(tensor_or_array, "cpu"):
        arr = tensor_or_array.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_array)
    arr = np.asarray(arr)
    if arr.ndim != 1:
        raise MetricValidationError(f"y_true deve ser 1D, recebido shape={arr.shape}.")
    if not np.issubdtype(arr.dtype, np.integer):
        raise MetricValidationError(
            f"y_true deve conter índices inteiros, recebido dtype={arr.dtype}."
        )
    return arr.astype(np.int64, copy=False)


def compute_top_k_accuracy(y_true: np.ndarray, y_prob: np.ndarray, k: int) -> tuple[float, int]:
    """Calcula Top-k Accuracy de forma vetorizada e segura para qualquer C >= 1.

    Evita o bug do sklearn.metrics.top_k_accuracy_score para C == 2 com matriz (N, 2)
    e faz clamping determinístico quando C < k. Utiliza argsort estável para garantir
    consistência exata com np.argmax quando k == 1 (mesmo em empates).
    """
    n_samples, n_classes = y_prob.shape
    if n_samples == 0:
        return float("nan"), 0
    k_eff = min(k, n_classes)
    if k_eff == n_classes:
        return 1.0, k_eff
    top_k_indices = np.argsort(-y_prob, axis=1, kind="stable")[:, :k_eff]
    hits = np.any(top_k_indices == y_true[:, None], axis=1)
    return float(np.mean(hits)), k_eff


def apply_temperature_scaling(
    y_prob: np.ndarray,
    temperature: float,
    eps: float = 1e-15,
) -> np.ndarray:
    """Aplica calibração pós-hoc por temperatura no espaço de log-probabilidades."""
    if math.isclose(temperature, 1.0, rel_tol=1e-9):
        return y_prob
    clipped = np.clip(y_prob, eps, 1.0)
    scaled_logits = np.log(clipped) / temperature
    scaled_logits -= np.max(scaled_logits, axis=1, keepdims=True)
    exp_logits = np.exp(scaled_logits)
    return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


# =============================================================================
# Motor Estatístico Puro (Framework-Agnostic)
# =============================================================================


class MulticlassMetricsEngine:
    """Calcula métricas multiclasse exatas com proteção total contra edge cases."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()

    def _validate_and_sanitize(
        self,
        y_true: Any,
        y_prob: Any,
        class_names: Sequence[str] | None,
    ) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], int, list[str]]:
        """Valida dimensões, índices e integridade do simplex de probabilidades."""
        y_true_arr = to_numpy_int64(y_true)
        y_prob_arr = to_numpy_float64(y_prob)

        if y_prob_arr.ndim != 2:
            raise MetricValidationError(
                f"y_prob deve ter shape (N, C), recebido shape={y_prob_arr.shape}."
            )

        n_samples, n_classes = y_prob_arr.shape
        if n_samples == 0 or n_classes == 0:
            raise MetricValidationError(
                f"y_prob não pode ser vazio, recebido shape={y_prob_arr.shape}."
            )
        if y_true_arr.shape[0] != n_samples:
            raise MetricValidationError(
                f"Desalinhamento de amostras: len(y_true)={y_true_arr.shape[0]} != "
                f"y_prob.shape[0]={n_samples}."
            )

        if class_names is None:
            resolved_names = tuple(f"class_{i}" for i in range(n_classes))
        else:
            if len(class_names) != n_classes:
                raise ClassAlignmentError(
                    f"len(class_names)={len(class_names)} difere de C={n_classes} em y_prob."
                )
            if len(set(class_names)) != len(class_names):
                raise ClassAlignmentError("class_names contém rótulos duplicados.")
            resolved_names = tuple(str(name) for name in class_names)

        min_lbl, max_lbl = int(np.min(y_true_arr)), int(np.max(y_true_arr))
        if min_lbl < 0 or max_lbl >= n_classes:
            raise MetricValidationError(
                f"Rótulos em y_true fora do intervalo [0, {n_classes - 1}]: "
                f"min={min_lbl}, max={max_lbl}."
            )

        diag_warnings: list[str] = []
        probs = y_prob_arr.copy()

        # 1. Checagem de NaN, Inf e valores negativos
        non_finite_rows = ~np.all(np.isfinite(probs), axis=1)
        negative_rows = np.any(probs < -self.config.prob_sum_atol, axis=1)
        bad_rows = non_finite_rows | negative_rows

        if np.any(bad_rows):
            n_bad = int(np.sum(bad_rows))
            msg = f"Detectadas {n_bad} linha(s) com probabilidades NaN, Inf ou negativas."
            if self.config.strict_probabilities:
                raise MetricValidationError(msg)
            diag_warnings.append(f"{msg} Substituídas por distribuição uniforme 1/C.")
            probs[bad_rows] = 1.0 / n_classes

        # Clipping de ruído numérico negativo mínimo (ex.: -1e-9 em fp16/fp32)
        probs = np.maximum(probs, 0.0)

        # 2. Checagem de normalização do simplex
        row_sums = np.sum(probs, axis=1, keepdims=True)
        zero_sum_rows = (row_sums[:, 0] <= self.config.eps)
        unnormalized_rows = (~zero_sum_rows) & (
            np.abs(row_sums[:, 0] - 1.0) > self.config.prob_sum_atol
        )

        sanitized_count = int(np.sum(bad_rows | zero_sum_rows | unnormalized_rows))

        if np.any(zero_sum_rows):
            n_zero = int(np.sum(zero_sum_rows))
            msg = f"Detectadas {n_zero} linha(s) com soma de probabilidades igual a zero."
            if self.config.strict_probabilities:
                raise MetricValidationError(msg)
            diag_warnings.append(f"{msg} Substituídas por distribuição uniforme 1/C.")
            probs[zero_sum_rows] = 1.0 / n_classes
            row_sums = np.sum(probs, axis=1, keepdims=True)

        if np.any(unnormalized_rows):
            n_unnorm = int(np.sum(unnormalized_rows))
            msg = (
                f"Detectadas {n_unnorm} linha(s) fora do simplex "
                f"(|sum(p) - 1| > {self.config.prob_sum_atol})."
            )
            if self.config.strict_probabilities:
                raise MetricValidationError(msg)
            diag_warnings.append(f"{msg} Renormalizadas em float64.")

        # Sempre renormaliza em float64 para garantir soma exata = 1.0
        probs = probs / row_sums

        # Calibração pós-hoc opcional
        if not math.isclose(self.config.temperature, 1.0, rel_tol=1e-9):
            probs = apply_temperature_scaling(probs, self.config.temperature, self.config.eps)

        return y_true_arr, probs, resolved_names, sanitized_count, diag_warnings

    def evaluate(
        self,
        y_true: Any,
        y_prob: Any,
        class_names: Sequence[str] | None = None,
    ) -> ClassificationMetricsReport:
        """Executa a avaliação completa sobre vetores de ground-truth e probabilidades."""
        y_true_arr, probs, resolved_names, sanitized_rows, diag_warnings = (
            self._validate_and_sanitize(y_true, y_prob, class_names)
        )
        n_samples, n_classes = probs.shape
        all_labels = np.arange(n_classes, dtype=np.int64)

        # Predição Top-1 determinística
        y_pred = np.argmax(probs, axis=1)

        # 1. Top-1 e Top-5 Accuracy
        top1_acc, _ = compute_top_k_accuracy(y_true_arr, probs, k=1)
        top5_acc, eff_top5 = compute_top_k_accuracy(y_true_arr, probs, k=5)
        if eff_top5 < 5:
            diag_warnings.append(
                f"Número de classes ({n_classes}) < 5: Top-5 Accuracy ajustada para Top-{eff_top5}."
            )

        # 2. Matriz de Confusão (bruta e normalizada por suporte real)
        cm_raw = confusion_matrix(y_true_arr, y_pred, labels=all_labels).astype(np.int64)
        row_sums = cm_raw.sum(axis=1, keepdims=True)
        cm_norm = np.divide(
            cm_raw.astype(np.float64),
            row_sums,
            out=np.zeros_like(cm_raw, dtype=np.float64),
            where=row_sums > 0,
        )
        cm_result = ConfusionMatrixResult(
            labels=resolved_names,
            matrix=cm_raw,
            normalized_by_true=cm_norm,
        )

        # 3. Precision, Recall, F1 (por classe e agregados)
        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
            y_true_arr,
            y_pred,
            labels=all_labels,
            average=None,
            zero_division=0,
        )
        pred_counts = np.bincount(y_pred, minlength=n_classes)
        present_true_mask = sup_cls > 0
        active_mask = (sup_cls > 0) | (pred_counts > 0)

        absent_classes = tuple(
            resolved_names[i] for i in range(n_classes) if not present_true_mask[i]
        )
        never_predicted_classes = tuple(
            resolved_names[i] for i in range(n_classes) if pred_counts[i] == 0
        )

        if absent_classes:
            diag_warnings.append(
                f"{len(absent_classes)} classe(s) sem amostras em y_true: "
                f"{', '.join(absent_classes[:5])}"
                f"{'...' if len(absent_classes) > 5 else ''}."
            )

        if self.config.exclude_absent_from_macro:
            precision_macro = (
                float(np.mean(p_cls[active_mask])) if np.any(active_mask) else float("nan")
            )
            recall_macro = (
                float(np.mean(r_cls[present_true_mask]))
                if np.any(present_true_mask)
                else float("nan")
            )
            f1_macro = (
                float(np.mean(f1_cls[active_mask])) if np.any(active_mask) else float("nan")
            )
        else:
            precision_macro = float(np.mean(p_cls))
            recall_macro = float(np.mean(r_cls))
            f1_macro = float(np.mean(f1_cls))

        f1_weighted = float(
            f1_score(y_true_arr, y_pred, labels=all_labels, average="weighted", zero_division=0)
        )
        f1_micro = float(
            f1_score(y_true_arr, y_pred, labels=all_labels, average="micro", zero_division=0)
        )

        # 4. Average Precision (AP Macro & mAP Weighted) e ROC-AUC (OvR Macro)
        ap_per_class = np.full(n_classes, np.nan, dtype=np.float64)
        auc_per_class = np.full(n_classes, np.nan, dtype=np.float64)
        undefined_auc_classes: list[str] = []

        for idx in range(n_classes):
            pos_count = int(sup_cls[idx])
            if pos_count > 0:
                y_bin = (y_true_arr == idx).astype(np.int32)
                ap_per_class[idx] = float(average_precision_score(y_bin, probs[:, idx]))
                if pos_count < n_samples:
                    auc_per_class[idx] = float(roc_auc_score(y_bin, probs[:, idx]))
                else:
                    undefined_auc_classes.append(resolved_names[idx])
            else:
                undefined_auc_classes.append(resolved_names[idx])

        valid_ap_mask = ~np.isnan(ap_per_class)
        if np.any(valid_ap_mask):
            if self.config.exclude_absent_from_macro:
                ap_macro = float(np.mean(ap_per_class[valid_ap_mask]))
            else:
                ap_macro = float(np.mean(np.nan_to_num(ap_per_class, nan=0.0)))
            map_weighted = float(
                np.average(ap_per_class[valid_ap_mask], weights=sup_cls[valid_ap_mask])
            )
        else:
            ap_macro = float("nan")
            map_weighted = float("nan")

        valid_auc_mask = ~np.isnan(auc_per_class)
        if np.any(valid_auc_mask):
            roc_auc_macro = float(np.mean(auc_per_class[valid_auc_mask]))
        else:
            roc_auc_macro = float("nan")
            diag_warnings.append("ROC-AUC Macro indefinida (menos de 2 classes presentes em y_true).")

        # 5. Log-Loss (Multiclass Cross-Entropy) com clipping explícito e suporte a C == 1
        clipped = np.clip(probs, self.config.eps, 1.0 - self.config.eps)
        clipped = clipped / np.sum(clipped, axis=1, keepdims=True)
        if n_classes == 1:
            loss_val = float(-np.mean(np.log(clipped[:, 0])))
        else:
            loss_val = float(log_loss(y_true_arr, clipped, labels=all_labels))

        # 6. Consolidação por classe
        per_class_report: dict[str, ClassMetricRow] = {}
        for idx, name in enumerate(resolved_names):
            per_class_report[name] = ClassMetricRow(
                class_idx=idx,
                class_name=name,
                support=int(sup_cls[idx]),
                predicted_count=int(pred_counts[idx]),
                precision=float(p_cls[idx]),
                recall=float(r_cls[idx]),
                f1=float(f1_cls[idx]),
                ap=float(ap_per_class[idx]),
                roc_auc=float(auc_per_class[idx]),
            )

        diagnostics = EvaluationDiagnostics(
            num_samples=n_samples,
            num_classes=n_classes,
            effective_top5_k=eff_top5,
            sanitized_prob_rows=sanitized_rows,
            absent_classes=absent_classes,
            never_predicted_classes=never_predicted_classes,
            undefined_auc_classes=tuple(undefined_auc_classes),
            warnings=tuple(diag_warnings),
        )

        for warn_msg in diag_warnings:
            logger.warning(warn_msg)

        return ClassificationMetricsReport(
            top1_accuracy=top1_acc,
            top5_accuracy=top5_acc,
            ap_macro=ap_macro,
            map_weighted=map_weighted,
            f1_macro=f1_macro,
            f1_weighted=f1_weighted,
            f1_micro=f1_micro,
            precision_macro=precision_macro,
            recall_macro=recall_macro,
            roc_auc_macro=roc_auc_macro,
            log_loss=loss_val,
            per_class=per_class_report,
            confusion_matrix=cm_result,
            diagnostics=diagnostics,
        )


# =============================================================================
# Extrator Seguro para Modelos Ultralytics YOLO-cls
# =============================================================================


class YOLOPredictionExtractor:
    """Extrai e alinha probabilidades de modelos Ultralytics YOLO-cls sem estourar VRAM/RAM."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config or EvaluationConfig()

    @staticmethod
    def resolve_class_names(model: Any) -> list[str]:
        """Obtém a lista ordenada de classes declaradas internamente no modelo YOLO."""
        names = getattr(model, "names", None)
        if not isinstance(names, Mapping) or len(names) == 0:
            raise ClassAlignmentError("O modelo YOLO não expõe um dicionário 'names' válido.")
        sorted_keys = sorted(names.keys())
        expected_keys = list(range(len(sorted_keys)))
        if sorted_keys != expected_keys:
            raise ClassAlignmentError(
                f"Índices de model.names não são contíguos a partir de 0: {sorted_keys}."
            )
        return [str(names[k]) for k in sorted_keys]

    @staticmethod
    def build_alignment_permutation(
        model_names: Mapping[int, str],
        canonical_classes: Sequence[str],
    ) -> np.ndarray:
        """Constrói índice de permutação para alinhar probs.data à ordem de canonical_classes.

        Retorna perm tal que aligned_probs = raw_probs[perm].
        """
        name_to_model_idx = {str(v): int(k) for k, v in model_names.items()}
        canonical_set = set(canonical_classes)
        model_set = set(name_to_model_idx.keys())

        missing_in_model = canonical_set - model_set
        extra_in_model = model_set - canonical_set
        if missing_in_model or extra_in_model:
            raise ClassAlignmentError(
                f"Divergência entre model.names e canonical_classes. "
                f"Ausentes no modelo: {sorted(missing_in_model)} | "
                f"Extras no modelo: {sorted(extra_in_model)}."
            )

        return np.array([name_to_model_idx[name] for name in canonical_classes], dtype=np.int64)

    def predict_probabilities(
        self,
        model: Any,
        sources: Sequence[Any],
        canonical_classes: Sequence[str] | None = None,
    ) -> tuple[np.ndarray, list[str]]:
        """Executa inferência em streaming (lotes) e retorna matriz (N, C) alinhada em float64."""
        if model is None:
            raise MetricValidationError("Modelo YOLO recebido é None (não carregado em memória).")
        n_samples = len(sources)
        if n_samples == 0:
            raise MetricValidationError("Lista de imagens/fontes para avaliação está vazia.")

        model_names_list = self.resolve_class_names(model)
        target_classes = list(canonical_classes) if canonical_classes is not None else model_names_list
        n_classes = len(target_classes)

        probs_matrix = np.empty((n_samples, n_classes), dtype=np.float64)
        perm: np.ndarray | None = None
        
        predict_kwargs: dict[str, Any] = {
            "stream": True,
            "verbose": self.config.verbose_yolo,
        }
        if self.config.device is not None:
            predict_kwargs["device"] = self.config.device
        if self.config.imgsz is not None:
            predict_kwargs["imgsz"] = self.config.imgsz
        if self.config.quantize is not None:
            predict_kwargs["quantize"] = self.config.quantize

        cursor = 0
        for start in range(0, n_samples, self.config.batch_size):
            batch_sources = list(sources[start : start + self.config.batch_size])
            results_stream = model.predict(batch_sources, **predict_kwargs)

            for res in results_stream:
                probs_obj = getattr(res, "probs", None)
                if probs_obj is None or getattr(probs_obj, "data", None) is None:
                    raise MetricValidationError(
                        "Resultado do YOLO não contém 'probs.data'. "
                        "Verifique se o peso carregado é de classificação (*-cls)."
                    )

                if perm is None:
                    res_names = getattr(res, "names", None) or getattr(model, "names", None)
                    perm = self.build_alignment_permutation(res_names, target_classes)

                raw_vec = to_numpy_float64(probs_obj.data).reshape(-1)
                if raw_vec.shape[0] != len(perm):
                    raise MetricValidationError(
                        f"Dimensão de probs.data ({raw_vec.shape[0]}) diverge do esperado ({len(perm)})."
                    )
                probs_matrix[cursor] = raw_vec[perm]
                cursor += 1

        if cursor != n_samples:
            raise MetricValidationError(
                f"Número de predições retornadas ({cursor}) difere das entradas ({n_samples})."
            )

        return probs_matrix, target_classes


# =============================================================================
# Orquestrador Hierárquico (Compatível com ClassificadorHierarquico)
# =============================================================================


class HierarchicalEvaluator:
    """Avalia uma instância ClassificadorHierarquico já carregada em memória.

    Suporta:
      1. Avaliação isolada do Nível 1 (Ordem - 28 classes).
      2. Avaliação Condicional/Oracle do Nível 2 (Família por Ordem verdadeira).
      3. Avaliação End-to-End do Nível 2 (Hard Routing ou Soft Top-K Chain Rule)
         com atribuição de erro hierárquico.
      4. Avaliação direta a partir de matrizes de probabilidade já em memória.
    """

    def __init__(
        self,
        modelo_hierarquico: Any | None = None,
        config: EvaluationConfig | None = None,
    ) -> None:
        self.modelo = modelo_hierarquico
        self.config = config or EvaluationConfig()
        self.engine = MulticlassMetricsEngine(self.config)
        self.extractor = YOLOPredictionExtractor(self.config)

    def evaluate_from_probabilities(
        self,
        y_true: Any,
        y_prob: Any,
        class_names: Sequence[str],
    ) -> ClassificationMetricsReport:
        """Atalho direto para avaliar predições já extraídas em memória (tensores/NumPy)."""
        return self.engine.evaluate(y_true=y_true, y_prob=y_prob, class_names=class_names)

    def evaluate_order_level(
        self,
        sources: Sequence[Any],
        y_true_orders: Sequence[str] | Sequence[int],
        canonical_orders: Sequence[str] | None = None,
    ) -> tuple[ClassificationMetricsReport, np.ndarray, list[str]]:
        """Avalia o classificador de Ordem (Nível 1) e retorna o relatório e as probabilidades."""
        if self.modelo is None or getattr(self.modelo, "classificador_ordem", None) is None:
            raise MetricValidationError(
                "modelo_hierarquico.classificador_ordem não está carregado em memória."
            )

        order_model = self.modelo.classificador_ordem
        if canonical_orders is None:
            canonical_orders = self.extractor.resolve_class_names(order_model)

        order_probs, resolved_orders = self.extractor.predict_probabilities(
            model=order_model,
            sources=sources,
            canonical_classes=canonical_orders,
        )
        y_true_idx = self._encode_labels(y_true_orders, resolved_orders)
        report = self.engine.evaluate(
            y_true=y_true_idx,
            y_prob=order_probs,
            class_names=resolved_orders,
        )
        return report, order_probs, resolved_orders

    def evaluate_hierarchy(
        self,
        sources: Sequence[Any],
        y_true_orders: Sequence[str],
        y_true_families: Sequence[str] | None = None,
        canonical_orders: Sequence[str] | None = None,
        evaluate_conditional_families: bool = True,
    ) -> HierarchicalEvaluationReport:
        """Executa a avaliação completa de Ordem e, se fornecido y_true_families, de Família.

        Nota de nomenclatura: para evitar colisão entre nomes de famílias entre ordens
        distintas, o espaço global de famílias usa chaves compostas ``"{ordem}::{familia}"``.
        """
        if len(sources) != len(y_true_orders):
            raise MetricValidationError("sources e y_true_orders devem ter o mesmo comprimento.")

        order_report, order_probs, resolved_orders = self.evaluate_order_level(
            sources=sources,
            y_true_orders=y_true_orders,
            canonical_orders=canonical_orders,
        )

        if y_true_families is None:
            return HierarchicalEvaluationReport(order_metrics=order_report)

        if len(y_true_families) != len(sources):
            raise MetricValidationError("sources e y_true_families devem ter o mesmo comprimento.")

        family_models: Mapping[str, Any] = getattr(self.modelo, "classificador_familia", {})
        if not family_models:
            raise MetricValidationError(
                "modelo_hierarquico.classificador_familia está vazio ou ausente."
            )

        # Constrói vocabulário global de famílias a partir de todos os submodelos carregados
        order_to_family_names: dict[str, list[str]] = {}
        global_families: list[str] = []
        global_fam_to_idx: dict[str, int] = {}

        for ordem in resolved_orders:
            sub_model = family_models.get(ordem)
            if sub_model is None:
                continue
            fam_names = self.extractor.resolve_class_names(sub_model)
            order_to_family_names[ordem] = fam_names
            for fam in fam_names:
                key = f"{ordem}::{fam}"
                global_fam_to_idx[key] = len(global_families)
                global_families.append(key)

        if not global_families:
            raise MetricValidationError("Nenhum classificador de família está carregado em memória.")

        # Valida e codifica ground-truth global de famílias
        y_true_global_fam = np.empty(len(sources), dtype=np.int64)
        for i, (ord_lbl, fam_lbl) in enumerate(zip(y_true_orders, y_true_families)):
            composite = f"{ord_lbl}::{fam_lbl}"
            if composite not in global_fam_to_idx:
                raise ClassAlignmentError(
                    f"Par (ordem, família) '{composite}' não existe nos modelos carregados."
                )
            y_true_global_fam[i] = global_fam_to_idx[composite]

        # ---------------------------------------------------------------------
        # 1. Avaliação End-to-End (Hard Routing ou Soft Top-K Marginalization)
        # ---------------------------------------------------------------------
        n_samples = len(sources)
        n_global_fams = len(global_families)
        global_fam_probs = np.zeros((n_samples, n_global_fams), dtype=np.float64)

        if self.config.routing_mode == "hard":
            routed_orders_per_sample = np.argmax(order_probs, axis=1)[:, None]
        else:
            k_ord = min(self.config.soft_routing_topk_orders, len(resolved_orders))
            routed_orders_per_sample = np.argsort(-order_probs, axis=1, kind="stable")[:, :k_ord]

        # Agrupa índices de amostras por submodelo de ordem para inferência eficiente em batch
        order_idx_to_sample_indices: dict[int, list[int]] = {}
        for sample_i in range(n_samples):
            for ord_idx in routed_orders_per_sample[sample_i]:
                order_idx_to_sample_indices.setdefault(int(ord_idx), []).append(sample_i)

        for ord_idx, sample_indices in order_idx_to_sample_indices.items():
            ordem_name = resolved_orders[ord_idx]
            sub_model = family_models.get(ordem_name)
            if sub_model is None:
                continue

            sub_sources = [sources[i] for i in sample_indices]
            fam_names = order_to_family_names[ordem_name]
            sub_probs, _ = self.extractor.predict_probabilities(
                model=sub_model,
                sources=sub_sources,
                canonical_classes=fam_names,
            )

            col_indices = np.array(
                [global_fam_to_idx[f"{ordem_name}::{fam}"] for fam in fam_names],
                dtype=np.int64,
            )
            sample_idx_arr = np.array(sample_indices, dtype=np.int64)

            if self.config.routing_mode == "hard":
                # P(F | x) condicionada à ordem roteada (preserva calibração local)
                global_fam_probs[np.ix_(sample_idx_arr, col_indices)] = sub_probs
            else:
                # Regra da cadeia: P(O, F | x) = P(O | x) * P(F | O, x)
                p_order = order_probs[sample_idx_arr, ord_idx : ord_idx + 1]
                global_fam_probs[np.ix_(sample_idx_arr, col_indices)] += p_order * sub_probs

        family_e2e_report = self.engine.evaluate(
            y_true=y_true_global_fam,
            y_prob=global_fam_probs,
            class_names=global_families,
        )

        # ---------------------------------------------------------------------
        # 2. Avaliação Condicional / Oracle (por Ordem verdadeira)
        # ---------------------------------------------------------------------
        conditional_reports: dict[str, ClassificationMetricsReport] = {}
        oracle_correct_total = 0
        oracle_evaluated_total = 0

        if evaluate_conditional_families:
            true_order_to_indices: dict[str, list[int]] = {}
            for i, ord_lbl in enumerate(y_true_orders):
                true_order_to_indices.setdefault(str(ord_lbl), []).append(i)

            for ordem_name, indices in true_order_to_indices.items():
                sub_model = family_models.get(ordem_name)
                if sub_model is None or not indices:
                    continue
                fam_names = order_to_family_names[ordem_name]
                sub_sources = [sources[i] for i in indices]
                sub_y_true = self._encode_labels(
                    [y_true_families[i] for i in indices], fam_names
                )
                sub_probs, _ = self.extractor.predict_probabilities(
                    model=sub_model,
                    sources=sub_sources,
                    canonical_classes=fam_names,
                )
                cond_rep = self.engine.evaluate(
                    y_true=sub_y_true,
                    y_prob=sub_probs,
                    class_names=fam_names,
                )
                conditional_reports[ordem_name] = cond_rep
                oracle_correct_total += int(np.sum(np.argmax(sub_probs, axis=1) == sub_y_true))
                oracle_evaluated_total += len(indices)

        # ---------------------------------------------------------------------
        # 3. Atribuição de Erro Hierárquico
        # ---------------------------------------------------------------------
        y_true_ord_idx = self._encode_labels(y_true_orders, resolved_orders)
        y_pred_ord_idx = np.argmax(order_probs, axis=1)
        y_pred_fam_idx = np.argmax(global_fam_probs, axis=1)

        order_correct_mask = y_pred_ord_idx == y_true_ord_idx
        fam_correct_mask = y_pred_fam_idx == y_true_global_fam
        fam_error_mask = ~fam_correct_mask

        total_fam_errors = int(np.sum(fam_error_mask))
        errors_due_to_order = int(np.sum(fam_error_mask & (~order_correct_mask)))
        errors_given_right_order = int(np.sum(fam_error_mask & order_correct_mask))

        error_attribution = {
            "order_error_rate": float(1.0 - np.mean(order_correct_mask)),
            "end_to_end_family_error_rate": float(1.0 - np.mean(fam_correct_mask)),
            "joint_exact_match_accuracy": float(np.mean(order_correct_mask & fam_correct_mask)),
            "oracle_family_accuracy": (
                float(oracle_correct_total / oracle_evaluated_total)
                if oracle_evaluated_total > 0
                else float("nan")
            ),
            "cascaded_error_share_from_order": (
                float(errors_due_to_order / total_fam_errors)
                if total_fam_errors > 0
                else 0.0
            ),
            "family_error_share_given_correct_order": (
                float(errors_given_right_order / total_fam_errors)
                if total_fam_errors > 0
                else 0.0
            ),
        }

        return HierarchicalEvaluationReport(
            order_metrics=order_report,
            family_end_to_end_metrics=family_e2e_report,
            family_conditional_metrics=conditional_reports,
            error_attribution=error_attribution,
        )

    @staticmethod
    def _encode_labels(
        labels: Sequence[str] | Sequence[int],
        canonical_classes: Sequence[str],
    ) -> np.ndarray:
        """Converte rótulos em string ou int para índices canônicos int64."""
        if len(labels) == 0:
            raise MetricValidationError("Sequência de rótulos y_true está vazia.")
        first = labels[0]
        if isinstance(first, (int, np.integer)):
            return to_numpy_int64(labels)
        label_to_idx = {name: i for i, name in enumerate(canonical_classes)}
        encoded = np.empty(len(labels), dtype=np.int64)
        for i, lbl in enumerate(labels):
            key = str(lbl)
            if key not in label_to_idx:
                raise ClassAlignmentError(
                    f"Rótulo '{key}' em y_true não pertence às classes canônicas."
                )
            encoded[i] = label_to_idx[key]
        return encoded

    def evaluate_order_directory(
        self,
        val_dir: str | Path,
        split_subdir: str = "val",
        canonical_orders: Sequence[str] | None = None,
        strict_structure: bool = False,
    ) -> tuple[ClassificationMetricsReport, np.ndarray, list[str], HierarchicalDatasetIndex]:
        """Avalia apenas o Nível 1 (Ordem) lendo a estrutura <val_dir>/<Ordem>/val/<Familia>."""
        if self.modelo is None or getattr(self.modelo, "classificador_ordem", None) is None:
            raise MetricValidationError(
                "modelo_hierarquico.classificador_ordem não está carregado em memória."
            )

        resolved_canonical = (
            list(canonical_orders)
            if canonical_orders is not None
            else self.extractor.resolve_class_names(self.modelo.classificador_ordem)
        )
        dataset = load_hierarchical_dataset(
            val_dir=val_dir,
            split_subdir=split_subdir,
            allowed_orders=resolved_canonical,
            strict_structure=strict_structure,
        )
        report, probs, classes = self.evaluate_order_level(
            sources=dataset.image_paths,
            y_true_orders=dataset.orders,
            canonical_orders=resolved_canonical,
        )
        return report, probs, classes, dataset

    def evaluate_directory(
        self,
        val_dir: str | Path,
        split_subdir: str = "val",
        canonical_orders: Sequence[str] | None = None,
        evaluate_families: bool = True,
        evaluate_conditional_families: bool = True,
        strict_structure: bool = False,
    ) -> tuple[HierarchicalEvaluationReport, HierarchicalDatasetIndex]:
        """Avalia o ClassificadorHierarquico diretamente a partir da árvore de pastas.

        Espera a estrutura:
            val_dir/
            ├── Coleoptera/
            │     └── val/
            │         ├── Carabidae/
            │         └── Scarabaeidae/
            └── Diptera/
                  └── val/
                      └── Culicidae/
        """
        if self.modelo is None or getattr(self.modelo, "classificador_ordem", None) is None:
            raise MetricValidationError(
                "modelo_hierarquico.classificador_ordem não está carregado em memória."
            )

        resolved_canonical = (
            list(canonical_orders)
            if canonical_orders is not None
            else self.extractor.resolve_class_names(self.modelo.classificador_ordem)
        )
        dataset = load_hierarchical_dataset(
            val_dir=val_dir,
            split_subdir=split_subdir,
            allowed_orders=resolved_canonical,
            strict_structure=strict_structure,
        )
        report = self.evaluate_hierarchy(
            sources=dataset.image_paths,
            y_true_orders=dataset.orders,
            y_true_families=dataset.families if evaluate_families else None,
            canonical_orders=resolved_canonical,
            evaluate_conditional_families=evaluate_conditional_families,
        )
        return report, dataset

# =============================================================================
# Suíte Integrada de Testes de Sanidade e Edge Cases (Mock de Tensores/YOLO)
# =============================================================================


class _MockTensor:
    """Simula um tensor PyTorch CUDA com método .detach().cpu().numpy()."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self) -> _MockTensor:
        return self

    def cpu(self) -> _MockTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _MockProbs:
    def __init__(self, vec: np.ndarray) -> None:
        self.data = _MockTensor(vec.astype(np.float16))  # simula inferência FP16
        self.top1 = int(np.argmax(vec))
        self.top5 = np.argsort(-vec)[: min(5, len(vec))].tolist()


class _MockResult:
    def __init__(self, vec: np.ndarray, names: dict[int, str]) -> None:
        self.probs = _MockProbs(vec)
        self.names = names


class _MockYOLO:
    """Simula um modelo Ultralytics YOLO26-cls em memória com mapeamento arbitrário."""

    def __init__(
        self,
        names: dict[int, str],
        prob_fn: Callable[[Any], np.ndarray],
    ) -> None:
        self.names = names
        self._prob_fn = prob_fn

    def predict(self, sources: Sequence[Any], **kwargs: Any) -> Iterable[_MockResult]:
        for src in sources:
            yield _MockResult(self._prob_fn(src), self.names)


def run_sanity_tests() -> None:
    """Executa validação de invariantes matemáticas e todos os edge cases mapeados."""
    rng = np.random.default_rng(42)
    engine = MulticlassMetricsEngine()

    # -------------------------------------------------------------------------
    # Teste 1: Invariantes matemáticas em 28 classes com predições perfeitas
    # -------------------------------------------------------------------------
    n_classes = 28
    classes_28 = [f"Ordem_{i:02d}" for i in range(n_classes)]
    y_true_perf = np.repeat(np.arange(n_classes), 10)
    y_prob_perf = np.full((len(y_true_perf), n_classes), 1e-4 / (n_classes - 1))
    y_prob_perf[np.arange(len(y_true_perf)), y_true_perf] = 1.0 - 1e-4

    rep_perf = engine.evaluate(y_true_perf, y_prob_perf, classes_28)
    assert math.isclose(rep_perf.top1_accuracy, 1.0)
    assert math.isclose(rep_perf.top5_accuracy, 1.0)
    assert math.isclose(rep_perf.f1_micro, rep_perf.top1_accuracy)
    assert math.isclose(rep_perf.ap_macro, 1.0)
    assert math.isclose(rep_perf.map_weighted, 1.0)
    assert math.isclose(rep_perf.roc_auc_macro, 1.0)
    assert rep_perf.log_loss < 1e-3
    assert rep_perf.confusion_matrix.matrix.shape == (28, 28)

    # -------------------------------------------------------------------------
    # Teste 2: Forte desbalanceamento + classes ausentes + classes nunca preditas
    # -------------------------------------------------------------------------
    # Apenas 25 de 28 classes presentes (classes 25, 26, 27 ausentes)
    # Distribuição Zipf severa simulando cauda longa taxonômica
    counts = np.array([500, 300, 150] + [10] * 10 + [2] * 12 + [0, 0, 0])
    y_true_imb = np.concatenate([np.full(c, i) for i, c in enumerate(counts) if c > 0])
    logits = rng.normal(0.0, 1.0, size=(len(y_true_imb), n_classes))
    # Forte viés para classe majoritária 0 (causando colapso em classes raras)
    logits[:, 0] += 3.5
    logits[np.arange(len(y_true_imb)), y_true_imb] += 1.2
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    y_prob_imb = exp_l / exp_l.sum(axis=1, keepdims=True)

    rep_imb = engine.evaluate(y_true_imb, y_prob_imb, classes_28)
    assert len(rep_imb.diagnostics.absent_classes) == 3
    assert set(rep_imb.diagnostics.absent_classes) == {"Ordem_25", "Ordem_26", "Ordem_27"}
    assert math.isnan(rep_imb.per_class["Ordem_27"].roc_auc)
    assert math.isnan(rep_imb.per_class["Ordem_27"].ap)
    assert not math.isnan(rep_imb.roc_auc_macro)
    assert not math.isnan(rep_imb.ap_macro)
    assert math.isclose(rep_imb.f1_micro, rep_imb.top1_accuracy, rel_tol=1e-9)
    # Verifica divergência esperada entre F1 Micro (dominado pela maioria) e F1 Macro
    assert rep_imb.f1_micro > rep_imb.f1_macro

    # -------------------------------------------------------------------------
    # Teste 3: Probabilidades degeneradas (NaN, Inf, negativas, soma zero, FP16)
    # -------------------------------------------------------------------------
    y_prob_bad = y_prob_imb.copy()
    y_prob_bad[0, 1] = np.nan
    y_prob_bad[1, 2] = np.inf
    y_prob_bad[2, :] = 0.0
    y_prob_bad[3, 0] = -0.5
    y_prob_bad[4, :] *= 1.05  # fora do simplex

    rep_sanitized = engine.evaluate(y_true_imb, y_prob_bad, classes_28)
    assert rep_sanitized.diagnostics.sanitized_prob_rows == 5
    assert math.isfinite(rep_sanitized.log_loss)
    assert math.isfinite(rep_sanitized.roc_auc_macro)

    strict_engine = MulticlassMetricsEngine(EvaluationConfig(strict_probabilities=True))
    try:
        strict_engine.evaluate(y_true_imb, y_prob_bad, classes_28)
        raise AssertionError("Deveria ter lançado MetricValidationError em modo estrito.")
    except MetricValidationError:
        pass

    # -------------------------------------------------------------------------
    # Teste 4: Cardinalidade reduzida (C == 2 e C == 1 em modelos de Família)
    # -------------------------------------------------------------------------
    y_true_c2 = np.array([0, 1, 0, 1, 1, 0])
    y_prob_c2 = np.array(
        [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6], [0.1, 0.9], [0.8, 0.2]]
    )
    rep_c2 = engine.evaluate(y_true_c2, y_prob_c2, ["Fam_A", "Fam_B"])
    assert rep_c2.diagnostics.effective_top5_k == 2
    assert math.isclose(rep_c2.top5_accuracy, 1.0)
    assert math.isclose(rep_c2.roc_auc_macro, 1.0)

    y_true_c1 = np.array([0, 0, 0])
    y_prob_c1 = np.array([[1.0], [1.0], [1.0]])
    rep_c1 = engine.evaluate(y_true_c1, y_prob_c1, ["Fam_Unica"])
    assert rep_c1.diagnostics.effective_top5_k == 1
    assert math.isclose(rep_c1.top1_accuracy, 1.0)
    assert math.isnan(rep_c1.roc_auc_macro)
    assert math.isfinite(rep_c1.log_loss)

    # -------------------------------------------------------------------------
    # Teste 5: Alinhamento de model.names invertido + Orquestração Hierárquica
    # -------------------------------------------------------------------------
    class _MockHierarquico:
        def __init__(self) -> None:
            # Ordem propositalmente invertida em relação à lista canônica!
            self.classificador_ordem = _MockYOLO(
                names={0: "Diptera", 1: "Coleoptera"},
                prob_fn=lambda sample: (
                    np.array([0.85, 0.15]) if sample["pred_ord"] == "Diptera" else np.array([0.10, 0.90])
                ),
            )
            self.classificador_familia = {
                "Coleoptera": _MockYOLO(
                    names={0: "Carabidae", 1: "Coccinellidae"},
                    prob_fn=lambda sample: (
                        np.array([0.9, 0.1]) if sample["true_fam"] == "Carabidae" else np.array([0.1, 0.9])
                    ),
                ),
                "Diptera": _MockYOLO(
                    names={0: "Culicidae", 1: "Muscidae"},
                    prob_fn=lambda sample: (
                        np.array([0.8, 0.2]) if sample["true_fam"] == "Culicidae" else np.array([0.2, 0.8])
                    ),
                ),
            }

    mock_samples = [
        {"true_ord": "Coleoptera", "pred_ord": "Coleoptera", "true_fam": "Carabidae"},
        {"true_ord": "Coleoptera", "pred_ord": "Coleoptera", "true_fam": "Coccinellidae"},
        {"true_ord": "Diptera", "pred_ord": "Diptera", "true_fam": "Culicidae"},
        # Erro intencional no Nível 1 (Ordem errada -> propaga erro para Família)
        {"true_ord": "Diptera", "pred_ord": "Coleoptera", "true_fam": "Muscidae"},
    ]

    hier_model = _MockHierarquico()
    for mode in ("hard", "soft_topk"):
        evaluator = HierarchicalEvaluator(
            modelo_hierarquico=hier_model,
            config=EvaluationConfig(routing_mode=mode, soft_routing_topk_orders=2, batch_size=2),
        )
        h_rep = evaluator.evaluate_hierarchy(
            sources=mock_samples,
            y_true_orders=[s["true_ord"] for s in mock_samples],
            y_true_families=[s["true_fam"] for s in mock_samples],
            # Ordem canônica propositalmente diferente de model.names
            canonical_orders=["Coleoptera", "Diptera"],
        )
        assert math.isclose(h_rep.order_metrics.top1_accuracy, 0.75)
        assert h_rep.family_end_to_end_metrics is not None
        assert math.isclose(h_rep.family_end_to_end_metrics.top1_accuracy, 0.75)
        assert math.isclose(h_rep.error_attribution["oracle_family_accuracy"], 1.0)
        assert math.isclose(h_rep.error_attribution["cascaded_error_share_from_order"], 1.0)
        # Garante serialização JSON válida mesmo com NaNs internos
        parsed = json.loads(h_rep.order_metrics.to_json())
        assert "metrics" in parsed and "confusion_matrix" in parsed

    print("[OK] Todos os 5 blocos de sanidade e edge cases passaram sem falhas.")

    # -------------------------------------------------------------------------
    # Teste 6: Estrutura de pastas val_dir/<Ordem>/val/<Familia>/<imagem>
    # -------------------------------------------------------------------------
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        root = Path(tmp_dir)
        layout = {
            "Coleoptera/val/Carabidae": ["img_01.jpg", "img_02.PNG", "notas.txt"],
            "Coleoptera/val/Scarabaeidae": ["img_03.jpeg"],
            "Diptera/val/Culicidae": ["img_04.webp"],
            "Diptera/val/Muscidae": [],  # pasta de família vazia
            "PastaAuxiliarSemVal/qualquer": ["ignore.jpg"],  # fora das ordens do modelo
        }
        for rel_dir, filenames in layout.items():
            target = root / rel_dir
            target.mkdir(parents=True, exist_ok=True)
            for fname in filenames:
                (target / fname).write_bytes(b"mock")

        class _MockHierarquicoDir:
            def __init__(self) -> None:
                self.classificador_ordem = _MockYOLO(
                    names={0: "Coleoptera", 1: "Diptera"},
                    prob_fn=lambda p: (
                        np.array([0.92, 0.08]) if "Coleoptera" in str(p) else np.array([0.10, 0.90])
                    ),
                )
                self.classificador_familia = {
                    "Coleoptera": _MockYOLO(
                        names={0: "Carabidae", 1: "Scarabaeidae"},
                        prob_fn=lambda p: (
                            np.array([0.95, 0.05]) if "Carabidae" in str(p) else np.array([0.05, 0.95])
                        ),
                    ),
                    "Diptera": _MockYOLO(
                        names={0: "Culicidae", 1: "Muscidae"},
                        prob_fn=lambda p: np.array([0.88, 0.12]),
                    ),
                }

        dir_evaluator = HierarchicalEvaluator(
            modelo_hierarquico=_MockHierarquicoDir(),
            config=EvaluationConfig(routing_mode="soft_topk", batch_size=2),
        )
        dir_report, manifest = dir_evaluator.evaluate_directory(val_dir=root)

        assert len(manifest) == 4
        assert manifest.ignored_non_image_files == 1
        assert manifest.empty_family_dirs == ("Diptera/val/Muscidae",)
        assert manifest.order_counts == {"Coleoptera": 3, "Diptera": 1}
        assert math.isclose(dir_report.order_metrics.top1_accuracy, 1.0)
        assert dir_report.family_end_to_end_metrics is not None
        assert math.isclose(dir_report.family_end_to_end_metrics.top1_accuracy, 1.0)
        assert "Diptera::Muscidae" in dir_report.family_end_to_end_metrics.diagnostics.absent_classes


@dataclass(frozen=True)
class HierarchicalDatasetIndex:
    """Manifesto determinístico das imagens indexadas a partir do disco."""

    root_dir: Path
    split_subdir: str
    image_paths: tuple[str, ...]
    orders: tuple[str, ...]
    families: tuple[str, ...]
    order_counts: dict[str, int]
    family_counts: dict[str, int]
    skipped_order_dirs: tuple[str, ...]
    empty_family_dirs: tuple[str, ...]
    ignored_non_image_files: int

    def __len__(self) -> int:
        return len(self.image_paths)


def load_hierarchical_dataset(
    val_dir: str | Path,
    split_subdir: str = "val",
    valid_extensions: frozenset[str] = VALID_IMAGE_EXTENSIONS,
    allowed_orders: Sequence[str] | None = None,
    strict_structure: bool = False,
) -> HierarchicalDatasetIndex:
    """Indexa imagens na estrutura esperada de 3 níveis:

        val_dir/
        ├── Coleoptera/
        │     └── val/
        │         ├── Carabidae/
        │         └── Scarabaeidae/
        └── Diptera/
              └── val/
                  └── Culicidae/

    Args:
        val_dir: Diretório raiz contendo as pastas de Ordem.
        split_subdir: Subpasta do split dentro de cada Ordem (padrão: "val").
        valid_extensions: Extensões de imagem aceitas (case-insensitive).
        allowed_orders: Se fornecido, restringe a varredura apenas às ordens listadas
            (ignora pastas auxiliares em val_dir).
        strict_structure: Se True, lança MetricValidationError caso alguma pasta de
            Ordem não possua a subpasta `split_subdir`.
    """
    root = Path(val_dir).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise MetricValidationError(
            f"Diretório de avaliação inexistente ou inválido: '{root}'."
        )

    allowed_set = set(allowed_orders) if allowed_orders is not None else None
    image_paths: list[str] = []
    orders: list[str] = []
    families: list[str] = []
    order_counter: Counter[str] = Counter()
    family_counter: Counter[str] = Counter()
    skipped_order_dirs: list[str] = []
    empty_family_dirs: list[str] = []
    ignored_files = 0

    with os.scandir(root) as root_entries:
        order_entries = sorted(
            (e for e in root_entries if e.is_dir() and not e.name.startswith(".")),
            key=lambda e: e.name,
        )

    for order_entry in order_entries:
        ordem_name = order_entry.name
        if allowed_set is not None and ordem_name not in allowed_set:
            continue

        split_path = Path(order_entry.path) / split_subdir
        if not split_path.is_dir():
            msg = (
                f"Pasta de ordem '{ordem_name}' ignorada: subdiretório "
                f"'{split_subdir}/' não encontrado em '{order_entry.path}'."
            )
            if strict_structure:
                raise MetricValidationError(msg)
            logger.warning(msg)
            skipped_order_dirs.append(ordem_name)
            continue

        with os.scandir(split_path) as split_entries:
            family_entries = sorted(
                (e for e in split_entries if e.is_dir() and not e.name.startswith(".")),
                key=lambda e: e.name,
            )

        for fam_entry in family_entries:
            fam_name = fam_entry.name
            fam_img_count = 0

            with os.scandir(fam_entry.path) as file_entries:
                sorted_files = sorted(
                    (e for e in file_entries if e.is_file() and not e.name.startswith(".")),
                    key=lambda e: e.name,
                )

            for file_entry in sorted_files:
                ext = os.path.splitext(file_entry.name)[1].lower()
                if ext not in valid_extensions:
                    ignored_files += 1
                    continue

                image_paths.append(file_entry.path)
                orders.append(ordem_name)
                families.append(fam_name)
                fam_img_count += 1

            if fam_img_count == 0:
                empty_family_dirs.append(f"{ordem_name}/{split_subdir}/{fam_name}")
            else:
                order_counter[ordem_name] += fam_img_count
                family_counter[f"{ordem_name}::{fam_name}"] += fam_img_count

    if not image_paths:
        raise MetricValidationError(
            f"Nenhuma imagem válida encontrada em '{root}' sob a estrutura "
            f"'<Ordem>/{split_subdir}/<Familia>/<imagem>'."
        )

    if empty_family_dirs:
        logger.warning(
            "%d pasta(s) de família sem imagens válidas: %s",
            len(empty_family_dirs),
            ", ".join(empty_family_dirs[:5]),
        )
    if ignored_files > 0:
        logger.info("%d arquivo(s) não-imagem ignorado(s) durante a varredura.", ignored_files)

    return HierarchicalDatasetIndex(
        root_dir=root,
        split_subdir=split_subdir,
        image_paths=tuple(image_paths),
        orders=tuple(orders),
        families=tuple(families),
        order_counts=dict(order_counter),
        family_counts=dict(family_counter),
        skipped_order_dirs=tuple(skipped_order_dirs),
        empty_family_dirs=tuple(empty_family_dirs),
        ignored_non_image_files=ignored_files,
    )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_sanity_tests()