"""RFC-4180 CSV exporter for canonical DriftBenchmarkReport per-prompt metrics."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from llm_drift_bench.conversation import ConversationDriftReport
from llm_drift_bench.distribution import DistributionReport, SegmentedDistributionReport
from llm_drift_bench.embeddings import EmbeddingDriftReport
from llm_drift_bench.formats import FormatReport
from llm_drift_bench.models import DriftBenchmarkReport
from llm_drift_bench.quality_checks import QualityReport

CSV_COLUMNS = (
    "baseline_model",
    "candidate_model",
    "prompt_id",
    "category",
    "drifted",
    "composite_drift_score",
    "token_jaccard_similarity",
    "ngram_similarity",
    "levenshtein_similarity",
    "json_structural_similarity",
    "json_exact_field_match",
    "json_numeric_drift",
    "baseline_passed",
    "candidate_passed",
    "candidate_issues",
    "latency_delta_ms",
)


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class _CsvBuffer(io.StringIO):
    def write(self, row: str) -> int:
        # csv.writer quotes both CR and LF with its default CRLF dialect.
        # Retain the exporter's LF record separator without changing field data.
        super().write(row.removesuffix("\r\n") + "\n")
        return len(row)


def _fmt_opt(value: float | None, digits: int = 4) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _safe_csv_text(value: str, *, sanitize: bool) -> str:
    if sanitize and value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


def export_csv_report(
    report: DriftBenchmarkReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export per-prompt benchmark metrics as an RFC-4180 CSV string (and optional file).

    When sanitize_formulas=True (default), text identifier columns starting with
    spreadsheet formula triggers (=, +, -, @, tab, CR) are prefixed with a leading
    apostrophe so Excel/Sheets cannot execute them as formulas.
    """
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(CSV_COLUMNS)
    for row in report.results:
        issues_str = "; ".join(
            f"{issue.path}: {issue.rule}" for issue in row.candidate_validation.issues
        )
        writer.writerow([
            _safe_csv_text(report.baseline_model, sanitize=sanitize_formulas),
            _safe_csv_text(report.candidate_model, sanitize=sanitize_formulas),
            _safe_csv_text(row.prompt_id, sanitize=sanitize_formulas),
            _safe_csv_text(row.category, sanitize=sanitize_formulas),
            "true" if row.drifted else "false",
            f"{row.composite_drift_score:.4f}",
            f"{row.token_jaccard_similarity:.4f}",
            f"{row.ngram_similarity:.4f}",
            f"{row.levenshtein_similarity:.4f}",
            _fmt_opt(row.json_structural_similarity, 4),
            _fmt_opt(row.json_exact_field_match, 4),
            _fmt_opt(row.json_numeric_drift, 4),
            "true" if row.baseline_validation.passed else "false",
            "true" if row.candidate_validation.passed else "false",
            _safe_csv_text(issues_str, sanitize=sanitize_formulas),
            _fmt_opt(row.latency_delta_ms, 2),
        ])

    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized


CONVERSATION_CSV_COLUMNS = (
    "conversation_id",
    "conversation_drifted",
    "turn_index",
    "composite_drift",
    "token_jaccard",
    "levenshtein_similarity",
    "refusal_flip",
    "json_valid_baseline",
    "json_valid_candidate",
    "first_divergence_turn",
    "escalation_slope",
    "turn_count_delta",
)


def export_conversation_csv_report(
    report: ConversationDriftReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export per-turn multi-turn conversation drift metrics as RFC-4180 CSV."""
    if not isinstance(report, ConversationDriftReport):
        raise ValueError("Conversation CSV export requires a ConversationDriftReport.")
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(CONVERSATION_CSV_COLUMNS)
    for conv in sorted(report.conversations, key=lambda item: item.conversation_id):
        safe_cid = _safe_csv_text(conv.conversation_id, sanitize=sanitize_formulas)
        first_div = (
            "" if conv.first_divergence_turn is None else str(conv.first_divergence_turn)
        )
        slope_str = _fmt_opt(conv.escalation_slope, 4)
        drifted_str = "true" if conv.drifted else "false"
        if not conv.turn_results:
            writer.writerow([
                safe_cid,
                drifted_str,
                "",
                "",
                "",
                "",
                "",
                "",
                "",
                first_div,
                slope_str,
                str(conv.turn_count_delta),
            ])
            continue
        for turn in conv.turn_results:
            writer.writerow([
                safe_cid,
                drifted_str,
                str(turn.turn_index),
                f"{turn.composite_drift:.4f}",
                f"{turn.token_jaccard:.4f}",
                f"{turn.levenshtein_similarity:.4f}",
                "true" if turn.refusal_flip else "false",
                "true" if turn.json_valid_baseline else "false",
                "true" if turn.json_valid_candidate else "false",
                first_div,
                slope_str,
                str(conv.turn_count_delta),
            ])
    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized


EMBEDDING_CSV_COLUMNS = (
    "model",
    "prompt_id",
    "available",
    "cosine_similarity",
    "cosine_distance",
    "passed",
)


def export_embedding_csv_report(
    report: EmbeddingDriftReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export per-prompt semantic embedding similarity metrics as RFC-4180 CSV."""
    if not isinstance(report, EmbeddingDriftReport):
        raise ValueError("Embedding CSV export requires an EmbeddingDriftReport.")
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(EMBEDDING_CSV_COLUMNS)
    safe_model = _safe_csv_text(report.model, sanitize=sanitize_formulas)
    passed_str = "true" if report.passed else "false"
    for item in sorted(report.items, key=lambda row: row.prompt_id):
        writer.writerow([
            safe_model,
            _safe_csv_text(item.prompt_id, sanitize=sanitize_formulas),
            "true" if item.available else "false",
            _fmt_opt(item.cosine_similarity, 6),
            _fmt_opt(item.cosine_distance, 6),
            passed_str,
        ])
    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized


DISTRIBUTION_CSV_COLUMNS = (
    "segment",
    "field_type",
    "path",
    "baseline_count",
    "candidate_count",
    "tvd",
    "jsd",
    "baseline_mean",
    "candidate_mean",
    "mean_delta",
    "baseline_p50",
    "candidate_p50",
    "median_delta",
    "wasserstein_1d",
    "normalized_wasserstein",
)


def _write_dist_rows(
    writer: Any,
    segment_name: str,
    dist: DistributionReport,
    *,
    sanitize_formulas: bool,
) -> None:
    safe_seg = _safe_csv_text(segment_name, sanitize=sanitize_formulas)
    for cat in sorted(dist.categorical_fields, key=lambda item: item.path):
        writer.writerow([
            safe_seg,
            "categorical",
            _safe_csv_text(cat.path, sanitize=sanitize_formulas),
            str(cat.baseline_count),
            str(cat.candidate_count),
            f"{cat.tvd:.6f}",
            f"{cat.jsd:.6f}",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
        ])
    for num in sorted(dist.numeric_fields, key=lambda item: item.path):
        writer.writerow([
            safe_seg,
            "numeric",
            _safe_csv_text(num.path, sanitize=sanitize_formulas),
            str(num.baseline_count),
            str(num.candidate_count),
            "",
            "",
            f"{num.baseline_mean:.6f}",
            f"{num.candidate_mean:.6f}",
            f"{num.mean_delta:.6f}",
            f"{num.baseline_p50:.6f}",
            f"{num.candidate_p50:.6f}",
            f"{num.median_delta:.6f}",
            f"{num.wasserstein_1d:.6f}",
            f"{num.normalized_wasserstein:.6f}",
        ])


def export_distribution_csv_report(
    report: DistributionReport | SegmentedDistributionReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export field distribution drift (unsegmented or segmented) as RFC-4180 CSV."""
    if not isinstance(report, (DistributionReport, SegmentedDistributionReport)):
        raise ValueError(
            "Distribution CSV export requires a DistributionReport or SegmentedDistributionReport."
        )
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(DISTRIBUTION_CSV_COLUMNS)
    if isinstance(report, SegmentedDistributionReport):
        _write_dist_rows(
            writer, "overall", report.overall, sanitize_formulas=sanitize_formulas
        )
        for seg_name, seg_dist in sorted(report.segments.items()):
            _write_dist_rows(
                writer, seg_name, seg_dist, sanitize_formulas=sanitize_formulas
            )
    else:
        _write_dist_rows(writer, "overall", report, sanitize_formulas=sanitize_formulas)
    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized


FORMAT_CSV_COLUMNS = (
    "prompt_id",
    "path",
    "expected_format",
    "actual_preview",
    "message",
)


def export_format_csv_report(
    report: FormatReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export semantic field format check issues as RFC-4180 CSV."""
    if not isinstance(report, FormatReport):
        raise ValueError("Format CSV export requires a FormatReport.")
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(FORMAT_CSV_COLUMNS)
    for issue in report.issues:
        writer.writerow([
            _safe_csv_text(issue.prompt_id, sanitize=sanitize_formulas),
            _safe_csv_text(issue.path, sanitize=sanitize_formulas),
            issue.expected_format,
            _safe_csv_text(issue.actual_preview, sanitize=sanitize_formulas),
            _safe_csv_text(issue.message, sanitize=sanitize_formulas),
        ])
    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized


QUALITY_CSV_COLUMNS = (
    "prompt_id",
    "check",
    "severity",
    "detail",
)


def export_quality_csv_report(
    report: QualityReport,
    output_path: str | Path | None = None,
    *,
    sanitize_formulas: bool = True,
) -> str:
    """Export quality regression findings as RFC-4180 CSV."""
    if not isinstance(report, QualityReport):
        raise ValueError("Quality CSV export requires a QualityReport.")
    buffer = _CsvBuffer()
    writer = csv.writer(buffer)
    writer.writerow(QUALITY_CSV_COLUMNS)
    for finding in report.findings:
        writer.writerow([
            _safe_csv_text(finding.prompt_id, sanitize=sanitize_formulas),
            finding.check,
            finding.severity,
            _safe_csv_text(finding.detail, sanitize=sanitize_formulas),
        ])
    serialized = buffer.getvalue()
    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized, encoding="utf-8", newline="")
    return serialized
