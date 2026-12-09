"""PDF experiment and evaluation report generator using FPDF2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fpdf import FPDF

from backend.app.utils.config import REPORTS_DIR, RESEARCH_NOTICE


def generate_experiment_pdf(
    evaluation: dict[str, Any],
    output_path: str | Path | None = None,
) -> Path:
    """Create a structured PDF report from measured evaluation results."""
    out = Path(output_path or (REPORTS_DIR / f"report_{evaluation.get('experiment_id', 'latest')}.pdf"))
    out.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AI-Driven Early Detection of Alzheimer's Disease (EEG)", ln=True)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(180, 83, 9)
    pdf.multi_cell(0, 6, f"RESEARCH NOTICE: {RESEARCH_NOTICE}")
    pdf.ln(3)

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "", 10)
    meta_lines = [
        f"Experiment ID: {evaluation.get('experiment_id', 'N/A')}",
        f"Timestamp (UTC): {evaluation.get('timestamp_utc', 'N/A')}",
        f"Dataset: {evaluation.get('dataset_version', 'N/A')}",
        f"Participants: {evaluation.get('n_participants', 'N/A')} "
        f"(Dev: {evaluation.get('n_dev_participants', 'N/A')}, "
        f"Held-out Test: {evaluation.get('n_test_participants', 'N/A')})",
        f"Split Strategy: {evaluation.get('split_strategy', 'N/A')}",
        f"Preprocessing Config Hash: {evaluation.get('preproc_config_hash', 'N/A')}",
        f"Selected Model: {evaluation.get('selected_model', 'N/A')}",
    ]
    for line in meta_lines:
        pdf.cell(0, 6, line, ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Participant-Level Model Comparison (CV Validation & Held-Out Test)", ln=True)
    pdf.set_font("Helvetica", "B", 9)
    headers = ["Model", "Family", "CV BalAcc", "CV F1", "CV AUC", "Test BalAcc", "Test F1"]
    widths = [38, 26, 24, 22, 22, 26, 22]
    for h, w in zip(headers, widths):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    for name, info in evaluation.get("models", {}).items():
        m = info.get("metrics", {})
        tm = info.get("test_metrics", {})
        roc = f"{m['roc_auc']:.3f}" if m.get("roc_auc") is not None else "N/A"
        row_vals = [
            name[:20],
            info.get("family", "")[:13],
            f"{m.get('balanced_accuracy', 0.0):.3f}",
            f"{m.get('f1', 0.0):.3f}",
            roc,
            f"{tm.get('balanced_accuracy', 0.0):.3f}",
            f"{tm.get('f1', 0.0):.3f}",
        ]
        for val, w in zip(row_vals, widths):
            pdf.cell(w, 6, val, border=1)
        pdf.ln()

    pdf.ln(4)
    rq4 = evaluation.get("rq4_leakage_comparison", {})
    sanity = evaluation.get("sanity_checks", {})
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Leakage & Sanity Checks", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0,
        6,
        f"RQ4 Participant-Level Balanced Acc: {rq4.get('participant_level_balanced_acc', 'N/A')} | "
        f"Random Segment-Level (Leaky): {rq4.get('segment_level_balanced_acc', 'N/A')} | "
        f"Inflation Gap: {rq4.get('inflation_gap', 'N/A')}\n"
        f"Sanity - Label Permutation BalAcc: {sanity.get('label_permutation_balanced_acc', 'N/A')} | "
        f"Metadata-Only BalAcc: {sanity.get('metadata_only_balanced_acc', 'N/A')}",
    )
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Limitations & Scope Note", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        0,
        5,
        "1. Retrospective resting-state EEG models cannot claim pre-symptomatic early detection without longitudinal MCI follow-up.\n"
        "2. Performance depends on dataset quality, recording protocol, and participant sample size.\n"
        "3. Model scores are experimental outputs and must not replace qualified clinical assessment.",
    )

    pdf.output(str(out))
    return out
