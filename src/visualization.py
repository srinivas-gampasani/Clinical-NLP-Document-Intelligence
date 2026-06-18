"""
Clinical NLP - Visualization & Proof Generation
=================================================
Generates real output plots and charts from actual pipeline runs.
These serve as proof/demo artifacts for the portfolio.
"""

import json
import logging
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List
from collections import Counter

logger = logging.getLogger(__name__)

# Color palette
COLORS = {
    "DIAGNOSIS":  "#E74C3C",
    "MEDICATION": "#3498DB",
    "PROCEDURE":  "#2ECC71",
    "LAB_VALUE":  "#F39C12",
    "ANATOMY":    "#9B59B6",
}

PLOT_DIR = Path("outputs/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def plot_entity_distribution(pipeline_report_path: str):
    """Bar chart of entity type distribution across all docs."""
    with open(pipeline_report_path) as f:
        report = json.load(f)

    counts = report["metrics"]["entity_label_counts"]
    labels = list(counts.keys())
    values = [counts[l] for l in labels]
    colors = [COLORS.get(l, "#95A5A6") for l in labels]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(val), ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_title("Clinical Entity Distribution Across 5 Documents", fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel("Entity Type", fontsize=12)
    ax.set_ylabel("Entity Count", fontsize=12)
    ax.set_ylim(0, max(values) * 1.25)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    out = PLOT_DIR / "entity_distribution.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_ner_evaluation(metrics_dict: Dict):
    """Grouped bar chart: Precision / Recall / F1 per entity label."""
    labels = list(metrics_dict.keys())
    precision = [metrics_dict[l].precision for l in labels]
    recall    = [metrics_dict[l].recall for l in labels]
    f1        = [metrics_dict[l].f1 for l in labels]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - width, precision, width, label='Precision', color='#3498DB', alpha=0.9)
    b2 = ax.bar(x,         recall,    width, label='Recall',    color='#E74C3C', alpha=0.9)
    b3 = ax.bar(x + width, f1,        width, label='F1 Score',  color='#2ECC71', alpha=0.9)

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                    f'{h:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    macro_f1 = sum(f1) / len(f1)
    ax.axhline(y=macro_f1, color='gray', linestyle='--', alpha=0.6, label=f'Macro F1 = {macro_f1:.2f}')

    ax.set_title("NER Evaluation: Precision / Recall / F1 by Entity Type", fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Entity Label", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    out = PLOT_DIR / "ner_evaluation.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_doc_processing_times(pipeline_report_path: str):
    """Bar chart of per-document processing time in ms."""
    with open(pipeline_report_path) as f:
        report = json.load(f)

    docs = [d for d in report["documents"] if d["status"] == "SUCCESS"]
    ids = [d["doc_id"] for d in docs]
    times = [d["processing_time_ms"] for d in docs]

    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(ids, times, color='#5DADE2', width=0.5, edgecolor='white', linewidth=1.5)

    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f'{t:.1f}ms', ha='center', va='bottom', fontsize=10, fontweight='bold')

    avg = sum(times) / len(times)
    ax.axhline(avg, color='#E74C3C', linestyle='--', linewidth=1.5, label=f'Avg: {avg:.1f}ms')
    ax.set_title("Per-Document Processing Latency", fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Document ID", fontsize=11)
    ax.set_ylabel("Processing Time (ms)", fontsize=11)
    ax.legend(fontsize=10)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    out = PLOT_DIR / "processing_times.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_entities_per_doc(pipeline_report_path: str):
    """Stacked bar chart of entity types per document."""
    with open(pipeline_report_path) as f:
        report = json.load(f)

    docs = [d for d in report["documents"] if d["status"] == "SUCCESS"]
    doc_ids = [d["doc_id"] for d in docs]
    entity_labels = ["DIAGNOSIS", "MEDICATION", "PROCEDURE", "LAB_VALUE", "ANATOMY"]

    counts_by_label = {lbl: [] for lbl in entity_labels}
    for doc in docs:
        ec = doc["ner_result"].get("entity_counts", {})
        for lbl in entity_labels:
            counts_by_label[lbl].append(ec.get(lbl, 0))

    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(doc_ids))
    bottom = np.zeros(len(doc_ids))

    for lbl in entity_labels:
        vals = np.array(counts_by_label[lbl])
        ax.bar(x, vals, bottom=bottom, label=lbl, color=COLORS[lbl], alpha=0.9, width=0.55)
        bottom += vals

    ax.set_title("Entity Type Breakdown Per Document", fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel("Document ID", fontsize=11)
    ax.set_ylabel("Entity Count", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(doc_ids)
    ax.legend(loc='upper right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    out = PLOT_DIR / "entities_per_doc.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


def plot_pipeline_summary_dashboard(metrics: dict, eval_metrics: Dict = None):
    """High-level dashboard summarizing pipeline run."""
    fig = plt.figure(figsize=(14, 8))
    fig.patch.set_facecolor('#F8F9FA')

    # Color blocks for KPIs
    kpis = [
        ("Total Docs", metrics["total_docs"], "#3498DB"),
        ("Total Entities", metrics["total_entities"], "#E74C3C"),
        ("Success Rate", f"{100*metrics['successful']//metrics['total_docs']}%", "#2ECC71"),
        ("Avg Entities/Doc", metrics["avg_entities_per_doc"], "#F39C12"),
        ("Throughput", f"{metrics['docs_per_second']} doc/s", "#9B59B6"),
    ]

    # Add F1 from eval if available
    if eval_metrics:
        f1_vals = [v.f1 for v in eval_metrics.values()]
        macro_f1 = round(sum(f1_vals) / len(f1_vals), 3)
        kpis.append(("Macro F1", macro_f1, "#1ABC9C"))

    cols = len(kpis)
    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_axes([0.02 + i * (0.96 / cols), 0.62, 0.96 / cols - 0.02, 0.3])
        ax.set_facecolor(color)
        ax.text(0.5, 0.6, str(value), transform=ax.transAxes,
                fontsize=22, fontweight='bold', color='white',
                ha='center', va='center')
        ax.text(0.5, 0.2, label, transform=ax.transAxes,
                fontsize=10, color='white', alpha=0.9, ha='center', va='center')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Entity distribution pie chart
    entity_counts = metrics["entity_label_counts"]
    ax_pie = fig.add_axes([0.05, 0.05, 0.4, 0.5])
    labels = list(entity_counts.keys())
    sizes = [entity_counts[l] for l in labels]
    colors_pie = [COLORS.get(l, "#95A5A6") for l in labels]
    wedges, texts, autotexts = ax_pie.pie(
        sizes, labels=labels, colors=colors_pie,
        autopct='%1.0f%%', startangle=90, pctdistance=0.8,
        textprops={'fontsize': 10}
    )
    for at in autotexts:
        at.set_fontweight('bold')
        at.set_color('white')
    ax_pie.set_title("Entity Type Distribution", fontsize=12, fontweight='bold', pad=10)

    # F1 score bar if eval available
    if eval_metrics:
        ax_f1 = fig.add_axes([0.52, 0.05, 0.44, 0.5])
        ent_labels = list(eval_metrics.keys())
        f1_scores = [eval_metrics[l].f1 for l in ent_labels]
        c_bars = [COLORS.get(l, "#95A5A6") for l in ent_labels]
        bars = ax_f1.barh(ent_labels, f1_scores, color=c_bars, height=0.5)
        for bar, val in zip(bars, f1_scores):
            ax_f1.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                       f'{val:.3f}', va='center', fontsize=11, fontweight='bold')
        ax_f1.set_xlim(0, 1.2)
        ax_f1.set_title("NER F1 Score by Entity Type", fontsize=12, fontweight='bold', pad=10)
        ax_f1.spines['top'].set_visible(False)
        ax_f1.spines['right'].set_visible(False)
        ax_f1.grid(axis='x', alpha=0.3, linestyle='--')
        ax_f1.set_facecolor('#F8F9FA')

    fig.suptitle("Clinical NLP Document Intelligence — Pipeline Dashboard",
                 fontsize=16, fontweight='bold', y=0.98)

    out = PLOT_DIR / "pipeline_dashboard.png"
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    logger.info("Saved: %s", out)
    return str(out)


if __name__ == "__main__":
    from src.evaluation import evaluate_ner, GOLD_STANDARD
    from src.ner_extractor import ClinicalNERExtractor
    import json

    with open("data/sample_docs/clinical_notes.json") as f:
        docs = json.load(f)

    extractor = ClinicalNERExtractor()
    ner_results = extractor.batch_extract(docs)
    eval_metrics = evaluate_ner([r.to_dict() for r in ner_results])

    plot_ner_evaluation(eval_metrics)
    plot_entity_distribution("outputs/reports/pipeline_report.json")
    plot_doc_processing_times("outputs/reports/pipeline_report.json")
    plot_entities_per_doc("outputs/reports/pipeline_report.json")
