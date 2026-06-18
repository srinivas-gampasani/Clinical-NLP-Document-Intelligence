"""
run_pipeline.py
================
Main execution script for the Clinical NLP Document Intelligence system.

Runs the full pipeline:
1. NER extraction
2. Summarization
3. Evaluation (F1, Precision, Recall)
4. Spark simulation
5. Proof visualizations

Usage:
    python run_pipeline.py
"""

import sys
import json
import logging
import time
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s"
)
logger = logging.getLogger("run_pipeline")


def main():
    print("\n" + "=" * 70)
    print("   CLINICAL NLP DOCUMENT INTELLIGENCE SYSTEM")
    print("   Srinivas Gampasani — AI & ML Engineer")
    print("=" * 70)

    # ── Load Documents ──────────────────────────────────────────────────────
    input_path = "data/sample_docs/clinical_notes.json"
    print(f"\n[1/5] Loading clinical documents from: {input_path}")
    with open(input_path) as f:
        docs = json.load(f)
    print(f"      Loaded {len(docs)} documents")

    # ── Run NLP Pipeline ────────────────────────────────────────────────────
    print("\n[2/5] Running NLP Pipeline (NER + Summarization)...")
    from src.pipeline import ClinicalNLPPipeline
    pipeline = ClinicalNLPPipeline(output_dir="outputs")
    metrics = pipeline.run(docs)

    print(f"\n      ✓ Processed: {metrics.successful}/{metrics.total_docs} documents")
    print(f"      ✓ Total entities extracted: {metrics.total_entities}")
    print(f"      ✓ Entity breakdown: {metrics.entity_label_counts}")
    print(f"      ✓ Processing time: {metrics.total_processing_time_sec:.3f}s")
    print(f"      ✓ Throughput: {metrics.docs_per_second} docs/sec")

    # ── Print Summaries ──────────────────────────────────────────────────────
    print("\n[3/5] Generated Structured Summaries:")
    for doc in docs:
        summary_path = Path(f"outputs/summaries/{doc['doc_id']}_summary.json")
        if summary_path.exists():
            with open(summary_path) as f:
                s = json.load(f)
            print(f"\n  {'─'*55}")
            print(f"  {s['structured_summary']}")
            print(f"  [Compression: {s['original_length']} → {s['summary_length']} words | ratio={s['compression_ratio']}]")

    # ── Evaluation ──────────────────────────────────────────────────────────
    print("\n[4/5] Running NER Evaluation against Gold Standard...")
    from src.ner_extractor import ClinicalNERExtractor
    from src.evaluation import evaluate_ner, print_evaluation_report

    extractor = ClinicalNERExtractor()
    ner_results = extractor.batch_extract(docs)
    eval_metrics = evaluate_ner([r.to_dict() for r in ner_results])
    macro_f1 = print_evaluation_report(eval_metrics)

    # Save eval results
    eval_output = {
        label: {
            "precision": m.precision,
            "recall": m.recall,
            "f1": m.f1,
            "true_positives": m.true_positives,
            "false_positives": m.false_positives,
            "false_negatives": m.false_negatives,
        }
        for label, m in eval_metrics.items()
    }
    eval_output["macro_f1"] = round(macro_f1, 4)
    with open("outputs/reports/ner_evaluation.json", "w") as f:
        json.dump(eval_output, f, indent=2)
    print(f"\n  Evaluation saved to outputs/reports/ner_evaluation.json")

    # ── Spark Simulation ─────────────────────────────────────────────────────
    print("\n[5/5] Running Spark Distributed Pipeline Simulation...")
    from src.spark_pipeline import run_local_simulation
    spark_results = run_local_simulation(
        input_path=input_path,
        output_path="outputs/spark_sim"
    )

    # ── Generate Visualizations (Proof) ──────────────────────────────────────
    print("\n[6/6] Generating proof visualizations...")
    from src.visualization import (
        plot_entity_distribution,
        plot_ner_evaluation,
        plot_doc_processing_times,
        plot_entities_per_doc,
        plot_pipeline_summary_dashboard
    )

    report_path = "outputs/reports/pipeline_report.json"
    with open(report_path) as f:
        report = json.load(f)

    p1 = plot_entity_distribution(report_path)
    p2 = plot_ner_evaluation(eval_metrics)
    p3 = plot_doc_processing_times(report_path)
    p4 = plot_entities_per_doc(report_path)
    p5 = plot_pipeline_summary_dashboard(report["metrics"], eval_metrics)

    print(f"\n  ✓ Plots saved:")
    for p in [p1, p2, p3, p4, p5]:
        print(f"    → {p}")

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PIPELINE COMPLETE — SUMMARY")
    print("=" * 70)
    print(f"  Documents processed : {metrics.successful}/{metrics.total_docs}")
    print(f"  Total entities      : {metrics.total_entities}")
    print(f"  Macro F1 (NER)      : {macro_f1:.3f}")
    print(f"  Processing time     : {metrics.total_processing_time_sec:.3f}s")
    print(f"  Avg entities/doc    : {metrics.avg_entities_per_doc}")
    print(f"  Avg compression     : {metrics.avg_compression_ratio}")
    print(f"\n  Outputs in: outputs/")
    print(f"    ├── ner_results/     (per-doc NER JSON)")
    print(f"    ├── summaries/       (per-doc structured summaries)")
    print(f"    ├── reports/         (pipeline report + evaluation)")
    print(f"    ├── plots/           (proof visualizations)")
    print(f"    └── spark_sim/       (Spark simulation results)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
