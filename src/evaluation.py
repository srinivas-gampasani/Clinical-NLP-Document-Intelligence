"""
NER Evaluation Module
======================
Computes precision, recall, and F1 score for clinical NER.
Includes a small annotated gold standard for evaluation.
"""

import json
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple

logger = logging.getLogger(__name__)

# ─── Gold Standard Annotations ─────────────────────────────────────────────────
# Manually annotated ground truth for evaluation
GOLD_STANDARD = {
    "DOC001": {
        "DIAGNOSIS": [
            "Type 2 Diabetes Mellitus",
            "Hypertension",
            "Chronic Kidney Disease Stage 3",
        ],
        "MEDICATION": [
            "Metformin 1000mg",
            "Lisinopril 10mg",
            "Atorvastatin 40mg",
            "Aspirin 81mg",
            "Amlodipine 5mg",
        ],
        "PROCEDURE": [
            "HbA1c blood test",
            "Renal function panel",
            "Echocardiogram",
        ],
    },
    "DOC002": {
        "DIAGNOSIS": [
            "Pulmonary Nodule",
            "Cardiomegaly",
            "Bilateral Pleural Effusions",
        ],
        "MEDICATION": [],
        "PROCEDURE": [
            "Chest CT with Contrast",
            "PET-CT scan",
        ],
    },
    "DOC003": {
        "DIAGNOSIS": [
            "Coronary Artery Disease",
            "Myocardial Infarction",
            "Non-ST Elevation Myocardial Infarction",
        ],
        "MEDICATION": [
            "Clopidogrel 75mg",
            "Metoprolol Succinate 50mg",
            "Nitroglycerin",
            "Rosuvastatin 20mg",
            "Heparin",
        ],
        "PROCEDURE": [
            "Echocardiogram",
            "EKG",
            "Cardiac Catheterization",
        ],
    },
    "DOC004": {
        "DIAGNOSIS": [
            "Acute Pancreatitis",
            "Cholelithiasis",
        ],
        "MEDICATION": [
            "Pantoprazole 40mg",
            "Ondansetron 4mg",
            "Acetaminophen 500mg",
            "Morphine",
        ],
        "PROCEDURE": [
            "CT Abdomen",
            "Ultrasound",
            "ERCP with Sphincterotomy",
            "Laparoscopic Cholecystectomy",
        ],
    },
    "DOC005": {
        "DIAGNOSIS": [
            "Non-Small Cell Lung Cancer",
            "Peripheral Neuropathy Grade 2",
        ],
        "MEDICATION": [
            "Carboplatin",
            "Paclitaxel",
            "Ondansetron",
            "Dexamethasone",
            "Gabapentin",
        ],
        "PROCEDURE": [
            "PET-CT",
            "Radiation Therapy",
            "Chemotherapy",
        ],
    },
}


@dataclass
class EntityMetrics:
    label: str
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


def _normalize(text: str) -> str:
    """Normalize entity text for comparison."""
    return " ".join(text.lower().split())


def _fuzzy_match(pred: str, golds: List[str], threshold: float = 0.7) -> bool:
    """
    Check if prediction fuzzy-matches any gold entity.
    Uses substring matching and token overlap.
    """
    pred_norm = _normalize(pred)
    for gold in golds:
        gold_norm = _normalize(gold)

        # Exact match
        if pred_norm == gold_norm:
            return True

        # Substring match (pred contained in gold or gold in pred)
        if pred_norm in gold_norm or gold_norm in pred_norm:
            return True

        # Token overlap score
        pred_tokens = set(pred_norm.split())
        gold_tokens = set(gold_norm.split())
        if len(pred_tokens) > 0 and len(gold_tokens) > 0:
            overlap = len(pred_tokens & gold_tokens)
            score = overlap / max(len(pred_tokens), len(gold_tokens))
            if score >= threshold:
                return True

    return False


def evaluate_ner(ner_results: List[dict]) -> Dict[str, EntityMetrics]:
    """
    Evaluate NER predictions against gold standard.
    Returns per-label metrics.
    """
    label_stats = {
        label: {"tp": 0, "fp": 0, "fn": 0}
        for label in ["DIAGNOSIS", "MEDICATION", "PROCEDURE"]
    }

    for result in ner_results:
        doc_id = result["doc_id"]
        gold = GOLD_STANDARD.get(doc_id, {})
        if not gold:
            continue

        # Group predicted entities by label
        pred_by_label: Dict[str, List[str]] = {}
        for ent in result.get("entities", []):
            label = ent["label"]
            pred_by_label.setdefault(label, []).append(ent["text"])

        for label in ["DIAGNOSIS", "MEDICATION", "PROCEDURE"]:
            gold_ents = [_normalize(g) for g in gold.get(label, [])]
            pred_ents = pred_by_label.get(label, [])

            matched_gold = set()
            tp = 0
            fp = 0

            for pred in pred_ents:
                if _fuzzy_match(pred, gold.get(label, [])):
                    tp += 1
                    # mark which gold was matched (rough)
                    for i, g in enumerate(gold_ents):
                        if _fuzzy_match(pred, [gold.get(label, [])[i] if i < len(gold.get(label, [])) else ""]):
                            matched_gold.add(i)
                            break
                else:
                    fp += 1

            fn = len(gold_ents) - len(matched_gold)
            fn = max(0, fn)

            label_stats[label]["tp"] += tp
            label_stats[label]["fp"] += fp
            label_stats[label]["fn"] += fn

    metrics = {}
    for label, stats in label_stats.items():
        tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[label] = EntityMetrics(
            label=label,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4)
        )

    return metrics


def print_evaluation_report(metrics: Dict[str, EntityMetrics]):
    """Print a formatted evaluation report."""
    print("\n" + "=" * 65)
    print("  CLINICAL NER EVALUATION REPORT")
    print("=" * 65)
    print(f"  {'Label':<20} {'Prec':>8} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
    print("-" * 65)

    all_f1 = []
    for label, m in metrics.items():
        print(f"  {label:<20} {m.precision:>8.3f} {m.recall:>8.3f} {m.f1:>8.3f} "
              f"{m.true_positives:>5} {m.false_positives:>5} {m.false_negatives:>5}")
        all_f1.append(m.f1)

    macro_f1 = sum(all_f1) / len(all_f1) if all_f1 else 0.0
    print("-" * 65)
    print(f"  {'Macro Avg F1':<20} {'':<8} {'':<8} {macro_f1:>8.3f}")
    print("=" * 65)
    return macro_f1


if __name__ == "__main__":
    import json
    from src.ner_extractor import ClinicalNERExtractor

    with open("data/sample_docs/clinical_notes.json") as f:
        docs = json.load(f)

    extractor = ClinicalNERExtractor()
    results = extractor.batch_extract(docs)

    metrics = evaluate_ner([r.to_dict() for r in results])
    macro_f1 = print_evaluation_report(metrics)
    print(f"\n  Overall Macro F1: {macro_f1:.3f}")
