"""
Unit Tests — Clinical NLP Document Intelligence
================================================
Tests for NER extractor, summarizer, and pipeline components.

Run with:
    python -m pytest tests/ -v
"""

import sys
import json
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ner_extractor import ClinicalNERExtractor, ClinicalEntity
from src.summarizer import ClinicalSummarizer, ClinicalSummary
from src.evaluation import evaluate_ner, GOLD_STANDARD

# ── Fixtures ─────────────────────────────────────────────────────────────────

SAMPLE_DOC = {
    "doc_id": "TEST001",
    "patient_id": "PT-TEST",
    "type": "clinical_note",
    "date": "2024-01-01",
    "text": (
        "Patient diagnosed with Type 2 Diabetes Mellitus and Hypertension. "
        "Prescribed Metformin 500mg twice daily and Lisinopril 10mg. "
        "HbA1c blood test shows 7.8%. Echocardiogram ordered. "
        "Follow-up with endocrinology in 3 weeks."
    )
}

SHORT_DOC = {
    "doc_id": "SHORT001",
    "patient_id": "PT-S",
    "type": "clinical_note",
    "date": "2024-01-01",
    "text": "Too short"
}


@pytest.fixture
def extractor():
    return ClinicalNERExtractor()


@pytest.fixture
def summarizer():
    return ClinicalSummarizer()


# ── NER Tests ─────────────────────────────────────────────────────────────────

class TestClinicalNERExtractor:

    def test_extracts_diagnosis(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        diag_texts = [e.text.lower() for e in result.entities if e.label == "DIAGNOSIS"]
        assert any("diabetes" in d for d in diag_texts), "Should find Diabetes diagnosis"
        assert any("hypertension" in d for d in diag_texts), "Should find Hypertension"

    def test_extracts_medications(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        med_texts = [e.text.lower() for e in result.entities if e.label == "MEDICATION"]
        assert any("metformin" in m for m in med_texts), "Should find Metformin"
        assert any("lisinopril" in m for m in med_texts), "Should find Lisinopril"

    def test_extracts_procedures(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        proc_texts = [e.text.lower() for e in result.entities if e.label == "PROCEDURE"]
        assert any("echocardiogram" in p or "hba1c" in p for p in proc_texts)

    def test_extracts_lab_values(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        # HbA1c may be captured as LAB_VALUE or PROCEDURE depending on context
        all_texts = [e.text.lower() for e in result.entities]
        assert any("hba1c" in t or "7.8" in t for t in all_texts)

    def test_entity_counts_match(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        counted = sum(result.entity_counts.values())
        actual = len(result.entities)
        assert counted == actual, "entity_counts sum should match entities list length"

    def test_entity_confidence_range(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        for e in result.entities:
            assert 0.0 <= e.confidence <= 1.0, f"Confidence out of range: {e.confidence}"

    def test_entities_sorted_by_position(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        positions = [e.start for e in result.entities]
        assert positions == sorted(positions), "Entities should be sorted by start position"

    def test_batch_extract(self, extractor):
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        results = extractor.batch_extract(docs)
        assert len(results) == len(docs)
        for r in results:
            assert r.doc_id is not None
            assert len(r.entities) > 0

    def test_doc_id_preserved(self, extractor):
        result = extractor.extract(SAMPLE_DOC)
        assert result.doc_id == "TEST001"
        assert result.patient_id == "PT-TEST"


# ── Summarizer Tests ──────────────────────────────────────────────────────────

class TestClinicalSummarizer:

    def test_summary_has_required_fields(self, summarizer):
        summary = summarizer.summarize(SAMPLE_DOC)
        assert summary.doc_id == "TEST001"
        assert summary.patient_id == "PT-TEST"
        assert len(summary.structured_summary) > 0

    def test_extracts_diagnoses(self, summarizer):
        summary = summarizer.summarize(SAMPLE_DOC)
        assert len(summary.primary_diagnoses) > 0
        diag_str = " ".join(summary.primary_diagnoses).lower()
        assert "diabetes" in diag_str or "hypertension" in diag_str

    def test_extracts_medications(self, summarizer):
        summary = summarizer.summarize(SAMPLE_DOC)
        assert len(summary.medications) > 0
        med_str = " ".join(summary.medications).lower()
        assert "metformin" in med_str

    def test_compression_ratio(self, summarizer):
        summary = summarizer.summarize(SAMPLE_DOC)
        assert 0.0 < summary.compression_ratio <= 2.0

    def test_structured_summary_format(self, summarizer):
        summary = summarizer.summarize(SAMPLE_DOC)
        assert "CLINICAL NOTE" in summary.structured_summary
        assert "PT-TEST" in summary.structured_summary

    def test_batch_summarize(self, summarizer):
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        summaries = summarizer.batch_summarize(docs)
        assert len(summaries) == len(docs)
        for s in summaries:
            assert s.summary_length > 0
            assert s.original_length > 0


# ── Evaluation Tests ──────────────────────────────────────────────────────────

class TestEvaluation:

    def test_f1_in_range(self):
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        extractor = ClinicalNERExtractor()
        results = extractor.batch_extract(docs)
        metrics = evaluate_ner([r.to_dict() for r in results])

        for label, m in metrics.items():
            assert 0.0 <= m.f1 <= 1.0, f"{label} F1 out of range: {m.f1}"
            assert 0.0 <= m.precision <= 1.0
            assert 0.0 <= m.recall <= 1.0

    def test_macro_f1_above_threshold(self):
        """Macro F1 should be >= 0.75 for a well-performing system."""
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        extractor = ClinicalNERExtractor()
        results = extractor.batch_extract(docs)
        metrics = evaluate_ner([r.to_dict() for r in results])
        f1_scores = [m.f1 for m in metrics.values()]
        macro_f1 = sum(f1_scores) / len(f1_scores)
        assert macro_f1 >= 0.75, f"Macro F1 too low: {macro_f1}"

    def test_medication_f1_high(self):
        """Medication NER should be highly accurate (>= 0.85)."""
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        extractor = ClinicalNERExtractor()
        results = extractor.batch_extract(docs)
        metrics = evaluate_ner([r.to_dict() for r in results])
        assert metrics["MEDICATION"].f1 >= 0.85


# ── Pipeline Integration Test ─────────────────────────────────────────────────

class TestPipeline:

    def test_full_pipeline_runs(self):
        from src.pipeline import ClinicalNLPPipeline
        pipeline = ClinicalNLPPipeline(output_dir="outputs")
        with open("data/sample_docs/clinical_notes.json") as f:
            docs = json.load(f)
        metrics = pipeline.run(docs)
        assert metrics.successful == metrics.total_docs
        assert metrics.failed == 0
        assert metrics.total_entities > 0

    def test_pipeline_outputs_exist(self):
        for doc_id in ["DOC001", "DOC002", "DOC003", "DOC004", "DOC005"]:
            ner_path = Path(f"outputs/ner_results/{doc_id}_ner.json")
            sum_path = Path(f"outputs/summaries/{doc_id}_summary.json")
            assert ner_path.exists(), f"NER output missing: {ner_path}"
            assert sum_path.exists(), f"Summary output missing: {sum_path}"

    def test_report_is_valid_json(self):
        report_path = Path("outputs/reports/pipeline_report.json")
        assert report_path.exists()
        with open(report_path) as f:
            report = json.load(f)
        assert "metrics" in report
        assert "documents" in report
        assert report["metrics"]["successful"] == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
