"""
Clinical Document Summarizer
=============================
Generates structured clinical summaries from unstructured notes.

Approach:
- Section-aware extraction (Diagnosis, Medications, Procedures, Plan)
- Template-based structured output aligned with clinical workflows
- Supports discharge summaries, radiology reports, clinical notes
- Calculates extractive compression ratio
"""

import re
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ClinicalSummary:
    doc_id: str
    patient_id: str
    doc_type: str
    primary_diagnoses: List[str] = field(default_factory=list)
    medications: List[str] = field(default_factory=list)
    procedures: List[str] = field(default_factory=list)
    key_findings: List[str] = field(default_factory=list)
    action_items: List[str] = field(default_factory=list)
    structured_summary: str = ""
    original_length: int = 0
    summary_length: int = 0
    compression_ratio: float = 0.0

    def to_dict(self):
        return asdict(self)


# Section heading patterns for clinical note segmentation
SECTION_PATTERNS = {
    "diagnosis": re.compile(
        r'(?:Diagnosis|Diagnos[ei]s|Assessment|Impression|Findings?)[:.\-]\s*(.*?)(?=\n[A-Z]|\Z)',
        re.IGNORECASE | re.DOTALL
    ),
    "medications": re.compile(
        r'(?:Medications?|Current\s+Medications?|Meds?|Drug[s]?\s+(?:on\s+Discharge)?)[:.\-]\s*(.*?)(?=\n[A-Z]|\Z)',
        re.IGNORECASE | re.DOTALL
    ),
    "procedures": re.compile(
        r'(?:Procedures?\s+(?:Performed)?|Diagnostic\s+Tests?|Labs?|Workup)[:.\-]\s*(.*?)(?=\n[A-Z]|\Z)',
        re.IGNORECASE | re.DOTALL
    ),
    "plan": re.compile(
        r'(?:Plan|Discharge\s+(?:Instructions?|Plan)|Recommendation[s]?|Follow.?[Uu]p)[:.\-]\s*(.*?)(?=\n[A-Z]|\Z)',
        re.IGNORECASE | re.DOTALL
    ),
    "findings": re.compile(
        r'(?:Findings?|Observations?|Hospital\s+Course)[:.\-]\s*(.*?)(?=\n[A-Z]|\Z)',
        re.IGNORECASE | re.DOTALL
    ),
}

DIAGNOSIS_TERMS = re.compile(
    r'\b(Type\s+[12]\s+Diabetes\s+Mellitus|Hypertension|Coronary\s+Artery\s+Disease|'
    r'Myocardial\s+Infarction|NSTEMI|Non-ST\s+Elevation\s+Myocardial\s+Infarction|'
    r'Chronic\s+Kidney\s+Disease(?:\s+Stage\s+\d)?|Acute\s+Pancreatitis|Cholelithiasis|'
    r'Non-Small\s+Cell\s+Lung\s+Cancer|NSCLC|Stage\s+[IV]+[A-C]?\s+\w+\s+Cancer|'
    r'Peripheral\s+Neuropathy(?:\s+Grade\s+\d)?|Cardiomegaly|Heart\s+Failure|'
    r'Pulmonary\s+Nodule|Bilateral\s+Pleural\s+Effusions?)\b',
    re.IGNORECASE
)

MED_TERM = re.compile(
    r'\b(Metformin|Lisinopril|Atorvastatin|Aspirin|Amlodipine|Clopidogrel|'
    r'Metoprolol\s+Succinate|Nitroglycerin|Rosuvastatin|Carboplatin|Paclitaxel|'
    r'Ondansetron|Dexamethasone|Gabapentin|Pantoprazole|Acetaminophen|Morphine|'
    r'Heparin|Insulin)\b(?:\s+[\d.]+\s*(?:mg|mcg|g|mL|AUC)\s*\d*)?',
    re.IGNORECASE
)

PROCEDURE_TERM = re.compile(
    r'\b(HbA1c\s+(?:blood\s+)?test|Echocardiogram|EKG|ECG|Cardiac\s+Catheterization|'
    r'CT\s+(?:Abdomen|Chest|Brain|Pelvis)?(?:\s+(?:with|without)\s+Contrast)?|'
    r'PET-CT\s+(?:Scan)?|MRI\b|Chest\s+X-Ray|Ultrasound\b|ERCP(?:\s+with\s+Sphincterotomy)?|'
    r'Laparoscopic\s+Cholecystectomy|Cholecystectomy|Renal\s+Function\s+Panel|'
    r'Radiation\s+Therapy|Chemotherapy|Biopsy)\b',
    re.IGNORECASE
)

ACTION_TERMS = re.compile(
    r'(?:Follow.?up|Consult|Refer(?:ral)?|Admit|Schedule|Monitor|Continue|Start|'
    r'Recommend|Return\s+to\s+ER|Repeat\s+imaging)[^\.\n]{5,80}',
    re.IGNORECASE
)


def _clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\n{2,}', '\n', text)
    return text.strip()


def _extract_sentences_with(text: str, pattern: re.Pattern, max_items: int = 5) -> List[str]:
    found = []
    seen = set()
    for match in pattern.finditer(text):
        item = match.group(0).strip().rstrip(',.')
        key = item.lower()[:40]
        if key not in seen:
            seen.add(key)
            found.append(item)
        if len(found) >= max_items:
            break
    return found


class ClinicalSummarizer:
    """
    Template-based clinical document summarizer.
    Produces structured, section-aware summaries.
    """

    def __init__(self):
        logger.info("ClinicalSummarizer initialized")

    def _get_doc_header(self, doc: dict) -> str:
        type_labels = {
            "discharge_summary": "DISCHARGE SUMMARY",
            "radiology_report": "RADIOLOGY REPORT",
            "clinical_note": "CLINICAL NOTE",
        }
        return type_labels.get(doc["type"], doc["type"].upper())

    def summarize(self, doc: dict) -> ClinicalSummary:
        text = doc["text"]
        summary = ClinicalSummary(
            doc_id=doc["doc_id"],
            patient_id=doc["patient_id"],
            doc_type=doc["type"],
            original_length=len(text.split())
        )

        # Extract structured fields
        summary.primary_diagnoses = _extract_sentences_with(text, DIAGNOSIS_TERMS, max_items=6)
        summary.medications = _extract_sentences_with(text, MED_TERM, max_items=8)
        summary.procedures = _extract_sentences_with(text, PROCEDURE_TERM, max_items=6)
        summary.action_items = _extract_sentences_with(text, ACTION_TERMS, max_items=5)

        # Extract key findings from findings/impression sections
        for label in ["findings", "diagnosis", "plan"]:
            match = SECTION_PATTERNS[label].search(text)
            if match:
                section_text = match.group(1).strip()
                sentences = [s.strip() for s in re.split(r'[.\n]', section_text) if len(s.strip()) > 20]
                summary.key_findings.extend(sentences[:3])
                if summary.key_findings:
                    break

        # Build structured summary
        parts = []
        parts.append(f"[{self._get_doc_header(doc)}]")
        parts.append(f"Patient ID: {doc['patient_id']} | Date: {doc.get('date', 'N/A')}")
        parts.append("")

        if summary.primary_diagnoses:
            parts.append("PRIMARY DIAGNOSES:")
            for d in summary.primary_diagnoses[:4]:
                parts.append(f"  • {d}")

        if summary.medications:
            parts.append("\nMEDICATIONS:")
            for m in summary.medications[:5]:
                parts.append(f"  • {m}")

        if summary.procedures:
            parts.append("\nPROCEDURES / TESTS:")
            for p in summary.procedures[:4]:
                parts.append(f"  • {p}")

        if summary.key_findings:
            parts.append("\nKEY FINDINGS:")
            for f in summary.key_findings[:3]:
                parts.append(f"  • {f}")

        if summary.action_items:
            parts.append("\nACTION ITEMS / PLAN:")
            for a in summary.action_items[:3]:
                parts.append(f"  • {a}")

        summary.structured_summary = "\n".join(parts)
        summary.summary_length = len(summary.structured_summary.split())
        if summary.original_length > 0:
            summary.compression_ratio = round(summary.summary_length / summary.original_length, 3)

        logger.info("DOC %s | Summary: %d→%d words (ratio=%.2f)",
                    doc["doc_id"], summary.original_length,
                    summary.summary_length, summary.compression_ratio)
        return summary

    def batch_summarize(self, docs: List[dict]) -> List[ClinicalSummary]:
        results = []
        for i, doc in enumerate(docs):
            logger.info("Summarizing %d/%d: %s", i + 1, len(docs), doc["doc_id"])
            results.append(self.summarize(doc))
        return results


if __name__ == "__main__":
    import json

    with open("data/sample_docs/clinical_notes.json") as f:
        docs = json.load(f)

    summarizer = ClinicalSummarizer()
    summaries = summarizer.batch_summarize(docs)

    for s in summaries:
        print(f"\n{'='*60}")
        print(s.structured_summary)
        print(f"\nCompression ratio: {s.compression_ratio}")
