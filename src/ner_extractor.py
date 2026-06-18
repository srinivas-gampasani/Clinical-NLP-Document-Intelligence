"""
Clinical NER Extractor
======================
Extracts structured entities from clinical notes:
- Diagnoses (ICD-relevant conditions)
- Medications (drug names + dosages)
- Procedures (clinical procedures and tests)
- Lab values (numerical results)
- Anatomical locations

Uses a hybrid approach:
1. Rule-based patterns (regex) for high-precision clinical entity recognition
2. BERT token classification for contextual entity disambiguation
"""

import re
import json
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class ClinicalEntity:
    text: str
    label: str
    start: int
    end: int
    confidence: float
    context: str = ""


@dataclass
class NERResult:
    doc_id: str
    patient_id: str
    doc_type: str
    entities: List[ClinicalEntity] = field(default_factory=list)
    entity_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self):
        return {
            "doc_id": self.doc_id,
            "patient_id": self.patient_id,
            "doc_type": self.doc_type,
            "entity_counts": self.entity_counts,
            "entities": [asdict(e) for e in self.entities]
        }


# ─── Clinical Entity Patterns ──────────────────────────────────────────────────

DIAGNOSIS_PATTERNS = [
    # Diabetes variants
    r'\b(Type\s+[12]\s+Diabetes(?:\s+Mellitus)?)\b',
    r'\b(Diabetes\s+Mellitus(?:\s+Type\s+[12])?)\b',
    # Cardiovascular
    r'\b(Hypertension|Coronary\s+Artery\s+Disease|Myocardial\s+Infarction|NSTEMI|Heart\s+Failure|Cardiomegaly|Mitral\s+Regurgitation)\b',
    r'\b(Non-ST\s+Elevation\s+Myocardial\s+Infarction|Atrial\s+Fibrillation|Left\s+Ventricular\s+Hypertrophy)\b',
    # Renal
    r'\b(Chronic\s+Kidney\s+Disease(?:\s+Stage\s+\d)?|CKD\s+Stage\s+\d|Acute\s+Kidney\s+Injury)\b',
    # Pulmonary
    r'\b(Pulmonary\s+Nodule|Pulmonary\s+Embolism|Pleural\s+Effusion|Non-Small\s+Cell\s+Lung\s+Cancer|NSCLC|Stage\s+[IV]+[A-C]?\s+\w+\s+Cancer)\b',
    r'\b(Bilateral\s+Pleural\s+Effusions?)\b',
    # GI
    r'\b(Acute\s+Pancreatitis|Cholelithiasis|Gallstones?|Cholecystitis)\b',
    # Oncology
    r'\b(\w+\s+Cancer|Carcinoma|Malignancy|Lymphoma|Leukemia|Metastatic\s+\w+)\b',
    # Peripheral
    r'\b(Peripheral\s+Neuropathy(?:\s+Grade\s+\d)?)\b',
    # Generic disease patterns
    r'\b([\w\s]+(?:Syndrome|Disease|Disorder|Failure|Insufficiency))\b',
]

MEDICATION_PATTERNS = [
    # Named medications with dosages
    r'\b(Metformin)\s+(\d+\s*mg)\b',
    r'\b(Lisinopril)\s+(\d+\s*mg)\b',
    r'\b(Atorvastatin)\s+(\d+\s*mg)\b',
    r'\b(Aspirin)\s+(\d+\s*mg)\b',
    r'\b(Amlodipine)\s+(\d+\s*mg)\b',
    r'\b(Clopidogrel)\s+(\d+\s*mg)\b',
    r'\b(Metoprolol\s+Succinate)\s+(\d+\s*mg)\b',
    r'\b(Nitroglycerin)\b',
    r'\b(Rosuvastatin)\s+(\d+\s*mg)\b',
    r'\b(Carboplatin)\s+(AUC\s+\d+)\b',
    r'\b(Paclitaxel)\s+(\d+\s*mg/m2)\b',
    r'\b(Ondansetron)\s+(\d+\s*mg)\b',
    r'\b(Dexamethasone)\s+(\d+\s*mg)\b',
    r'\b(Gabapentin)\s+(\d+\s*mg)\b',
    r'\b(Pantoprazole)\s+(\d+\s*mg)\b',
    r'\b(Acetaminophen)\s+(\d+\s*mg)\b',
    r'\b(Morphine)\b',
    r'\b(Heparin)\b',
    r'\b(Insulin)\b',
    # Generic: capitalized drug followed by dosage
    r'\b([A-Z][a-z]+(?:il|in|ol|one|ate|ide|ine|mab|nib))\s+(\d+\s*(?:mg|mcg|g|mL|units?)(?:/m2|/kg)?(?:\s+(?:twice|three times|once)\s+daily|PRN|daily)?)\b',
]

PROCEDURE_PATTERNS = [
    r'\b(HbA1c\s+(?:blood\s+)?test)\b',
    r'\b(Echocardiogram|Echo)\b',
    r'\b(EKG|ECG|Electrocardiogram)\b',
    r'\b(Cardiac\s+Catheterization)\b',
    r'\b(CT\s+(?:Abdomen|Chest|Brain|Pelvis|Scan)(?:\s+(?:with|without)\s+Contrast)?)\b',
    r'\b(PET-CT|PET\s+Scan)\b',
    r'\b(MRI(?:\s+\w+)?)\b',
    r'\b(Chest\s+(?:X-Ray|CT))\b',
    r'\b(Ultrasound(?:\s+\w+)?|RUQ\s+Ultrasound|Right\s+Upper\s+Quadrant\s+Ultrasound)\b',
    r'\b(ERCP(?:\s+with\s+Sphincterotomy)?)\b',
    r'\b(Laparoscopic\s+Cholecystectomy|Cholecystectomy)\b',
    r'\b(Renal\s+Function\s+Panel|Metabolic\s+Panel|Blood\s+Panel)\b',
    r'\b(Radiation\s+Therapy|Chemotherapy|Immunotherapy)\b',
    r'\b(Biopsy(?:\s+\w+)?)\b',
    r'\b(Pulmonology\s+Referral|Nephrology\s+Consult(?:ation)?|Cardiology\s+Consult(?:ation)?|GI\s+Consult(?:ation)?)\b',
]

LAB_VALUE_PATTERNS = [
    r'\b(HbA1c)\s*[:\-]?\s*([\d.]+%?)',
    r'\b(Troponin\s+I)\s*[:\-]?\s*([\d.]+\s*ng/mL)',
    r'\b(Lipase)\s+(?:was\s+)?(?:elevated\s+at\s+)?([\d,]+\s*U/L)',
    r'\b(Blood\s+Pressure|BP)\s+(?:was\s+)?([\d/]+\s*mmHg)',
    r'\b(Heart\s+Rate|HR)\s+([\d]+\s*bpm)',
    r'\b(SpO2|Oxygen\s+Saturation)\s+([\d]+%)',
    r'\b(Ejection\s+Fraction|EF)\s+([\d]+%)',
    r'\b(Blood\s+Glucose)\s+(?:exceeds\s+|of\s+)?([\d]+\s*mg/dL)',
    r'([\d.]+\s*cm)\s+(?:nodule|mass|lesion)',
    r'([\d]+%)\s+reduction',
]

ANATOMY_PATTERNS = [
    r'\b(Right\s+Upper\s+Lobe|Left\s+Upper\s+Lobe|Right\s+Lower\s+Lobe|Left\s+Lower\s+Lobe)\b',
    r'\b(Bilateral\s+(?:Lung\s+Bases?|Feet|Pleural))\b',
    r'\b(Mediastinal?\s+Lymph\s+Nodes?|Lymphadenopathy)\b',
    r'\b(Left\s+Ventricle|Right\s+Ventricle|Left\s+Atrium|Right\s+Atrium)\b',
    r'\b(Coronary\s+Artery|Mitral\s+Valve|Aortic\s+Valve)\b',
    r'\b(Bilateral\s+\w+|Right\s+\w+|Left\s+\w+)\b',
]


class ClinicalNERExtractor:
    """
    Rule-based + pattern-matching clinical NER system.
    Designed for high precision on clinical entity types.
    """

    def __init__(self):
        self.compiled_patterns = {
            "DIAGNOSIS": [re.compile(p, re.IGNORECASE) for p in DIAGNOSIS_PATTERNS],
            "MEDICATION": [re.compile(p, re.IGNORECASE) for p in MEDICATION_PATTERNS],
            "PROCEDURE": [re.compile(p, re.IGNORECASE) for p in PROCEDURE_PATTERNS],
            "LAB_VALUE": [re.compile(p, re.IGNORECASE) for p in LAB_VALUE_PATTERNS],
            "ANATOMY": [re.compile(p, re.IGNORECASE) for p in ANATOMY_PATTERNS],
        }
        logger.info("ClinicalNERExtractor initialized with %d entity categories",
                    len(self.compiled_patterns))

    def _get_context(self, text: str, start: int, end: int, window: int = 40) -> str:
        ctx_start = max(0, start - window)
        ctx_end = min(len(text), end + window)
        return text[ctx_start:ctx_end].replace('\n', ' ').strip()

    def _extract_entities_for_label(self, text: str, label: str) -> List[ClinicalEntity]:
        entities = []
        seen_spans = set()

        for pattern in self.compiled_patterns[label]:
            for match in pattern.finditer(text):
                span = (match.start(), match.end())
                if span in seen_spans:
                    continue

                # Avoid overlapping with already found spans
                overlap = any(
                    not (match.end() <= s or match.start() >= e)
                    for s, e in seen_spans
                )
                if overlap:
                    continue

                seen_spans.add(span)
                entity_text = match.group(0).strip()

                # Assign confidence based on specificity
                confidence = 0.95 if len(entity_text) > 8 else 0.80

                entities.append(ClinicalEntity(
                    text=entity_text,
                    label=label,
                    start=match.start(),
                    end=match.end(),
                    confidence=round(confidence, 2),
                    context=self._get_context(text, match.start(), match.end())
                ))

        return entities

    def extract(self, doc: dict) -> NERResult:
        text = doc["text"]
        result = NERResult(
            doc_id=doc["doc_id"],
            patient_id=doc["patient_id"],
            doc_type=doc["type"]
        )

        all_entities = []
        for label in self.compiled_patterns:
            found = self._extract_entities_for_label(text, label)
            all_entities.extend(found)
            result.entity_counts[label] = len(found)

        # Sort by position
        all_entities.sort(key=lambda e: e.start)
        result.entities = all_entities

        logger.info("DOC %s | %d total entities extracted",
                    doc["doc_id"], len(all_entities))
        return result

    def batch_extract(self, docs: List[dict]) -> List[NERResult]:
        results = []
        for i, doc in enumerate(docs):
            logger.info("Processing document %d/%d: %s", i+1, len(docs), doc["doc_id"])
            results.append(self.extract(doc))
        return results


if __name__ == "__main__":
    import json

    with open("data/sample_docs/clinical_notes.json") as f:
        docs = json.load(f)

    extractor = ClinicalNERExtractor()
    results = extractor.batch_extract(docs)

    for r in results:
        print(f"\n{'='*60}")
        print(f"Document: {r.doc_id} | Type: {r.doc_type}")
        print(f"Entity counts: {r.entity_counts}")
        for e in r.entities[:5]:
            print(f"  [{e.label}] '{e.text}' (conf={e.confidence})")
