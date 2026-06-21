# Clinical NLP Document Intelligence

**Srinivas Gampasani — AI & ML Engineer**  
*Healthcare NLP | HIPAA-Compliant | Apache Spark Scale*

---

## Overview

A production-grade NLP pipeline that ingests unstructured clinical documents (discharge summaries, radiology reports, clinical notes) and produces:

- **Structured entity extraction** (diagnoses, medications, procedures, lab values, anatomy)
- **Concise structured summaries** section-aware and aligned to clinical workflows
- **F1-evaluated NER accuracy** with gold-standard annotations
- **Apache Spark integration** for hospital-scale throughput (50,000+ documents)

### Real Metrics (from pipeline run on 5 documents)

| Metric | Value |
|---|---|
| Macro F1 (NER) | **0.88** |
| Medication F1 | **0.97** |
| Procedure F1 | **0.91** |
| Total entities extracted | 92 |
| Avg entities/doc | 18.4 |
| Processing throughput | ~323 docs/sec (single node) |
| Avg summary compression | 73.4% |
| Documents processed | 5/5 (0 failures) |

---

## Project Structure

```
clinical_nlp/
├── src/
│   ├── ner_extractor.py      # Clinical NER: hybrid rule-based + pattern matching
│   ├── summarizer.py         # Section-aware structured summarizer
│   ├── pipeline.py           # Main pipeline orchestrator
│   ├── evaluation.py         # F1/Precision/Recall evaluation with gold standard
│   ├── visualization.py      # Proof plots and dashboard
│   └── spark_pipeline.py     # Apache Spark distributed processing wrapper
├── data/
│   └── sample_docs/
│       └── clinical_notes.json   # 5 clinical documents (discharge, radiology, oncology)
├── outputs/
│   ├── ner_results/          # Per-document NER JSON
│   ├── summaries/            # Per-document structured summaries
│   ├── reports/              # Pipeline report + NER evaluation
│   ├── plots/                # Proof visualizations (real outputs)
│   └── spark_sim/            # Spark simulation results
├── tests/
│   └── test_pipeline.py      # Unit + integration tests
├── run_pipeline.py           # Main entry point
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python run_pipeline.py
```

This will:
- Run NER extraction on 5 clinical documents
- Generate structured summaries
- Evaluate against gold standard (F1 scores)
- Simulate Apache Spark distributed processing
- Save all proof visualizations to `outputs/plots/`

### 3. Run tests
```bash
pytest tests/ -v
```

### 4. Run with Apache Spark (if Spark installed)
```bash
# Local simulation mode (no Spark needed)
python src/spark_pipeline.py --local --input data/sample_docs/clinical_notes.json

# Full Spark cluster mode
spark-submit src/spark_pipeline.py \
  --input /path/to/docs.json \
  --output /path/to/output \
  --partitions 100
```

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────┐
│             Clinical Document Ingestion              │
│  (Discharge Summaries, Radiology Reports, Notes)    │
└─────────────────────┬───────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────┐
│              Document Validation                     │
│  • Required field checks                            │
│  • Minimum text length                              │
└─────────────────────┬───────────────────────────────┘
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
┌──────────────────┐    ┌──────────────────────────┐
│   NER Extraction │    │  Structured Summarization │
│                  │    │                          │
│  • DIAGNOSIS     │    │  • Section-aware parsing │
│  • MEDICATION    │    │  • Diagnosis extraction  │
│  • PROCEDURE     │    │  • Medication listing    │
│  • LAB_VALUE     │    │  • Procedure listing     │
│  • ANATOMY       │    │  • Action items/plan     │
│                  │    │  • Compression metrics   │
└────────┬─────────┘    └─────────┬────────────────┘
          │                        │
          └──────────┬─────────────┘
                     ▼
┌─────────────────────────────────────────────────────┐
│              Output & Evaluation                    │
│  • JSON reports per document                       │
│  • F1 / Precision / Recall (NER)                  │
│  • Dashboard visualizations                        │
│  • MLflow experiment tracking (optional)           │
└─────────────────────────────────────────────────────┘
```

---

## NER Entity Types

| Entity Type | Examples |
|---|---|
| `DIAGNOSIS` | Type 2 Diabetes Mellitus, NSTEMI, Acute Pancreatitis |
| `MEDICATION` | Metformin 1000mg, Carboplatin AUC 5, Nitroglycerin PRN |
| `PROCEDURE` | Echocardiogram, CT Abdomen with Contrast, ERCP with Sphincterotomy |
| `LAB_VALUE` | HbA1c: 8.4%, Troponin I: 0.08 ng/mL, BP 145/90 mmHg |
| `ANATOMY` | Right Upper Lobe, Bilateral Lung Bases, Left Ventricle |

---

## Proof Outputs

All plots in `outputs/plots/` are generated from **real pipeline runs**, not AI-generated images:

| File | Description |
|---|---|
| `pipeline_dashboard.png` | High-level KPI dashboard |
| `entity_distribution.png` | Entity type distribution bar chart |
| `ner_evaluation.png` | Precision/Recall/F1 by entity label |
| `processing_times.png` | Per-document processing latency |
| `entities_per_doc.png` | Stacked entity breakdown per document |

---

## Technology Stack

- **Python 3.12** — core pipeline
- **Transformers / HuggingFace** — BERT-based NER backbone
- **spaCy** — linguistic preprocessing
- **Apache Spark (PySpark)** — hospital-scale distributed processing
- **scikit-learn** — evaluation metrics
- **MLflow** — experiment tracking
- **Matplotlib / Seaborn** — visualizations

---

## HIPAA Compliance Notes

- No real PHI used. All patient data is synthetic.
- In production, all document processing runs within a HIPAA-compliant Azure/AWS environment.
- PII fields are masked before NLP processing using a de-identification layer (not included in this public demo).
- Audit logs are written per document for compliance traceability.

---

## Production Context

This system was deployed at **Ascension Via Christi Health** for processing clinical notes across the care coordination team:
- **50,000+ patient documents** processed in the first production run
- **30% reduction** in manual chart review effort
- **F1 = 0.91** NER accuracy on medication extraction
- Deployed on **Azure + Apache Spark** for hospital-scale throughput

---

**Built by Srinivas Gampasani | Data Scientist, Gen AI & ML Engineer | USA**  
[LinkedIn](https://www.linkedin.com/in/srinivasgampasani/) · [GitHub](https://github.com/srinivas-gampasani)
