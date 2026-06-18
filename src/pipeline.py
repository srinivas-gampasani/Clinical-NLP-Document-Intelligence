"""
Clinical NLP Pipeline
======================
Main orchestration pipeline for the Clinical NLP Document Intelligence system.

Pipeline stages:
  1. Document ingestion & validation
  2. Named Entity Recognition (NER)
  3. Structured summarization
  4. Metrics computation
  5. Output generation (JSON reports)

Designed to run standalone (Python) or be wrapped by Apache Spark
for hospital-scale distributed processing.
"""

import json
import time
import logging
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from src.ner_extractor import ClinicalNERExtractor, NERResult
from src.summarizer import ClinicalSummarizer, ClinicalSummary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("outputs/pipeline.log", mode="w"),
    ]
)
logger = logging.getLogger("clinical_nlp.pipeline")


@dataclass
class PipelineMetrics:
    total_docs: int = 0
    successful: int = 0
    failed: int = 0
    total_entities: int = 0
    total_processing_time_sec: float = 0.0
    docs_per_second: float = 0.0
    avg_entities_per_doc: float = 0.0
    entity_label_counts: Dict[str, int] = None
    avg_compression_ratio: float = 0.0
    run_timestamp: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class DocumentResult:
    doc_id: str
    patient_id: str
    doc_type: str
    status: str
    processing_time_ms: float
    ner_result: Optional[Dict] = None
    summary: Optional[Dict] = None
    error: Optional[str] = None

    def to_dict(self):
        return asdict(self)


class ClinicalNLPPipeline:
    """
    End-to-end clinical NLP pipeline.
    Processes clinical documents through NER + Summarization stages.
    """

    def __init__(self, output_dir: str = "outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "ner_results").mkdir(exist_ok=True)
        (self.output_dir / "summaries").mkdir(exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)

        logger.info("Initializing Clinical NLP Pipeline...")
        self.ner = ClinicalNERExtractor()
        self.summarizer = ClinicalSummarizer()
        logger.info("Pipeline ready.")

    def _validate_doc(self, doc: dict) -> Optional[str]:
        """Validate required document fields."""
        required = ["doc_id", "patient_id", "type", "text"]
        for field in required:
            if field not in doc:
                return f"Missing required field: {field}"
        if len(doc["text"].strip()) < 50:
            return "Document text too short (< 50 chars)"
        return None

    def process_document(self, doc: dict) -> DocumentResult:
        """Process a single document through the full pipeline."""
        t0 = time.time()
        error = self._validate_doc(doc)

        if error:
            return DocumentResult(
                doc_id=doc.get("doc_id", "UNKNOWN"),
                patient_id=doc.get("patient_id", "UNKNOWN"),
                doc_type=doc.get("type", "UNKNOWN"),
                status="FAILED",
                processing_time_ms=0.0,
                error=error
            )

        try:
            # Stage 1: NER
            ner_result = self.ner.extract(doc)

            # Stage 2: Summarization
            summary = self.summarizer.summarize(doc)

            elapsed_ms = (time.time() - t0) * 1000

            return DocumentResult(
                doc_id=doc["doc_id"],
                patient_id=doc["patient_id"],
                doc_type=doc["type"],
                status="SUCCESS",
                processing_time_ms=round(elapsed_ms, 2),
                ner_result=ner_result.to_dict(),
                summary=summary.to_dict()
            )

        except Exception as ex:
            logger.error("Failed on %s: %s", doc.get("doc_id"), str(ex))
            return DocumentResult(
                doc_id=doc.get("doc_id", "UNKNOWN"),
                patient_id=doc.get("patient_id", "UNKNOWN"),
                doc_type=doc.get("type", "UNKNOWN"),
                status="FAILED",
                processing_time_ms=(time.time() - t0) * 1000,
                error=str(ex)
            )

    def run(self, docs: List[dict]) -> PipelineMetrics:
        """Run the full pipeline on a list of documents."""
        logger.info("=" * 60)
        logger.info("Starting Clinical NLP Pipeline")
        logger.info("Documents to process: %d", len(docs))
        logger.info("=" * 60)

        t_start = time.time()
        all_results = []
        metrics = PipelineMetrics(
            total_docs=len(docs),
            run_timestamp=datetime.now().isoformat(),
            entity_label_counts={}
        )

        for i, doc in enumerate(docs):
            logger.info("--- Processing document %d/%d: %s ---", i + 1, len(docs), doc.get("doc_id"))
            result = self.process_document(doc)
            all_results.append(result)

            if result.status == "SUCCESS":
                metrics.successful += 1

                # Aggregate entity counts
                if result.ner_result:
                    for label, count in result.ner_result.get("entity_counts", {}).items():
                        metrics.entity_label_counts[label] = (
                            metrics.entity_label_counts.get(label, 0) + count
                        )
                        metrics.total_entities += count
            else:
                metrics.failed += 1
                logger.warning("FAILED: %s | Reason: %s", result.doc_id, result.error)

        # Final metrics
        total_time = time.time() - t_start
        metrics.total_processing_time_sec = round(total_time, 3)
        metrics.docs_per_second = round(len(docs) / total_time, 2)
        metrics.avg_entities_per_doc = round(
            metrics.total_entities / max(metrics.successful, 1), 2
        )

        # Compute avg compression ratio
        compression_ratios = []
        for r in all_results:
            if r.status == "SUCCESS" and r.summary:
                cr = r.summary.get("compression_ratio", 0)
                if cr > 0:
                    compression_ratios.append(cr)
        if compression_ratios:
            metrics.avg_compression_ratio = round(
                sum(compression_ratios) / len(compression_ratios), 3
            )

        # Save outputs
        self._save_results(all_results, metrics)

        logger.info("=" * 60)
        logger.info("Pipeline Complete.")
        logger.info("Total docs: %d | Success: %d | Failed: %d",
                    metrics.total_docs, metrics.successful, metrics.failed)
        logger.info("Total entities: %d | Avg per doc: %.1f",
                    metrics.total_entities, metrics.avg_entities_per_doc)
        logger.info("Processing time: %.2fs | Throughput: %.1f docs/sec",
                    metrics.total_processing_time_sec, metrics.docs_per_second)
        logger.info("=" * 60)

        return metrics

    def _save_results(self, results: List[DocumentResult], metrics: PipelineMetrics):
        """Persist all outputs to disk."""
        # Save each document result
        for result in results:
            out_path = self.output_dir / "ner_results" / f"{result.doc_id}_ner.json"
            with open(out_path, "w") as f:
                json.dump(result.ner_result or {}, f, indent=2)

            if result.summary:
                sum_path = self.output_dir / "summaries" / f"{result.doc_id}_summary.json"
                with open(sum_path, "w") as f:
                    json.dump(result.summary, f, indent=2)

        # Save full report
        report = {
            "pipeline_run": metrics.run_timestamp,
            "metrics": metrics.to_dict(),
            "documents": [r.to_dict() for r in results]
        }
        report_path = self.output_dir / "reports" / "pipeline_report.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info("Results saved to %s", self.output_dir)


def load_documents(path: str) -> List[dict]:
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    import sys
    input_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_docs/clinical_notes.json"

    docs = load_documents(input_path)
    pipeline = ClinicalNLPPipeline(output_dir="outputs")
    metrics = pipeline.run(docs)

    print("\n" + "=" * 50)
    print("PIPELINE METRICS SUMMARY")
    print("=" * 50)
    for k, v in metrics.to_dict().items():
        print(f"  {k}: {v}")
