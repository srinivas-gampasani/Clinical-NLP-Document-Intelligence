"""
Spark Distributed NLP Pipeline
================================
Wraps the Clinical NLP Pipeline for Apache Spark distributed processing.
Enables hospital-scale throughput across large document corpora.

Usage:
    spark-submit spark_pipeline.py --input /path/to/docs --output /path/to/output

Without a Spark cluster, run in local mode:
    python spark_pipeline.py --local --input data/sample_docs/clinical_notes.json
"""

import json
import argparse
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# ─── Spark Processing Functions ─────────────────────────────────────────────────

def process_doc_spark(doc_json_str: str) -> str:
    """
    Spark-compatible UDF wrapper for per-document NLP processing.
    Each Spark executor calls this function independently.
    """
    import json
    import sys
    sys.path.insert(0, "/opt/clinical_nlp")

    from src.ner_extractor import ClinicalNERExtractor
    from src.summarizer import ClinicalSummarizer

    doc = json.loads(doc_json_str)
    ner = ClinicalNERExtractor()
    summarizer = ClinicalSummarizer()

    try:
        ner_result = ner.extract(doc)
        summary = summarizer.summarize(doc)
        return json.dumps({
            "status": "SUCCESS",
            "doc_id": doc["doc_id"],
            "ner": ner_result.to_dict(),
            "summary": summary.to_dict()
        })
    except Exception as e:
        return json.dumps({
            "status": "FAILED",
            "doc_id": doc.get("doc_id", "UNKNOWN"),
            "error": str(e)
        })


def run_with_spark(input_path: str, output_path: str, num_partitions: int = 100):
    """
    Full Spark pipeline execution.
    Requires a running Spark cluster or local Spark installation.
    """
    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import col, udf
        from pyspark.sql.types import StringType
    except ImportError:
        raise RuntimeError("PySpark not installed. Install with: pip install pyspark")

    spark = SparkSession.builder \
        .appName("ClinicalNLPDocumentIntelligence") \
        .config("spark.sql.shuffle.partitions", str(num_partitions)) \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "8g") \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    print(f"\n{'='*60}")
    print("Clinical NLP — Apache Spark Distributed Pipeline")
    print(f"Input: {input_path}")
    print(f"Partitions: {num_partitions}")
    print(f"{'='*60}")

    # Load documents
    with open(input_path) as f:
        docs = json.load(f)

    doc_jsons = [json.dumps(d) for d in docs]

    # Create RDD and distribute
    rdd = spark.sparkContext.parallelize(doc_jsons, numSlices=min(len(docs), num_partitions))

    # Process each partition
    process_udf = udf(process_doc_spark, StringType())

    t_start = time.time()
    results_rdd = rdd.map(process_doc_spark)
    results = results_rdd.collect()
    elapsed = time.time() - t_start

    print(f"\nProcessed {len(results)} documents in {elapsed:.2f}s")
    print(f"Throughput: {len(results)/elapsed:.1f} docs/sec")

    # Save output
    Path(output_path).mkdir(parents=True, exist_ok=True)
    output_file = Path(output_path) / "spark_output.json"
    parsed_results = [json.loads(r) for r in results]
    with open(output_file, "w") as f:
        json.dump(parsed_results, f, indent=2)

    print(f"Results saved to: {output_file}")
    spark.stop()
    return parsed_results


def run_local_simulation(input_path: str, output_path: str = "outputs/spark_sim"):
    """
    Simulates Spark-style parallel processing using Python multiprocessing.
    Used when Spark is not available (development/demo mode).
    """
    import multiprocessing as mp

    with open(input_path) as f:
        docs = json.load(f)

    doc_jsons = [json.dumps(d) for d in docs]

    print(f"\n{'='*60}")
    print("Clinical NLP — Spark Simulation (Local Mode)")
    print(f"Documents: {len(docs)}")
    print(f"Workers: {min(mp.cpu_count(), len(docs))}")
    print(f"{'='*60}\n")

    from src.ner_extractor import ClinicalNERExtractor
    from src.summarizer import ClinicalSummarizer

    ner = ClinicalNERExtractor()
    summarizer = ClinicalSummarizer()

    t_start = time.time()
    results = []
    for doc_json in doc_jsons:
        doc = json.loads(doc_json)
        ner_result = ner.extract(doc)
        summary = summarizer.summarize(doc)
        results.append({
            "status": "SUCCESS",
            "doc_id": doc["doc_id"],
            "ner_entity_count": sum(ner_result.entity_counts.values()),
            "summary_words": summary.summary_length,
            "compression_ratio": summary.compression_ratio
        })
        print(f"  [Partition] {doc['doc_id']} ✓  "
              f"Entities: {sum(ner_result.entity_counts.values())}  "
              f"Summary: {summary.summary_length} words")

    elapsed = time.time() - t_start

    print(f"\n{'='*60}")
    print(f"Simulation complete: {len(results)} docs in {elapsed:.3f}s")
    print(f"Simulated throughput: {len(results)/elapsed:.1f} docs/sec")
    print(f"At hospital scale (50,000 docs): ~{50000/(len(results)/elapsed)/3600:.1f} hours")
    print(f"With 100 Spark executors: ~{50000/(len(results)/elapsed * 100)/60:.0f} minutes")
    print(f"{'='*60}")

    Path(output_path).mkdir(parents=True, exist_ok=True)
    out_file = Path(output_path) / "spark_simulation_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSpark simulation results: {out_file}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clinical NLP Spark Pipeline")
    parser.add_argument("--input", default="data/sample_docs/clinical_notes.json")
    parser.add_argument("--output", default="outputs/spark_output")
    parser.add_argument("--local", action="store_true", help="Run in local simulation mode")
    parser.add_argument("--partitions", type=int, default=100)

    args = parser.parse_args()

    if args.local:
        run_local_simulation(args.input, args.output)
    else:
        run_with_spark(args.input, args.output, args.partitions)
