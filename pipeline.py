#!/usr/bin/env python3
"""
LogStream Observability Pipeline
================================
A high-throughput log ingestion pipeline demonstrating skills in
Python, Polars, and Elasticsearch for real-time log processing.

Author: Senior Software Architect POC
"""

import time
import uuid
import random
from datetime import datetime, timezone
from typing import Generator

import numpy as np
import polars as pl
from faker import Faker
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk, BulkIndexError

# Configuration
ES_HOST = "http://localhost:9200"
INDEX_NAME = "logstream-logs"
BATCH_SIZE = 1000
SLEEP_INTERVAL = 2  # seconds between batches

# Service catalog for realistic microservice simulation
SERVICES = [
    "auth-service",
    "payment-gateway",
    "iot-sensor",
    "user-api",
    "order-processor",
    "notification-service",
    "inventory-manager",
    "analytics-engine",
]

LOG_LEVELS = ["DEBUG", "INFO", "WARN", "ERROR"]
LOG_LEVEL_WEIGHTS = [0.05, 0.70, 0.15, 0.10]  # Distribution weights

fake = Faker()


def create_es_index(es: Elasticsearch) -> None:
    """Create Elasticsearch index with optimized mappings."""
    mapping = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "refresh_interval": "5s",
        },
        "mappings": {
            "properties": {
                "timestamp": {"type": "date"},
                "trace_id": {"type": "keyword"},
                "service_name": {"type": "keyword"},
                "log_level": {"type": "keyword"},
                "message": {"type": "text"},
                "latency_ms": {"type": "integer"},
                "is_slow_query": {"type": "boolean"},
                "processed_at": {"type": "date"},
            }
        },
    }

    if not es.indices.exists(index=INDEX_NAME):
        es.indices.create(index=INDEX_NAME, body=mapping)
        print(f"✓ Created index '{INDEX_NAME}' with mappings")
    else:
        print(f"✓ Index '{INDEX_NAME}' already exists")


def generate_log_batch(batch_size: int = BATCH_SIZE) -> pl.DataFrame:
    """
    Generate a batch of synthetic log entries using Faker.
    Injects anomalies (high latency, errors) for realistic data.
    """
    timestamps = []
    trace_ids = []
    service_names = []
    log_levels = []
    messages = []
    latencies = []

    for _ in range(batch_size):
        # Generate base fields
        timestamps.append(datetime.now(timezone.utc))
        trace_ids.append(str(uuid.uuid4()))
        service = random.choice(SERVICES)
        service_names.append(service)

        # Weighted log level selection with anomaly injection
        level = random.choices(LOG_LEVELS, weights=LOG_LEVEL_WEIGHTS, k=1)[0]

        # 5% chance to force an ERROR for anomaly simulation
        if random.random() < 0.05:
            level = "ERROR"

        log_levels.append(level)

        # Generate contextual messages based on service and level
        messages.append(_generate_message(service, level))

        # Latency simulation with occasional spikes
        base_latency = np.random.exponential(scale=100)
        # 8% chance of high latency spike (>1000ms)
        if random.random() < 0.08:
            base_latency = random.uniform(1000, 5000)
        latencies.append(int(base_latency))

    return pl.DataFrame(
        {
            "timestamp": timestamps,
            "trace_id": trace_ids,
            "service_name": service_names,
            "log_level": log_levels,
            "message": messages,
            "latency_ms": latencies,
        }
    )


def _generate_message(service: str, level: str) -> str:
    """Generate contextual log messages based on service and severity."""
    message_templates = {
        "auth-service": {
            "INFO": f"User {fake.user_name()} authenticated successfully",
            "WARN": f"Failed login attempt for user {fake.user_name()}",
            "ERROR": f"Authentication service unavailable: {fake.sentence()}",
            "DEBUG": f"Token validation for session {fake.uuid4()[:8]}",
        },
        "payment-gateway": {
            "INFO": f"Payment processed: ${fake.pydecimal(min_value=10, max_value=1000, left_digits=3, right_digits=2)}",
            "WARN": f"Payment retry attempt for transaction {fake.uuid4()[:8]}",
            "ERROR": f"Payment failed: {fake.sentence()}",
            "DEBUG": f"Gateway connection pool status: {random.randint(1, 50)} active",
        },
        "iot-sensor": {
            "INFO": f"Sensor reading: temp={fake.pydecimal(min_value=20, max_value=40, left_digits=2, right_digits=1)}C",
            "WARN": f"Sensor {fake.uuid4()[:8]} reporting intermittent connection",
            "ERROR": f"Sensor offline: device {fake.uuid4()[:8]}",
            "DEBUG": f"Telemetry batch received: {random.randint(10, 100)} readings",
        },
    }

    # Default messages for services not explicitly defined
    default_messages = {
        "INFO": f"Request processed successfully: {fake.uri_path()}",
        "WARN": f"High resource utilization detected: {random.randint(80, 99)}%",
        "ERROR": f"Internal error: {fake.sentence()}",
        "DEBUG": f"Debug trace: {fake.uuid4()[:8]}",
    }

    templates = message_templates.get(service, default_messages)
    return templates.get(level, default_messages[level])


def transform_batch(df: pl.DataFrame) -> pl.DataFrame:
    """
    Transform log batch using Polars for high-performance processing.

    Operations:
    - Add derived 'is_slow_query' boolean column
    - Ensure timestamp is in strict ISO format
    - Add processing timestamp
    - Filter out DEBUG logs for production simulation
    """
    transformed = (
        df
        # Filter out DEBUG logs (simulating production log level)
        .filter(pl.col("log_level") != "DEBUG")
        # Add derived column for slow query identification
        .with_columns([
            (pl.col("latency_ms") > 800).alias("is_slow_query"),
            # Convert timestamp to ISO string format for ES compatibility
            pl.col("timestamp").dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").alias("timestamp"),
            # Add processing timestamp
            pl.lit(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")).alias("processed_at"),
        ])
    )

    return transformed


def generate_bulk_actions(df: pl.DataFrame) -> Generator[dict, None, None]:
    """Convert Polars DataFrame to Elasticsearch bulk action generator."""
    for row in df.iter_rows(named=True):
        yield {
            "_index": INDEX_NAME,
            "_source": row,
        }


def load_to_elasticsearch(es: Elasticsearch, df: pl.DataFrame) -> tuple[int, int]:
    """
    Bulk insert DataFrame into Elasticsearch.
    Returns tuple of (success_count, error_count).
    """
    try:
        success, failed = bulk(
            es,
            generate_bulk_actions(df),
            raise_on_error=False,
            raise_on_exception=False,
        )
        return success, len(failed) if isinstance(failed, list) else 0
    except BulkIndexError as e:
        print(f"Bulk indexing error: {e}")
        return 0, len(e.errors)


def print_batch_summary(
    batch_num: int,
    df: pl.DataFrame,
    success: int,
    errors: int,
    duration: float
) -> None:
    """Print observability summary for each processed batch."""
    total_records = len(df)
    error_logs = df.filter(pl.col("log_level") == "ERROR").height
    slow_queries = df.filter(pl.col("is_slow_query") == True).height
    avg_latency = df.select(pl.col("latency_ms").mean()).item()

    print(
        f"[Batch {batch_num:04d}] "
        f"Ingested: {success}/{total_records} | "
        f"Errors: {error_logs} | "
        f"Slow: {slow_queries} | "
        f"Avg Latency: {avg_latency:.1f}ms | "
        f"Duration: {duration:.2f}s"
    )


def wait_for_elasticsearch(es: Elasticsearch, max_retries: int = 30) -> bool:
    """Wait for Elasticsearch to become available."""
    print("Waiting for Elasticsearch to be ready...")
    for attempt in range(max_retries):
        try:
            if es.ping():
                print("✓ Elasticsearch is ready")
                return True
        except Exception:
            pass
        print(f"  Attempt {attempt + 1}/{max_retries} - Elasticsearch not ready, retrying...")
        time.sleep(2)
    return False


def run_pipeline() -> None:
    """Main pipeline execution loop."""
    print("=" * 60)
    print("  LogStream Observability Pipeline")
    print("  High-Throughput Log Ingestion Demo")
    print("=" * 60)

    # Initialize Elasticsearch client
    es = Elasticsearch(ES_HOST)

    # Wait for ES to be ready
    if not wait_for_elasticsearch(es):
        print("✗ Failed to connect to Elasticsearch. Exiting.")
        return

    # Create index with mappings
    create_es_index(es)

    print(f"\nStarting infinite ingestion loop (batch size: {BATCH_SIZE})...")
    print("Press Ctrl+C to stop\n")

    batch_num = 0
    total_ingested = 0

    try:
        while True:
            batch_num += 1
            start_time = time.time()

            # GENERATE: Create synthetic log batch
            raw_df = generate_log_batch(BATCH_SIZE)

            # TRANSFORM: Process with Polars
            transformed_df = transform_batch(raw_df)

            # LOAD: Bulk insert to Elasticsearch
            success, errors = load_to_elasticsearch(es, transformed_df)
            total_ingested += success

            duration = time.time() - start_time

            # OBSERVE: Print summary metrics
            print_batch_summary(batch_num, transformed_df, success, errors, duration)

            # Throttle to avoid overwhelming the system
            time.sleep(SLEEP_INTERVAL)

    except KeyboardInterrupt:
        print(f"\n\n{'=' * 60}")
        print(f"  Pipeline stopped by user")
        print(f"  Total batches processed: {batch_num}")
        print(f"  Total logs ingested: {total_ingested:,}")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    run_pipeline()
