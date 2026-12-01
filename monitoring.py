"""
================================================================================
Intelligent Legal Document Answering - Monitoring & Observability Module
DevOps Component: Application Monitoring, Metrics Tracking & Error Logging
================================================================================
"""

import os
import time
import logging
from logging.handlers import RotatingFileHandler
from datetime import datetime
from typing import Dict, Any, List
from config import config

# Ensure log directory exists
os.makedirs(config.LOG_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. Centralized Logging Setup
# -----------------------------------------------------------------------------
def setup_logger(name: str = "LegalRAG") -> logging.Logger:
    """Configures structured rotating file logger and console stream logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    log_level = getattr(logging, config.LOG_LEVEL, logging.INFO)
    logger.setLevel(log_level)

    # Formatter: timestamp, level, logger name, message
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Rotating file handler (Max 5MB per file, 3 backups)
    file_handler = RotatingFileHandler(
        config.LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)
    logger.addHandler(file_handler)

    # Console stream handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    logger.addHandler(console_handler)

    logger.propagate = False
    return logger

logger = setup_logger()

# -----------------------------------------------------------------------------
# 2. Performance Metrics & Diagnostics
# -----------------------------------------------------------------------------
class MetricsTracker:
    """Tracks latency metrics and operational counters for RAG pipeline observability."""

    def __init__(self):
        self.start_time = datetime.now()
        self.total_queries: int = 0
        self.successful_queries: int = 0
        self.failed_queries: int = 0
        self.total_documents_processed: int = 0
        self.total_chunks_indexed: int = 0
        self.latencies: Dict[str, List[float]] = {
            "pdf_extraction": [],
            "embedding_indexing": [],
            "vector_search": [],
            "llm_inference": [],
        }

    def record_latency(self, metric_name: str, duration_sec: float):
        if metric_name not in self.latencies:
            self.latencies[metric_name] = []
        self.latencies[metric_name].append(round(duration_sec, 3))
        # Keep recent 50 samples
        if len(self.latencies[metric_name]) > 50:
            self.latencies[metric_name].pop(0)

    def get_avg_latency(self, metric_name: str) -> float:
        times = self.latencies.get(metric_name, [])
        if not times:
            return 0.0
        return round(sum(times) / len(times), 3)

    def get_summary(self) -> Dict[str, Any]:
        uptime_sec = int((datetime.now() - self.start_time).total_seconds())
        hours, remainder = divmod(uptime_sec, 3600)
        minutes, seconds = divmod(remainder, 60)
        uptime_str = f"{hours}h {minutes}m {seconds}s"

        return {
            "uptime": uptime_str,
            "total_queries": self.total_queries,
            "successful_queries": self.successful_queries,
            "failed_queries": self.failed_queries,
            "total_documents_processed": self.total_documents_processed,
            "total_chunks_indexed": self.total_chunks_indexed,
            "avg_pdf_extraction_sec": self.get_avg_latency("pdf_extraction"),
            "avg_vector_search_sec": self.get_avg_latency("vector_search"),
            "avg_llm_inference_sec": self.get_avg_latency("llm_inference"),
        }

metrics = MetricsTracker()

class Timer:
    """Context manager for timing execution and recording metrics."""
    def __init__(self, metric_name: str):
        self.metric_name = metric_name
        self.start_time = 0.0
        self.duration = 0.0

    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.duration = time.time() - self.start_time
        metrics.record_latency(self.metric_name, self.duration)
        if exc_type is None:
            logger.debug(f"{self.metric_name} completed in {self.duration:.3f}s")
        else:
            logger.error(f"{self.metric_name} failed after {self.duration:.3f}s: {exc_val}")


# -----------------------------------------------------------------------------
# 3. Health Diagnostics & Log Viewer Helpers
# -----------------------------------------------------------------------------
def get_health_status(chroma_client=None, embedding_model=None) -> Dict[str, Any]:
    """Generates an operational health-check report."""
    chroma_ok = chroma_client is not None
    model_ok = embedding_model is not None
    overall_status = "HEALTHY" if (chroma_ok and model_ok) else "DEGRADED"

    return {
        "status": overall_status,
        "timestamp": datetime.now().isoformat(),
        "vector_database": "CONNECTED" if chroma_ok else "DISCONNECTED",
        "embedding_model": "LOADED" if model_ok else "UNLOADED",
        "api_key_configured": config.has_valid_api_key,
        "metrics": metrics.get_summary()
    }

def read_recent_logs(lines: int = 50) -> List[str]:
    """Reads the tail of app.log for display in the monitoring UI."""
    if not os.path.exists(config.LOG_FILE):
        return ["No logs recorded yet."]
    try:
        with open(config.LOG_FILE, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
            return all_lines[-lines:] if len(all_lines) > lines else all_lines
    except Exception as e:
        return [f"Failed to read logs: {str(e)}"]
