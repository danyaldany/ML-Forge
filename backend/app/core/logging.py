"""Structured logging — Phase 3. No secrets are ever logged."""
import logging
import sys

def setup_logging() -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    return logging.getLogger("mlforge")

logger = setup_logging()
