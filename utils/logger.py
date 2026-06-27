"""Centralized logging configuration."""

import logging
import sys


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create (or fetch) a named logger with a consistent format.

    Safe to call multiple times for the same name; handlers are only
    attached once to avoid duplicate log lines.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    logger.setLevel(level.upper())

    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    return logger
