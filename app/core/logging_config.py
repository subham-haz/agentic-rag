"""
Structured Logging Configuration
==================================

Sets up a consistent logging format across the entire application so that
every log message looks the same regardless of which module produced it.

Log format example:
    2024-01-15 10:30:45 | INFO     | app.rag.retriever | Retrieved v=5 b=5 fused=7 -> 3

Why structured logging matters:
    - Makes logs searchable and parseable in production (e.g., in Datadog, CloudWatch)
    - Consistent format helps quickly identify WHEN, WHAT LEVEL, WHERE, and WHAT happened
    - Silencing noisy third-party loggers keeps the output focused on our application

Usage:
    # At application startup (call once):
    from app.core.logging_config import configure_logging
    configure_logging()

    # In any module:
    from app.core.logging_config import get_logger
    logger = get_logger(__name__)
    logger.info("Something happened: %s", detail)
"""

import logging
import sys

from app.core.config import get_settings


def configure_logging() -> None:
    """
    Initialize the root logger with a standardized format and appropriate log level.

    This function should be called ONCE at application startup (in the FastAPI lifespan
    or at the beginning of a script). It:
        1. Creates a StreamHandler that outputs to stdout (standard output)
        2. Sets a consistent format: timestamp | level | module | message
        3. Clears any existing handlers to avoid duplicate log lines
        4. Silences noisy third-party libraries that flood logs with HTTP details
    """
    settings = get_settings()

    # Create a handler that writes log messages to stdout (console)
    handler = logging.StreamHandler(sys.stdout)

    # Define the log message format:
    #   %(asctime)s   -> Timestamp (e.g., "2024-01-15 10:30:45")
    #   %(levelname)-8s -> Log level, left-padded to 8 chars (e.g., "INFO    ")
    #   %(name)s      -> Logger name, typically the module path (e.g., "app.rag.retriever")
    #   %(message)s   -> The actual log message
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handler.setFormatter(logging.Formatter(fmt))

    # Configure the root logger (all loggers in the app inherit from this)
    root = logging.getLogger()
    root.handlers.clear()           # Remove any previously attached handlers
    root.addHandler(handler)        # Attach our formatted handler
    root.setLevel(settings.log_level.upper())  # Set level from config (e.g., "INFO")

    # Silence noisy third-party loggers that produce excessive HTTP/connection logs
    # These would otherwise flood the console with every API call detail
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get a named logger instance for a specific module.

    Args:
        name: The name for the logger, typically passed as __name__ so it
              automatically reflects the module's full path (e.g., "app.rag.retriever").

    Returns:
        logging.Logger: A logger instance that inherits the root logger's configuration.

    Example:
        logger = get_logger(__name__)
        logger.info("Processing query: %s", query)
    """
    return logging.getLogger(name)
