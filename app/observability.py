import os
import json
import logging

from datetime import datetime, timezone
from pathlib import Path


logger = logging.getLogger("rag.observability")

logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:

    handler = logging.StreamHandler()

    handler.setFormatter(
        logging.Formatter("%(message)s")
    )

    logger.addHandler(handler)


def configure_logging():

    log_file = os.getenv("RAG_LOG_FILE")

    if not log_file:
        return

    path = Path(log_file).resolve()

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    for handler in logger.handlers:

        if (
            isinstance(handler, logging.FileHandler)
            and handler.baseFilename == str(path)
        ):
            return

    file_handler = logging.FileHandler(
        path,
        encoding="utf-8"
    )

    file_handler.setFormatter(
        logging.Formatter("%(message)s")
    )

    logger.addHandler(file_handler)


def log_event(event, **fields):

    payload = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),

        "event": event,

        "environment": os.getenv(
            "APP_ENV", "development"
        ),

        "version": os.getenv(
            "APP_VERSION", "0.4.0"
        ),

        **fields
    }

    logger.info(json.dumps(payload))

def create_openai_client(timeout=25):

    from openai import OpenAI

    client = OpenAI(
        timeout=timeout,
        max_retries=1
    )

    if os.getenv(
        "LANGSMITH_TRACING", "false"
    ).lower() == "true":

        from langsmith.wrappers import wrap_openai

        client = wrap_openai(client)

    return client

def record_usage(response, operation, model):

    usage = getattr(response, "usage", None)

    if usage is None:
        return

    tokens = {}

    for name in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens"
    ):

        value = getattr(usage, name, None)

        if type(value) is int:

            tokens[name] = value

    if not tokens:
        return

    log_event(
        "model_usage",
        operation=operation,
        model=model,
        **tokens
    )