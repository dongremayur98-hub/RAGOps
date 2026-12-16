"""Runs the API on this machine only:

    uv run python -m ragops.api

Every route but the probes needs a login (M5.2), but the API spends the owner's Gemini quota
and serves plain HTTP, so it listens on localhost only (like the Streamlit page) until it is
behind TLS (M8.4). The one exception is the Docker image, which sets RAGOPS_API_HOST=0.0.0.0
because a container's own localhost is unreachable from outside; run it with
"-p 127.0.0.1:8000:8000". The interactive API documentation is at http://127.0.0.1:8000/docs.
"""

import uvicorn

from ragops.api.app import app_from_environment
from ragops.config import Settings
from ragops.logging_setup import configure_logging

API_PORT = 8000


def main() -> None:
    configure_logging()
    uvicorn.run(app_from_environment(), host=Settings().api_host, port=API_PORT, log_config=None)


if __name__ == "__main__":
    main()
