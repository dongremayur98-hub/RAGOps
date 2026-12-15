"""Runs the API on this machine only:

    uv run python -m ragops.api

There is no login until Phase 5, and the API spends the owner's Gemini quota and accepts
uploads, so it listens on localhost only (like the Streamlit page). The interactive API
documentation is at http://127.0.0.1:8000/docs.
"""

import uvicorn

from ragops.api.app import app_from_environment
from ragops.logging_setup import configure_logging

# Local only until Phase 5 adds authentication; a test checks this stays so.
API_HOST = "127.0.0.1"
API_PORT = 8000


def main() -> None:
    configure_logging()
    uvicorn.run(app_from_environment(), host=API_HOST, port=API_PORT, log_config=None)


if __name__ == "__main__":
    main()
