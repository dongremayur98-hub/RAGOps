# RAGOps image: the API and the worker share it; the command picks one. The Streamlit page is
# not in it (see ADR-0020, update): run the page from a checkout, pointed at the API.
#   docker run -p 127.0.0.1:8000:8000 --env-file .env -v ragops-data:/app/data ragops
# Publish the port on 127.0.0.1 only: the API serves plain HTTP until TLS exists (M8.4).
# The base image is pinned by digest (the python:3.12-slim tag on 2026-12-16), like CI's actions.

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS build
# The same uv series as pyproject.toml's required-version. uv lives in this stage only.
RUN pip install --no-cache-dir "uv==0.12.7"
# Copy, not hard-link: NLTK refuses data files with more than one link.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Dependencies first, so editing code does not reinstall them.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --no-dev --no-group ui --no-install-project
COPY README.md ./
COPY src ./src
COPY alembic.ini ./
RUN uv sync --locked --no-dev --no-group ui

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
# A user with no shell and no login; it owns only /app/data.
RUN useradd --system --uid 10001 --home-dir /app --shell /usr/sbin/nologin ragops \
    && mkdir -p /app/data && chown ragops /app/data
WORKDIR /app
COPY --from=build /app /app
# The one-machine launcher for platforms with one disk per machine (ADR-0031).
COPY scripts/run_api_and_worker.sh /app/scripts/run_api_and_worker.sh
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    RAGOPS_API_HOST=0.0.0.0
USER ragops
VOLUME /app/data
EXPOSE 8000
# Liveness only: /health answers while the process is up (python is already in the image).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["python", "-m", "ragops.api"]
