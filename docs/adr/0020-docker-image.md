# 0020. One Docker image, built and smoke-tested in CI, with the API listening on 0.0.0.0 inside it

- **Status:** Accepted
- **Date:** 2026-12-16
- **Builds on:** [ADR-0010](0010-modular-monolith.md) (one package), [ADR-0014](0014-authorization-prefilter-and-row-level-security.md)

## Context
M8.1 ships the app as a container. The owner's machine has no Docker Desktop, so the image is built and tested in GitHub Actions. Until now the API listened on `127.0.0.1` only (a test enforced it), because it serves plain HTTP and spends the owner's Gemini quota. Inside a container, `127.0.0.1` is the container's own loopback: a published port cannot reach it, so the process must listen on `0.0.0.0` there.

## Decision
- **One image** for the API, the worker and Streamlit; the command picks which (`python -m ragops.api` is the default). A modular monolith ships as one artifact.
- **Two stages on `python:3.12-slim`, pinned by digest**: uv (pinned to the series `pyproject.toml` requires) installs `uv sync --locked --no-dev` in the first stage; only `/app` is copied to the second. A non-root system user (uid 10001, no shell) owns only `/app/data`, which is a volume.
- **`RAGOPS_API_HOST`** is a new setting. Its default stays `127.0.0.1`, so every local run is unchanged, and the Dockerfile sets `0.0.0.0`. The rule becomes: *the container listens on all of its interfaces; the host publishes the port on `127.0.0.1` only* (`-p 127.0.0.1:8000:8000`) until TLS is in front (M8.4).
- **`.dockerignore`** keeps `.env`, `data/`, evaluation runs, tests and docs out of the image, so no secret or document text is baked in.
- **CI job `docker-smoke`**: builds the image, starts it with throwaway values, waits for `GET /health`, and checks that the process is not root and that no `.env` or data is in the image. Nothing is pushed: there is no registry or platform until M8.4.

## Alternatives considered
- **Keep binding `127.0.0.1` and put a proxy in the image**: one more process and a config file to avoid one setting.
- **Hard-code `0.0.0.0`**: breaks the localhost-only rule for every local run. The setting keeps the safe default.
- **Separate images per process**: three builds and three tags to keep in step, for no isolation benefit while the code is one package.
- **uv's own image**: pinned by a tag or digest I could not fetch here; `pip install uv==...` in a throwaway stage gives the same pin.

## Consequences
- Anyone who runs the image without `-p 127.0.0.1:...` exposes plain HTTP to their network. The Dockerfile and docs say so; the logins (M5.2) are the remaining protection.
- The image was first built in CI, not locally; a failed build shows up there.
- Streamlit in the container needs `STREAMLIT_SERVER_ADDRESS=0.0.0.0` for the same reason; not wired until the deployment (M8.4).

## Revisit when
M8.4 chooses a platform with TLS in front: the API can then bind `0.0.0.0` in production on purpose, and the registry push, image scanning and a smaller base image can be added.

## Update: the image no longer carries Streamlit (repo audit, finding 6)
The image was built with `uv sync --no-dev`, which installed Streamlit and, through it, pandas, pyarrow and pydeck (about 200 MB the API never imports), and copied `app/`. Streamlit now sits in the `ui` dependency group (`pyproject.toml`); `default-groups` keeps it in a plain `uv sync` for developers and CI, and the Dockerfile uses `--no-group ui` and no longer copies `app/` or `.streamlit/`. So "one image for the API, the worker and Streamlit" becomes one image for the API and the worker; the page runs from a checkout and needs only `RAGOPS_API_URL`. Chroma stays in the image: it is the default vector store, and the smoke test and the single-container setup need it. Dropping it would need a PostgreSQL service in the smoke test. `tests/test_image_dependencies.py` guards the split.
