#!/usr/bin/env bash
# Starts a built RAGOps image with throwaway secrets and checks it is fit to ship:
# /health answers, the process is not root, and no .env or data is baked in.
#
#   docker build --tag ragops:ci . && scripts/docker_smoke.sh ragops:ci
#
# Used by the docker-smoke job in ci.yml and by image.yml, so both check the same things. It
# publishes the port on 127.0.0.1 only (ADR-0020) and removes its container on exit.
set -euo pipefail

image="${1:?usage: scripts/docker_smoke.sh <image>}"
name="ragops-smoke-$$"
trap 'docker rm --force "$name" >/dev/null 2>&1 || true' EXIT

# Throwaway values that live only in this run; the API refuses to start without a 32-character
# signing secret, and the Gemini key is never used by /health.
docker run --detach --name "$name" \
  --publish 127.0.0.1:8000:8000 \
  --env RAGOPS_GEMINI_API_KEY=smoke-dummy-key \
  --env RAGOPS_JWT_SECRET=smoke-only-signing-secret-0123456789abcdef \
  "$image" >/dev/null

healthy=""
for attempt in $(seq 1 30); do
  if curl --silent --fail http://127.0.0.1:8000/health; then
    healthy=yes
    break
  fi
  sleep 2
done
if [ -z "$healthy" ]; then
  docker logs "$name"
  echo "the container never became healthy" >&2
  exit 1
fi

user_id="$(docker exec "$name" id -u)"
echo "container user id: ${user_id}"
test "${user_id}" != "0"
# No secrets or document data baked in.
docker run --rm --entrypoint python "$image" -c \
  "import os; assert not os.path.exists('/app/.env'); assert not os.listdir('/app/data')"
# The migrations ship in the image, so the runbook's "alembic upgrade head" works there. The
# newest revision is printed, e.g. "0008 (head)"; no database is needed to list it.
docker run --rm --entrypoint alembic "$image" heads
docker image inspect "$image" --format '{{.Size}} bytes'
