"""Downloads the evaluation corpus listed in eval/corpus_manifest.csv and verifies every file.

Run from the repo root:
    uv run python scripts/fetch_corpus.py                       # uses ~/RAGOps-corpus
    uv run python scripts/fetch_corpus.py --corpus-dir SOME/DIR

Existing files are only verified, never overwritten. A file whose SHA-256 fingerprint doesn't
match the manifest is reported and left alone for you to inspect. Exits with status 1 if any
file is missing, changed or fails to download.
"""

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from ragops.evaluation.corpus import CorpusEntry, load_manifest
from ragops.ingestion.validation import file_sha256

DEFAULT_MANIFEST = Path("eval/corpus_manifest.csv")
DEFAULT_CORPUS_DIR = Path.home() / "RAGOps-corpus"
# Same limit as RAGOPS_MAX_UPLOAD_MB's default: a bigger file could never be ingested anyway.
MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (compatible; ragops-corpus-fetch)"


# Downloads a URL into a file, refusing redirects away from HTTPS and oversized responses.
def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        if not response.geturl().startswith("https://"):
            raise ValueError(f"redirected away from HTTPS to {response.geturl()}")
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB")
    destination.write_bytes(data)


# Makes sure one manifest entry is present and unchanged; returns a short status for the report.
def fetch_and_verify(entry: CorpusEntry, corpus_dir: Path) -> tuple[bool, str]:
    target = corpus_dir / entry.file
    if target.exists():
        if file_sha256(target) == entry.sha256:
            return True, "ok"
        return False, "CHANGED: fingerprint differs from the manifest (file left untouched)"

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        download(str(entry.url), partial)
    except Exception as error:  # report and continue with the next file
        partial.unlink(missing_ok=True)
        return False, f"FAILED to download: {type(error).__name__}: {error}"

    if file_sha256(partial) != entry.sha256:
        partial.unlink()
        return False, "FAILED: downloaded file doesn't match the manifest (the source changed)"
    os.replace(partial, target)
    return True, "downloaded and verified"


# Checks every manifest entry, prints one line per file and a summary.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    arguments = parser.parse_args()

    entries = load_manifest(arguments.manifest)
    failures = 0
    for entry in entries:
        passed, status = fetch_and_verify(entry, arguments.corpus_dir)
        if not passed:
            failures += 1
        print(f"  {entry.file:<62} {status}")

    print(f"\n{len(entries) - failures} of {len(entries)} files present and verified")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
