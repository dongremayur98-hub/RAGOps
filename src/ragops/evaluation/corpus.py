"""The evaluation corpus manifest: which public PDFs make up the corpus and how to verify them.

The PDFs live outside git (for example in ~/RAGOps-corpus/). eval/corpus_manifest.csv records,
for each one, where it came from and its SHA-256 fingerprint, so anyone can rebuild the exact
same corpus and prove it is unchanged.
"""

import csv
import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl, field_validator, model_validator

Department = Literal["hr", "legal", "finance"]


class CorpusEntry(BaseModel):
    """One PDF in the corpus, as listed in the manifest."""

    # Path relative to the corpus folder, always inside the department's folder: "hr/x.pdf".
    file: str = Field(min_length=1)
    department: Department
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    url: HttpUrl
    license: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pages: int = Field(gt=0)
    tags: list[str]
    notes: str = ""

    # Plain HTTP downloads could be tampered with on the way, so only HTTPS is allowed.
    @field_validator("url")
    @classmethod
    def check_url_is_https(cls, url: HttpUrl) -> HttpUrl:
        if url.scheme != "https":
            raise ValueError("corpus URLs must use https")
        return url

    # Keeps the folder layout predictable: the department decides the folder.
    @model_validator(mode="after")
    def check_file_is_in_its_department_folder(self):
        if not self.file.startswith(f"{self.department}/"):
            raise ValueError(f"file '{self.file}' must be inside the '{self.department}/' folder")
        return self


# Reads the manifest CSV into checked entries. Tags are one semicolon-separated column.
def load_manifest(path: Path) -> list[CorpusEntry]:
    entries = []
    seen_files = set()
    with open(path, newline="", encoding="utf-8") as manifest_file:
        for row in csv.DictReader(manifest_file):
            tags = []
            for tag in row["tags"].split(";"):
                if tag.strip():
                    tags.append(tag.strip())
            row["tags"] = tags
            entry = CorpusEntry(**row)
            if entry.file in seen_files:
                raise ValueError(f"'{entry.file}' is listed more than once in {path}")
            seen_files.add(entry.file)
            entries.append(entry)
    return entries


# Computes a file's SHA-256 fingerprint, reading in blocks so large PDFs don't fill memory.
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as opened_file:
        for block in iter(lambda: opened_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
