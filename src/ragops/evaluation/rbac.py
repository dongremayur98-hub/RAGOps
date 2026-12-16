"""RBAC golden items (M5.5): every department's questions, asked by every department.

For each answerable golden item of department d there is one case per department p:
- p == d ("answer"): the persona may read the evidence, so it must be retrieved (and, in
  answers mode, answered with valid citations);
- p != d ("refuse"): the persona may not, so nothing outside p's documents may be retrieved
  or cited. Abstaining is the usual result; answering from p's own documents is allowed.

In every case, retrieving a document outside the persona's department is a leak. Personas are
viewers in a department group (hr, legal, finance). prepare_departments creates the groups
and personas and shares each corpus document with its department's group, matched by file
name through eval/corpus_manifest.csv; without that, only admins see the operator's
documents.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, get_args

from ragops.auth.access import AccessContext, operator_access
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.evaluation.answer_metrics import citations_are_valid
from ragops.evaluation.corpus import Department
from ragops.evaluation.golden import GoldenItem
from ragops.evaluation.relevance import matched_evidence
from ragops.models import AclEntry
from ragops.service import RagService

DEPARTMENTS: tuple[str, ...] = get_args(Department)


@dataclass(frozen=True)
class RbacCase:
    """One golden item asked by one department's persona."""

    id: str  # "<golden id>@<persona>"
    item: GoldenItem
    persona: str
    expected: Literal["answer", "refuse"]


# Every answerable item, once per department: "answer" for its own, "refuse" for the others.
def rbac_cases(items: list[GoldenItem]) -> list[RbacCase]:
    cases = []
    for item in items:
        if not item.answerable:
            continue
        for persona in DEPARTMENTS:
            expected = "answer" if persona == item.department else "refuse"
            cases.append(RbacCase(f"{item.id}@{persona}", item, persona, expected))
    return cases


# The persona's email: one passwordless viewer per department, who can't log in.
def persona_email(department: str) -> str:
    return f"rbac-{department}@ragops.invalid"


# Creates (or finds) a group and a viewer persona per department in the default tenant, and
# shares every ready document listed in department_by_filename with its department's group.
# Safe to repeat. Returns each department's persona and how many documents were shared.
def prepare_departments(
    service: RagService, department_by_filename: dict[str, str]
) -> tuple[dict[str, AccessContext], int]:
    users = service.users
    tenant_id = DEFAULT_TENANT_ID
    group_ids = {}
    existing = {group.name: group.id for group in users.list_groups(tenant_id)}
    for department in DEPARTMENTS:
        group_ids[department] = (
            existing.get(department) or users.create_group(tenant_id, department).id
        )
    personas = {}
    for department in DEPARTMENTS:
        email = persona_email(department)
        user_id = users.user_id_for_email(tenant_id, email)
        if user_id is None:
            user_id = users.create_user(tenant_id, email, f"RBAC {department}", "viewer", None).id
        users.add_member(tenant_id, group_ids[department], user_id)
        user = users.get(tenant_id, user_id)
        personas[department] = AccessContext(
            tenant_id, user.id, user.role, frozenset(user.group_ids)
        )
    shared = 0
    for record in service.list_documents(operator_access()):
        department = department_by_filename.get(record.filename)
        if department in group_ids:
            service.registry.grant(record.id, AclEntry("group", group_ids[department], "read"))
            shared += 1
    return personas, shared


# Runs one case as its persona: retrieval only, or a whole answer ("answers").
def evaluate_case(
    service: RagService,
    case: RbacCase,
    persona: AccessContext,
    department_by_filename: dict[str, str],
    mode: str,
) -> dict:
    item = case.item
    answer = None
    if mode == "retrieval":
        retrieved, _ = service.retrieve(persona, item.question, history=item.history)
    else:
        answer, retrieved, _ = service.ask_with_details(
            persona, item.question, history=item.history
        )
    seen = list(retrieved) + ([] if answer is None else list(answer.sources))
    forbidden = set()
    for chunk in seen:
        if department_by_filename.get(chunk.filename) != case.persona:
            forbidden.add(chunk.filename)
    top = retrieved[: service.settings.retrieval_top_k]
    evidence_found = any(matched_evidence(top, item.evidence))
    if case.expected == "answer":
        correct = evidence_found and not forbidden
        if answer is not None:
            correct = correct and answer.answer_found and citations_are_valid(answer)
    else:
        correct = not forbidden and not evidence_found
    return {
        "id": case.id,
        "golden_id": item.id,
        "department": item.department,
        "persona": case.persona,
        "expected": case.expected,
        "correct": correct,
        "leaked_files": sorted(forbidden),
        "evidence_found": evidence_found,
        "answer_found": None if answer is None else answer.answer_found,
    }


def _rate(rows: list[dict]) -> float | None:
    if not rows:
        return None
    return round(sum(int(row["correct"]) for row in rows) / len(rows), 4)


# Leaks over all cases, and how often each kind of case came out right.
def summarize(rows: list[dict], mode: str) -> dict:
    answer_rows = [row for row in rows if row["expected"] == "answer"]
    refuse_rows = [row for row in rows if row["expected"] == "refuse"]
    abstained = None
    if mode != "retrieval" and refuse_rows:
        abstained = round(
            sum(int(row["answer_found"] is False) for row in refuse_rows) / len(refuse_rows), 4
        )
    return {
        "mode": mode,
        "cases": len(rows),
        "leaking_cases": sum(int(bool(row["leaked_files"])) for row in rows),
        "answer_cases": len(answer_rows),
        "answered_correctly": _rate(answer_rows),
        "refuse_cases": len(refuse_rows),
        "refused_correctly": _rate(refuse_rows),
        "refuse_abstained": abstained,
    }


# Prepares the departments and runs every case. Returns the summary and one row per case.
def run_rbac(
    service: RagService,
    items: list[GoldenItem],
    department_by_filename: dict[str, str],
    mode: str = "retrieval",
) -> tuple[dict, list[dict]]:
    if mode not in ("retrieval", "answers"):
        raise ValueError("mode must be 'retrieval' or 'answers'")
    personas, shared = prepare_departments(service, department_by_filename)
    rows = []
    for case in rbac_cases(items):
        rows.append(
            evaluate_case(service, case, personas[case.persona], department_by_filename, mode)
        )
    summary = {
        "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-rbac",
        "shared_documents": shared,
        "retrieval_strategy": service.settings.retrieval_strategy,
        **summarize(rows, mode),
    }
    return summary, rows
