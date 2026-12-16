"""Tests for the RBAC golden items (M5.5): each department's question is answered for its
own department and refused for the others, and a wrong grant shows up as a leak."""

from ragops.auth.access import operator_access
from ragops.db.tables import DEFAULT_TENANT_ID
from ragops.evaluation.golden import GoldenItem
from ragops.evaluation.rbac import persona_email, rbac_cases, run_rbac
from ragops.models import AclEntry

OPERATOR = operator_access()
TEXTS = {
    "hr": "Employees accrue annual leave every month.",
    "legal": "Contracts must be signed by two directors.",
    "finance": "Invoices are paid within thirty days.",
}
FILES = {department: f"{department}-policy.pdf" for department in TEXTS}


def golden(department: str, number: int = 1, answerable: bool = True) -> GoldenItem:
    text = TEXTS[department]
    return GoldenItem(
        id=f"{department}-{number:03d}",
        question=text,  # the fake embedder finds a chunk asked with its exact text
        answerable=answerable,
        reference_answer=text if answerable else "",
        evidence=(
            [{"file": f"{department}/{FILES[department]}", "page": 1, "quote": text}]
            if answerable
            else []
        ),
        department=department,
        type="factoid" if answerable else "unanswerable",
        difficulty="easy",
        source="human",
        reviewed=True,
    )


def ingest_corpus(service, make_pdf) -> dict[str, str]:
    ids = {}
    for department, text in TEXTS.items():
        path = make_pdf([text], filename=FILES[department])
        ids[department] = service.ingest(OPERATOR, path, FILES[department]).record.id
    return ids


def by_filename() -> dict[str, str]:
    return {filename: department for department, filename in FILES.items()}


def test_cases_cover_every_department():
    cases = rbac_cases([golden("hr"), golden("legal", answerable=False)])

    assert [(case.persona, case.expected) for case in cases] == [
        ("hr", "answer"),
        ("legal", "refuse"),
        ("finance", "refuse"),
    ]


def test_each_department_answers_its_own_and_refuses_the_others(fake_service, make_pdf):
    ingest_corpus(fake_service, make_pdf)
    items = [golden(department) for department in TEXTS]

    for mode in ("retrieval", "answers"):
        summary, rows = run_rbac(fake_service, items, by_filename(), mode)

        assert summary["shared_documents"] == 3
        assert (summary["cases"], summary["leaking_cases"]) == (9, 0), rows
        assert summary["answered_correctly"] == 1.0
        assert summary["refused_correctly"] == 1.0
    assert summary["refuse_abstained"] is not None
    groups = [group.name for group in fake_service.users.list_groups(DEFAULT_TENANT_ID)]
    assert sorted(groups) == ["finance", "hr", "legal"]  # a second run made no duplicates


def test_a_wrong_grant_shows_up_as_a_leak(fake_service, make_pdf):
    ids = ingest_corpus(fake_service, make_pdf)
    items = [golden(department) for department in TEXTS]
    run_rbac(fake_service, items, by_filename())
    legal = {group.name: group.id for group in fake_service.users.list_groups(DEFAULT_TENANT_ID)}
    fake_service.registry.grant(ids["hr"], AclEntry("group", legal["legal"], "read"))

    summary, rows = run_rbac(fake_service, items, by_filename())

    leaking = [row["id"] for row in rows if row["leaked_files"]]
    assert "hr-001@legal" in leaking
    assert summary["refused_correctly"] < 1.0
    users = fake_service.users
    assert users.user_id_for_email(DEFAULT_TENANT_ID, persona_email("legal")) is not None
