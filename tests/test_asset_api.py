"""Tests for M6.4: tables and figures behind citations, over the API and on the page.

A table PDF is ingested with extract_tables on, so the document has a table asset with a
picture and a table chunk; the fake model cites every source it gets."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragops.api.app import create_app
from ragops.api_client import ApiError, RagOpsClient
from ragops.generation.answer import ModelAnswer, ModelSentence

APP_PATH = str(Path(__file__).parent.parent / "app" / "streamlit_app.py")
HEADER = ["Years of service", "Days of leave"]
ROWS = [["Less than 3", "13 days"], ["3 to 15", "20 days"], ["More than 15", "26 days"]]


@pytest.fixture
def tables_service(fake_service, fake_llm):
    fake_service.settings = fake_service.settings.model_copy(
        update={"extract_tables": True, "min_similarity_to_answer": 0.0}
    )
    # The page's text chunk and the table chunk are both retrieved; cite both, whatever
    # order the fake embedder puts them in.
    fake_llm.answer = ModelAnswer(
        answer_found=True,
        sentences=[ModelSentence(text="New staff get 13 days.", source_ids=["S1", "S2"])],
    )
    return fake_service


# Uploads the table PDF as the given client, runs its job and returns the document id.
def upload_table_pdf(client, service, make_table_pdf):
    path = make_table_pdf(HEADER, ROWS)
    with path.open("rb") as file:
        response = client.post("/documents", files={"file": ("leave.pdf", file, "application/pdf")})
    assert response.status_code == 202
    service.run_next_job("worker-test")
    return response.json()["document"]["id"]


def test_a_cited_table_names_its_kind_and_asset(tables_service, auth_headers, make_table_pdf):
    client = TestClient(create_app(tables_service), headers=auth_headers("admin"))
    upload_table_pdf(client, tables_service, make_table_pdf)

    body = client.post("/chat", json={"question": "How much leave do new staff get?"}).json()

    kinds = {source["source_id"]: source["kind"] for source in body["sources"]}
    assert sorted(kinds.values()) == ["table", "text"]
    [table_source] = [source for source in body["sources"] if source["kind"] == "table"]
    assert table_source["asset_id"] is not None
    cited = {citation["source_id"]: citation["asset_id"] for citation in body["citations"]}
    assert cited[table_source["source_id"]] == table_source["asset_id"]
    [text_source] = [source for source in body["sources"] if source["kind"] == "text"]
    assert cited[text_source["source_id"]] is None


# Every table or figure citation resolves to a page and an asset with a picture.
def test_assets_are_listed_and_their_pictures_served(tables_service, auth_headers, make_table_pdf):
    client = TestClient(create_app(tables_service), headers=auth_headers("admin"))
    document_id = upload_table_pdf(client, tables_service, make_table_pdf)

    [asset] = client.get(f"/documents/{document_id}/assets").json()
    image = client.get(f"/assets/{asset['id']}/image")

    assert (asset["kind"], asset["page_number"], asset["has_image"]) == ("table", 1, True)
    assert asset["extracted_markdown"].startswith("| Years of service | Days of leave |")
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.headers["x-content-type-options"] == "nosniff"
    assert image.content.startswith(b"\x89PNG")


# Someone who may not read the document gets the same 404 for its assets and pictures as
# for an asset that doesn't exist.
def test_assets_of_an_unreadable_document_do_not_exist(
    tables_service, auth_headers, make_table_pdf, make_user
):
    app = create_app(tables_service)
    owner = TestClient(app, headers=auth_headers(user=make_user("editor")))
    stranger = TestClient(app, headers=auth_headers(user=make_user("viewer")))
    document_id = upload_table_pdf(owner, tables_service, make_table_pdf)
    [asset] = owner.get(f"/documents/{document_id}/assets").json()

    assert stranger.get(f"/documents/{document_id}/assets").status_code == 404
    refused = stranger.get(f"/assets/{asset['id']}/image")
    missing = stranger.get("/assets/no-such-asset/image")
    assert refused.status_code == missing.status_code == 404
    assert refused.json()["error"]["message"] == missing.json()["error"]["message"]


# The page labels the table citation and shows its picture as printed.
def test_the_page_shows_a_thumbnail_of_a_cited_table(tables_service, auth_headers, make_table_pdf):
    from streamlit.testing.v1 import AppTest

    http = TestClient(create_app(tables_service), headers=auth_headers("admin"))
    upload_table_pdf(http, tables_service, make_table_pdf)
    app_test = AppTest.from_file(APP_PATH, default_timeout=30)
    app_test.session_state["client"] = RagOpsClient(http_client=http)
    app_test.run()

    app_test.chat_input[0].set_value("How much leave do new staff get?").run()

    assert not app_test.exception
    texts = [element.value for element in app_test.text]
    assert any(text.startswith("S") and text.endswith("leave.pdf, page 1, table") for text in texts)
    assert any(text.endswith("as printed:") for text in texts)
    assert len(app_test.get("image")) == 1


def test_the_client_reads_assets_and_raises_for_a_missing_picture(
    tables_service, auth_headers, make_table_pdf
):
    http = TestClient(create_app(tables_service), headers=auth_headers("admin"))
    document_id = upload_table_pdf(http, tables_service, make_table_pdf)
    client = RagOpsClient(http_client=http)

    [asset] = client.list_assets(document_id)

    assert client.asset_image(asset.id).startswith(b"\x89PNG")
    with pytest.raises(ApiError) as raised:
        client.asset_image("no-such-asset")
    assert raised.value.status == 404
