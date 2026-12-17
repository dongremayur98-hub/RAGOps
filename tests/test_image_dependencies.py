"""The API image must not carry the web page's packages (finding 6 of the repo audit)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


# Streamlit drags in pandas, pyarrow and more (hundreds of MB) that the API never imports,
# so it lives in its own dependency group, installed by default for developers.
def test_streamlit_is_a_group_not_a_main_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())

    main_names = [dep.split(">")[0].split("[")[0] for dep in project["project"]["dependencies"]]
    assert "streamlit" not in main_names
    assert any(dep.startswith("streamlit") for dep in project["dependency-groups"]["ui"])
    # A plain `uv sync` (developers, CI) still installs the page's packages.
    assert "ui" in project["tool"]["uv"]["default-groups"]


def test_the_image_leaves_out_the_ui_group_and_the_page_files():
    dockerfile = (ROOT / "Dockerfile").read_text()

    install_lines = [line for line in dockerfile.splitlines() if line.startswith("RUN uv sync")]
    assert install_lines
    for line in install_lines:
        assert "--no-group ui" in line
    assert "COPY app" not in dockerfile


# Nothing the API imports may need Streamlit, or the image would not start.
def test_the_package_does_not_import_streamlit():
    for path in (ROOT / "src" / "ragops").rglob("*.py"):
        text = path.read_text()
        assert "import streamlit" not in text and "from streamlit" not in text, path
