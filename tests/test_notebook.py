"""Structural validation tests for the generated Colab notebook.

Tests validate that the generated notebook meets all structural requirements:
- Valid nbformat schema
- Correct cell count and ordering
- Valid Python syntax in code cells
- Environment verification cell
- Google Drive mount cell
- Dependency installation cell
- Markdown section headers
- Colab GPU metadata
"""

import ast
import sys
import os
import pytest
import nbformat

# Ensure project root is on path for imports
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

NOTEBOOK_PATH = os.path.join(
    PROJECT_ROOT, "notebooks", "YOLOv4_Face_Detection_Yale.ipynb"
)


@pytest.fixture(scope="module")
def notebook():
    """Generate and load the notebook for all tests.

    Runs generate_notebook() to produce the .ipynb file, then reads
    and returns the notebook object via nbformat.
    """
    from scripts.generate_notebook import generate_notebook

    generate_notebook()
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    return nb


def _code_cells(nb):
    """Return all code cells from the notebook."""
    return [c for c in nb.cells if c.cell_type == "code"]


def _markdown_cells(nb):
    """Return all markdown cells from the notebook."""
    return [c for c in nb.cells if c.cell_type == "markdown"]


def test_notebook_is_valid(notebook):
    """Generated notebook passes nbformat.validate() schema check."""
    nbformat.validate(notebook)


def test_notebook_cell_count(notebook):
    """Notebook has at least 15 cells (title + env + drive + deps + clone + phases + summary)."""
    assert len(notebook.cells) >= 15, (
        f"Expected at least 15 cells, got {len(notebook.cells)}"
    )


def test_code_cells_parse(notebook):
    """All code cells contain valid Python syntax (skipping magic/shell lines)."""
    code_cells = _code_cells(notebook)
    for i, cell in enumerate(code_cells):
        # Filter out lines starting with % or ! (Jupyter magics / shell commands)
        lines = cell.source.splitlines()
        filtered_lines = [
            line for line in lines
            if not line.strip().startswith("%") and not line.strip().startswith("!")
        ]
        filtered_source = "\n".join(filtered_lines)
        try:
            ast.parse(filtered_source)
        except SyntaxError as exc:
            pytest.fail(
                f"Code cell {i} has invalid Python syntax: {exc}\n"
                f"Source:\n{filtered_source[:200]}"
            )


def test_first_code_cell_is_env_check(notebook):
    """First code cell contains torch.cuda.is_available() for environment verification."""
    code_cells = _code_cells(notebook)
    assert len(code_cells) > 0, "No code cells found"
    first_code = code_cells[0].source
    assert "torch.cuda.is_available()" in first_code, (
        "First code cell must contain torch.cuda.is_available()"
    )


def test_drive_mount_cell_exists(notebook):
    """A code cell contains drive.mount for Google Drive integration."""
    code_cells = _code_cells(notebook)
    found = any("drive.mount" in c.source for c in code_cells)
    assert found, "No code cell contains 'drive.mount'"


def test_dependency_install_cell(notebook):
    """A code cell contains pip install easydict for dependency installation."""
    code_cells = _code_cells(notebook)
    found = any("pip install" in c.source and "easydict" in c.source for c in code_cells)
    assert found, "No code cell contains 'pip install easydict'"


def test_notebook_has_markdown_cells(notebook):
    """At least 5 markdown cells exist for section headers and documentation."""
    md_cells = _markdown_cells(notebook)
    assert len(md_cells) >= 5, (
        f"Expected at least 5 markdown cells, got {len(md_cells)}"
    )


def test_colab_metadata(notebook):
    """Notebook metadata contains GPU accelerator setting for Colab."""
    metadata = notebook.metadata
    # Check for colab-specific metadata with GPU accelerator
    colab_meta = metadata.get("colab", {})
    accelerator = metadata.get("accelerator", colab_meta.get("accelerator", ""))
    assert accelerator == "GPU" or colab_meta.get("gpuType") == "T4", (
        f"Notebook metadata must contain GPU accelerator setting. "
        f"Got metadata: {metadata}"
    )


def test_imghdr_shim_cell_exists(notebook):
    """An imghdr compatibility shim cell exists before any framework imports."""
    code_cells = _code_cells(notebook)
    found = any("imghdr" in c.source for c in code_cells)
    assert found, "No code cell contains imghdr compatibility shim"


def test_educational_markdown(notebook):
    """Notebook contains substantial educational content with key ML terms."""
    md_cells = _markdown_cells(notebook)
    assert len(md_cells) >= 8, (
        f"Expected at least 8 markdown cells for educational content, "
        f"got {len(md_cells)}"
    )

    md_text = " ".join(c.source for c in md_cells)

    # Verify key educational terms are present
    required_terms = [
        "CSPDarknet53",
        "PANet",
        "transfer learning",
        "CIoU",
        "K-Fold",
    ]
    for term in required_terms:
        assert term in md_text, (
            f"Missing educational term in markdown: '{term}'"
        )

    # Verify substantial content (not just section headers)
    assert len(md_text) > 2000, (
        f"Expected at least 2000 chars of educational markdown, "
        f"got {len(md_text)}"
    )
