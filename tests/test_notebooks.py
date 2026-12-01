"""Committed notebooks are thin, clean and free of local details (CLAUDE.md, section 7)."""

import json
import re
from pathlib import Path

import pytest

NOTEBOOKS = sorted(Path(__file__).parent.parent.glob("notebooks/*.ipynb"))
LOCAL_PATH = re.compile(r"/(Users|home|private|tmp|var/folders|Volumes)/|~/|[A-Z]:\\\\")


def test_there_are_notebooks():
    assert NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean_and_thin(path):
    nb = json.loads(path.read_text())
    assert set(nb["metadata"]) <= {"kernelspec", "language_info"}, nb["metadata"].keys()
    assert not LOCAL_PATH.search(path.read_text()), "absolute local path in notebook"
    for cell in nb["cells"]:
        assert set(cell.get("metadata", {})) <= {"tags"}, cell["metadata"]
        if cell["cell_type"] != "code":
            continue
        assert cell["outputs"] == [], "outputs must be cleared before committing"
        assert cell["execution_count"] is None
        source = "".join(cell["source"])
        # Logic belongs in the package: no function, class or loop definitions in cells.
        assert not re.search(r"^\s*(def|class|for|while) ", source, re.MULTILINE), source


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_first_cells_say_what_is_needed_and_take_parameters(path):
    cells = json.loads(path.read_text())["cells"]
    assert cells[0]["cell_type"] == "markdown"
    intro = "".join(cells[0]["source"])
    assert "**Needs:**" in intro and "**Same as:**" in intro
    params = [c for c in cells if "parameters" in c.get("metadata", {}).get("tags", [])]
    assert len(params) == 1 and "SMOKE = False" in "".join(params[0]["source"])
