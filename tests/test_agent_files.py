"""CLAUDE.md and AGENTS.md are two regular files with the same content: agents that read one or
the other get the same instructions. Neither may be a symbolic link."""

from pathlib import Path

ROOT = Path(__file__).parent.parent
FILES = (ROOT / "CLAUDE.md", ROOT / "AGENTS.md")


def test_agent_files_are_regular_files():
    for path in FILES:
        assert path.is_file() and not path.is_symlink(), f"{path.name} must be a regular file"


def test_agent_files_are_identical():
    claude, agents = (path.read_bytes() for path in FILES)
    assert claude == agents, "CLAUDE.md and AGENTS.md differ: edit both or neither"
