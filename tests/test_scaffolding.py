from pathlib import Path

def test_project_structure_exists():
    root = Path(__file__).resolve().parent.parent
    assert (root / "src").is_dir(), "src directory missing"
    assert (root / "src" / "data").is_dir(), "src/data directory missing"
    assert (root / "requirements.txt").is_file(), "requirements.txt missing"
    assert (root / ".gitignore").is_file(), ".gitignore missing"
