from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted(
    [ROOT / "README.md", *ROOT.glob("modules/*/README.md"), *ROOT.glob("src/gpu_triage/**/*.py")]
)


# "Bianca" is a GB200 board name, and the kit's steps cover other servers too.
@pytest.mark.parametrize("word", ["bianca", "clamp"])
def test_kit_text_avoids(word: str) -> None:
    assert len(FILES) > 10
    found = [
        str(path.relative_to(ROOT))
        for path in FILES
        if word in path.read_text(encoding="utf-8").lower()
    ]
    assert found == []
