from pathlib import Path

from fewsteprl_reseed.common import read_prompts


def test_read_prompts_filters_blanks(tmp_path: Path):
    path = tmp_path / "prompts.txt"
    path.write_text("one\n\n two \n", encoding="utf-8")
    assert read_prompts(path) == ["one", "two"]

