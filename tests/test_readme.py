"""The programs in the documentation compile, and are right on every input."""

import re
from pathlib import Path

import pytest

from test_eigenkit import check as check_eigenkit
from test_kickmix import check as check_kickmix


ROOT = Path(__file__).parent.parent
PAGES = ["README.md", "docs/how-it-works.md"]
PROGRAMS = [
    program
    for page in PAGES
    for program in re.findall(
        r"```rust\n(.*?)```", (ROOT / page).read_text(encoding="utf-8"), re.DOTALL
    )
]


def test_the_programs_are_found():
    assert len(PROGRAMS) == 3


@pytest.mark.parametrize("program", PROGRAMS)
def test_a_program_of_the_documentation(program):
    check_kickmix(program)
    check_eigenkit(program)
