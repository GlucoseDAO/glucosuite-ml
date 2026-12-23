"""Tests for food_reference_pairs.py: reading hand-typed photo names, pairing them, joining the truths."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("food_reference_pairs.py")
spec = importlib.util.spec_from_file_location("food_reference_pairs", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)


def test_the_layout_file_shipped_with_the_tool_is_valid():
    shots = mod.load_layout()
    assert [s.id for s in shots] == ["danish-carbs"]
    assert [p.name for p in shots[0].part] == ["composite meals", "fruits and vegetables"]


def test_every_set_in_the_layout_is_one_the_dataset_list_locates():
    for shot in mod.load_layout():
        assert mod.dataset_dir(shot.id, Path("/nowhere")).parts[-1]


def test_a_part_with_no_truth_column_is_refused(tmp_path):
    bad = tmp_path / "layout.toml"
    bad.write_text('[[set]]\nid = "s"\nroot = ""\nbook = "b.xlsx"\n'
                   '[[set.part]]\nname = "p"\nimages = "i"\nsheet = "s"\nnumber = "No."\n')
    with pytest.raises(ValueError, match="nothing to compare"):
        mod.load_layout(bad)


@pytest.mark.parametrize("stem,number,with_ref", [
    ("No. 12", 12, False),
    ("No. 12 with ref", 12, True),
    ("No. 12 - with ref", 12, True),
    ("No. 35 with ref.", 35, True),   # the trailing dot of "No. 35 with ref..jpg"
    ("No. 34.", 34, False),
    ("No. 1 2- with ref", 12, True),  # the number typed with a space in it
    ("No. 7", 7, False),
])
def test_the_names_these_sets_actually_carry_are_read(stem, number, with_ref):
    assert mod.read_name(stem)[:2] == (number, with_ref)


def test_a_name_whose_digits_are_split_is_marked_as_repaired_and_a_clean_one_is_not():
    assert mod.read_name("No. 1 2- with ref")[2] is True
    assert mod.read_name("No. 12 - with ref")[2] is False


def test_a_name_with_no_number_is_read_as_no_dish():
    assert mod.read_name("the whole table")[0] is None


def test_the_reference_marker_is_not_taken_from_a_dish_name():
    # "refried" holds "ref" but is not the marker: only "with ref" is.
    assert mod.read_name("No. 8 refried beans") == (8, False, False)


def test_pairing_keeps_the_dishes_with_both_views_and_reports_the_rest():
    both, bad, lonely = mod.pair_up([
        "No. 1.jpeg", "No. 1 with ref.jpeg",
        "No. 2.jpeg",                      # no reference shot, as the Danish composite No. 14 has none
        "No. 3 with ref.jpeg",             # no plain shot
        "notes.txt",                       # not a photo
        "No. ref only.jpeg",               # no number at all
    ])
    assert set(both) == {1}
    assert both[1] == {"plain": "No. 1.jpeg", "ref": "No. 1 with ref.jpeg"}
    assert bad == ["No. ref only.jpeg"]
    assert sorted(lonely) == ["No. 2.jpeg", "No. 3 with ref.jpeg"]


def test_two_photos_of_one_dish_in_the_same_view_are_not_silently_dropped():
    both, bad, lonely = mod.pair_up(["No. 1.jpeg", "No. 1.jpg", "No. 1 with ref.jpeg"])
    assert set(both) == {1}
    assert len(bad) == 1 and bad[0].startswith("No. 1")


# Reading a spreadsheet needs openpyxl, which the project's own environment does not carry; the script declares it
# and `uv run --script` installs it. These tests therefore build the book and read it in a subprocess, running the
# real `read_truths` on a real .xlsx file.
HEAD = '''
# /// script
# requires-python = ">=3.11"
# dependencies = ["openpyxl>=3.1"]
# ///
import importlib.util, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("m", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules["m"] = mod          # dataclasses look their class's module up here
spec.loader.exec_module(mod)
here = Path(sys.argv[2])

def book(rows, header=("No.", "Weight [g]", "Manual CC [g]", "Name:")):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet one"
    ws.append(list(header))
    for row in rows:
        ws.append(list(row))
    path = here / "book.xlsx"
    wb.save(path)
    return path

PART = mod.Part(name="p", images="i", sheet="Sheet one", number="No.", carbs="Manual CC [g]",
                mass="Weight [g]", label="Name:")
'''


def run(tmp_path, code):
    import subprocess
    script = tmp_path / "case.py"
    script.write_text(HEAD + code)
    done = subprocess.run(["uv", "run", "--script", str(script), str(SCRIPT), str(tmp_path)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


def test_the_truths_are_read_by_column_name_and_keyed_by_dish_number(tmp_path):
    run(tmp_path, '''
got = mod.read_truths(book([(1, 280, 2.8, "Squash "), (2, 91, 19.11, "Banana")]), PART)
assert got == {1: {"carbs": 2.8, "mass": 280.0, "label": "Squash"},
               2: {"carbs": 19.11, "mass": 91.0, "label": "Banana"}}, got
''')


def test_a_row_with_no_number_or_no_truth_at_all_is_left_out(tmp_path):
    run(tmp_path, '''
got = mod.read_truths(book([(1, 280, 2.8, "Squash"), (None, 100, 5, "no number"),
                            (3, None, None, "no truth")]), PART)
assert set(got) == {1}, got
''')


def test_one_missing_truth_still_keeps_the_other(tmp_path):
    run(tmp_path, '''
got = mod.read_truths(book([(4, None, 9.0, "carbs counted, never weighed")]), PART)
assert got[4]["carbs"] == 9.0 and "mass" not in got[4], got
''')


def test_a_column_the_layout_names_but_the_sheet_lacks_is_said_plainly(tmp_path):
    run(tmp_path, '''
part = mod.Part(name="p", images="i", sheet="Sheet one", number="No.", carbs="Carbs")
try:
    mod.read_truths(book([(1, 280, 2.8, "Squash")]), part)
except ValueError as e:
    assert "no column 'Carbs'" in str(e), e
else:
    raise AssertionError("a missing column was not reported")
''')
