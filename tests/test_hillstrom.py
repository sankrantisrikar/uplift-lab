import subprocess

import pytest

from uplift.hillstrom import PATH, SEGMENTS, load

# Invented rows in the same layout. The real file has no stated licence, so none of it is here.
SAMPLE = """recency,history_segment,history,mens,womens,zip_code,newbie,channel,segment,visit,conversion,spend
3,x,120.5,0,1,Urban,1,Web,Womens E-Mail,1,1,40
9,x,60,1,0,Surburban,0,Phone,No E-Mail,0,0,0
6,x,300,1,1,Rural,0,Multichannel,Mens E-Mail,1,0,0
"""


def test_loads_one_email_against_none(tmp_path):
    file = tmp_path / "sample.csv"
    file.write_text(SAMPLE)
    data = load("womens", "spend", file)
    assert data.treated.tolist() == [1, 0] and data.outcome.tolist() == [40, 0]
    assert data.known_propensity == 0.5 and data.effect is None
    assert data.X[0].tolist() == [3, 120.5, 0, 1, 1, 0, 1, 0, 1]
    assert [bool(rule(data.X)[0]) for _, _, rule in SEGMENTS][:2] == [True, False]


def test_missing_file_says_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_hillstrom"):
        load("womens", "visit", tmp_path / "nothing.csv")


def test_no_downloaded_rows_are_tracked_by_git():
    command = ["git", "ls-files", "data", "*.csv"]
    tracked = subprocess.run(command, cwd=PATH.parent.parent, capture_output=True, text=True)
    assert tracked.stdout == ""


@pytest.mark.skipif(not PATH.exists(), reason="needs python -m scripts.download_hillstrom")
def test_the_real_file_is_balanced():
    data = load("womens", "visit")
    assert len(data) == 42_693
    assert abs(data.treated.mean() - 0.5) < 0.01
    gaps = data.X[data.treated == 1].mean(axis=0) - data.X[data.treated == 0].mean(axis=0)
    assert (abs(gaps) / data.X.std(axis=0)).max() < 0.03
