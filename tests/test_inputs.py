import numpy as np
import pytest

from src.inputs import InputError, load_coords, load_data

DEMO = "input/dummy_mice_data.csv"
COORDS = "input/mice_coords.csv"


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def test_demo_data_groups_and_regions_from_header():
    d = load_data(DEMO)
    assert [name for _, name in d.groups] == ["Group1", "Group2"]
    assert d.regions[:3] == ["CtxFrnt_L", "CtxFrnt_R", "CtxPar_L"]
    assert all(isinstance(x, np.ndarray) and x.shape[1] == len(d.regions) for x, _ in d.groups)


def test_demo_coords_match_and_follow_data_order(tmp_path):
    regions = load_data(DEMO).regions
    xyz = load_coords(COORDS, regions)
    assert xyz.shape == (len(regions), 3)
    # Shuffle the coordinates file and add a header: same result.
    lines = open(COORDS).read().strip().splitlines()
    shuffled = write(tmp_path, "c.csv", "region,x,y,z\n" + "\n".join(lines[::-1]) + "\n")
    assert np.array_equal(load_coords(shuffled, regions), xyz)


def test_coords_mismatch_names_both_sides(tmp_path):
    regions = ["Hipp_L", "Hipp_R", "Thal_L"]
    path = write(tmp_path, "c.csv", "Hipp_L,1,2,3\nhipp_r,1,2,3\nCb_L,1,2,3\n")
    with pytest.raises(InputError) as e:
        load_coords(path, regions, "data.csv")
    msg = str(e.value)
    assert "In data.csv but not in c.csv (2): Hipp_R, Thal_L" in msg
    assert "In c.csv but not in data.csv (2): hipp_r, Cb_L" in msg
    assert "Hipp_R ↔ hipp_r" in msg


def test_coords_must_have_four_numeric_columns(tmp_path):
    with pytest.raises(InputError, match="four columns"):
        load_coords(write(tmp_path, "c.csv", "A,1,2\nB,1,2\n"), ["A", "B"])
    with pytest.raises(InputError, match="must be numbers"):
        load_coords(write(tmp_path, "c.csv", "A,1,2,3\nB,1,x,3\n"), ["A", "B"])


def test_data_rejects_text_columns_missing_values_and_small_groups(tmp_path):
    rows = "\n".join(f"G,{i},{i * 2 + 1},{i % 3}" for i in range(4))
    with pytest.raises(InputError, match="text values: ID"):
        load_data(write(tmp_path, "d.csv", "group,ID,A,B\n" + "\n".join(f"G,s{i},{i},{i % 3}" for i in range(4))))
    with pytest.raises(InputError, match="missing values"):
        load_data(write(tmp_path, "d.csv", "group,A,B,C\n" + rows + "\nG,1,,2\n"))
    with pytest.raises(InputError, match="at least 3"):
        load_data(write(tmp_path, "d.csv", "group,A,B,C\n" + rows + "\nH,1,2,3\n"))
    with pytest.raises(InputError, match="duplicated region"):
        load_data(write(tmp_path, "d.csv", "group,A,A,C\n" + rows))
