"""Reading and checking the input files.

Data file (required): CSV, one row per subject. The first column is the group; every other column is a region, named
in the header, holding the PET measure (e.g. SUVR). The region names are taken from this header.

Coordinates file (optional, for the 3D brain): CSV with four columns, region, x, y, z; a header row is optional. Its
regions must be exactly the regions of the data file (in any order).
"""

import csv
import difflib
import os
from dataclasses import dataclass
from typing import List, NewType, Sequence, Tuple

import numpy as np
import pandas as pd

PetData = NewType("PetData", List[Tuple[np.ndarray, str]])  # one (subjects x regions matrix, group name) per group

MIN_SUBJECTS = 3  # a correlation needs at least 3 subjects


class InputError(ValueError):
    """An input file is missing, malformed or inconsistent with another input."""


@dataclass
class Dataset:
    groups: PetData
    regions: List[str]
    group_column: str


def _listing(items: Sequence[str], limit: int = 12) -> str:
    items = list(items)
    shown = ", ".join(map(str, items[:limit]))
    return shown + (f", … (+{len(items) - limit} more)" if len(items) > limit else "")


def _read_csv(path: str, what: str, **kwargs) -> pd.DataFrame:
    if not os.path.isfile(path):
        raise InputError(f"{what} not found: {path}")
    try:
        return pd.read_csv(path, **kwargs)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise InputError(f"Could not read the {what.lower()} {path} as CSV: {e}") from e


def load_data(path: str) -> Dataset:
    """Read the data file: the first column is the group, the other columns are regions."""
    name = os.path.basename(path)
    df = _read_csv(path, "Data file")
    with open(path, newline="") as f:  # pandas renames duplicated columns, so read the header as written
        header = next(csv.reader(f), [])
    if len(header) < 3:
        raise InputError(f"{name} must have a group column followed by at least two region columns; "
                         f"found {len(header)} column(s): {_listing(header)}")

    regions = [str(c).strip() for c in header[1:]]
    duplicated = sorted({r for r in regions if regions.count(r) > 1})
    if duplicated:
        raise InputError(f"{name} has duplicated region columns: {_listing(duplicated)}")

    group_column = str(header[0]).strip()
    values = df.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    non_numeric = [r for r, c in zip(regions, df.columns[1:]) if (df[c].notna() & values[c].isna()).any()]
    if non_numeric:
        raise InputError(f"{name}: the region columns must hold numbers, but these have text values: "
                         f"{_listing(non_numeric)}. Only the first column may be non-numeric (the group); "
                         "remove other columns such as subject IDs.")
    missing = values.isna().sum()
    if missing.any():
        cols = [f"{r} ({n})" for r, n in zip(regions, missing.to_numpy()) if n]
        raise InputError(f"{name} has missing values (count per region): {_listing(cols)}. "
                         "Remove or impute those subjects first.")
    if df.iloc[:, 0].isna().any():
        rows = list(np.flatnonzero(df.iloc[:, 0].isna().to_numpy()) + 2)  # 1-based, after the header
        raise InputError(f"{name}: the group (first column) is empty on line(s) {_listing(map(str, rows))}.")

    group_of = df.iloc[:, 0].astype(str).str.strip()
    groups = []
    for group in pd.unique(group_of):
        matrix = values[group_of.to_numpy() == group].to_numpy(dtype=float)
        if matrix.shape[0] < MIN_SUBJECTS:
            raise InputError(f"{name}: group {group!r} has {matrix.shape[0]} subject(s); "
                             f"at least {MIN_SUBJECTS} are needed to compute correlations.")
        constant = [r for r, sd in zip(regions, matrix.std(axis=0)) if sd == 0]
        if constant:
            raise InputError(f"{name}: in group {group!r} these regions have the same value for every subject, so "
                             f"their correlations are undefined: {_listing(constant)}")
        groups.append((matrix, group))
    return Dataset(groups=PetData(groups), regions=regions, group_column=group_column)


def _is_number(value) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def load_coords(path: str, regions: Sequence[str], data_name: str = "the data file") -> np.ndarray:
    """Read the coordinates file and return the (n_regions, 3) coordinates in the order of ``regions``.

    Raises InputError naming every region that is in one file but not in the other.
    """
    name = os.path.basename(path)
    raw = _read_csv(path, "Coordinates file", header=None)
    if raw.shape[1] != 4:
        raise InputError(f"{name} must have four columns (region, x, y, z); found {raw.shape[1]}.")
    if not all(_is_number(v) for v in raw.iloc[0, 1:]):  # first row is a header
        raw = raw.iloc[1:]
    labels = [str(v).strip() for v in raw.iloc[:, 0]]
    xyz = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    bad = [lab for lab, ok in zip(labels, xyz.notna().all(axis=1)) if not ok]
    if bad:
        raise InputError(f"{name}: x, y and z must be numbers; check the rows of {_listing(bad)}")
    duplicated = sorted({lab for lab in labels if labels.count(lab) > 1})
    if duplicated:
        raise InputError(f"{name} lists these regions more than once: {_listing(duplicated)}")

    only_data = [r for r in regions if r not in set(labels)]
    only_coords = [lab for lab in labels if lab not in set(regions)]
    if only_data or only_coords:
        lines = [f"The regions of {name} do not match the regions (column names) of {data_name}."]
        if only_data:
            lines.append(f"  In {data_name} but not in {name} ({len(only_data)}): {_listing(only_data, limit=200)}")
        if only_coords:
            lines.append(f"  In {name} but not in {data_name} ({len(only_coords)}): {_listing(only_coords, limit=200)}")
        hints = []
        lowered = {c.lower(): c for c in only_coords}  # case-insensitive comparison
        for r in only_data:
            close = difflib.get_close_matches(r.lower(), list(lowered), n=1, cutoff=0.8)
            if close:
                hints.append(f"{r} ↔ {lowered[close[0]]}")
        if hints:
            lines.append(f"  Possibly the same region spelled differently: {_listing(hints, 8)}")
        raise InputError("\n".join(lines))

    position = {lab: k for k, lab in enumerate(labels)}
    return xyz.to_numpy(dtype=float)[[position[r] for r in regions]]
