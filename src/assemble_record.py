"""assemble_record.py - puts the tables of the Zenodo record back together before a run.

The record keeps each table under the licence of its parts. The main file (CC BY-NC 4.0) holds every row, with empty cells where
a value comes from an outline that GlobalBuildingAtlas takes from OpenStreetMap or Microsoft (outline, area, perimeter, shape,
centre point), or from OpenStreetMap (tags, road classes, place names), or where the outline is a Google Open Buildings polygon. Those values are in a file of the same name under
odbl/ (ODbL 1.0) or google/ (CC BY 4.0), with the row number of each value in the main file and its building key; the files
that are wholly ODbL or CC BY are in those folders too, so each folder has one licence. This script writes a data folder with the
whole tables under the same names and copies the other files of the record unchanged.

  python src/assemble_record.py --record RECORD --out DATA

Parquet side files list the columns they fill in their metadata (record_moved); a CSV side file fills every column but row,
source and id. A cell is filled only where the side file has a value, and the main cell must be empty there."""
import argparse
import csv
import io
import json
import os
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SIDES = ("odbl", "google")
CSV_KEYS = ("row", "source", "id")


def fill_parquet(main, side):
    """main table with the cells of one side file filled (side: row, key columns, moved columns; metadata record_moved)"""
    moved = json.loads(side.schema.metadata[b"record_moved"])
    rows = side.column("row").to_numpy(); n = main.num_rows
    assert len(np.unique(rows)) == len(rows) and (rows >= 0).all() and (rows < n).all()
    at = np.full(n, -1); at[rows] = np.arange(len(rows))
    for c in moved:
        i = main.schema.get_field_index(c); m = main.column(c).combine_chunks(); s = side.column(c).combine_chunks()
        assert m.type == s.type, (c, m.type, s.type)
        has = np.zeros(n, bool); has[rows] = s.is_valid().to_numpy(zero_copy_only=False)
        assert not m.is_valid().to_numpy(zero_copy_only=False)[has].any(), f"{c}: main cell not empty where the side file fills it"
        pick = np.where(has, n + at, np.arange(n))   # side value where it has one, else the main cell
        full = pa.concat_arrays([m, s]).take(pa.array(pick))
        main = main.set_column(i, main.schema.field(i), full)
    return main


def read_csv_text(path):
    b = open(path, "rb").read(); t = b.decode("utf-8")
    nl = "\r\n" if "\r\n" in t else "\n"
    return list(csv.reader(io.StringIO(t, newline=""))), nl


def write_csv_text(rows, nl):
    s = io.StringIO(newline=""); csv.writer(s, lineterminator=nl).writerows(rows); return s.getvalue()


def fill_csv(rows, side_rows):
    """CSV main rows (header first) with the cells of one side CSV filled (header row, source, id, moved columns)"""
    head, sh = rows[0], side_rows[0]
    cols = [c for c in sh if c not in CSV_KEYS]; ci = [head.index(c) for c in cols]; si = [sh.index(c) for c in cols]
    for r in side_rows[1:]:
        k = int(r[0]) + 1; row = rows[k]
        for a, b in zip(ci, si):
            if r[b] != "":
                assert row[a] == "", f"{cols[ci.index(a)]}: main cell not empty where the side file fills it"
                row[a] = r[b]
    return rows


def assemble(record, out):
    assert not os.path.exists(out), f"{out} exists"
    n_whole = n_filled = 0
    for root, dirs, files in os.walk(record):
        rel_root = os.path.relpath(root, record)
        if rel_root == ".":
            dirs[:] = [d for d in dirs if d not in SIDES]
        for f in files:
            rel = os.path.normpath(os.path.join(rel_root, f)); src = os.path.join(record, rel); dst = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            sides = [os.path.join(record, s, rel) for s in SIDES if os.path.exists(os.path.join(record, s, rel))]
            if not sides:
                shutil.copyfile(src, dst); n_whole += 1; continue
            if rel.endswith(".parquet"):
                T = pq.read_table(src)
                for s in sides:
                    T = fill_parquet(T, pq.read_table(s))
                pq.write_table(T, dst)
            elif rel.endswith(".csv"):
                rows, nl = read_csv_text(src)
                for s in sides:
                    rows = fill_csv(rows, read_csv_text(s)[0])
                open(dst, "w", encoding="utf-8", newline="").write(write_csv_text(rows, nl))
            else:
                raise ValueError(f"side file for {rel}: only parquet and csv tables are split")
            n_filled += 1
            print(f"{rel}: filled from {', '.join(os.path.relpath(s, record).split(os.sep)[0] for s in sides)}")
    for s in SIDES:                       # files wholly under ODbL or CC BY: no main file of that name
        for root, _, files in os.walk(os.path.join(record, s)):
            for f in files:
                rel = os.path.normpath(os.path.relpath(os.path.join(root, f), os.path.join(record, s)))
                if not os.path.exists(os.path.join(record, rel)):
                    dst = os.path.join(out, rel); assert not os.path.exists(dst), f"{rel} twice"
                    os.makedirs(os.path.dirname(dst), exist_ok=True); shutil.copyfile(os.path.join(root, f), dst); n_whole += 1
    print(f"{n_filled} tables put back together, {n_whole} files copied unchanged -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True, help="folder of the downloaded record (main files, odbl/, google/)")
    ap.add_argument("--out", required=True, help="new folder for the whole tables (use it as --data, with your own inputs)")
    a = ap.parse_args()
    assemble(a.record, a.out)
