"""Convert raw KuaiRand CSVs to clean Parquet files.

Run with: python -m streamrank.prepare [pure|1k]
"""

import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "kuairand-pure" / "data"
OUT = ROOT / "data" / "parquet" / "kuairand-pure"
RAW_1K = ROOT / "data" / "raw" / "kuairand-1k" / "data"
OUT_1K = ROOT / "data" / "parquet" / "kuairand-1k"

# Output table -> raw CSV. video_features_statistic is left out on purpose: it
# averages over the whole month, so using it would leak the test period.
TABLES = {
    "log_standard_early": "log_standard_4_08_to_4_21_pure.csv",
    "log_standard_late": "log_standard_4_22_to_5_08_pure.csv",
    "log_random": "log_random_4_22_to_5_08_pure.csv",
    "users": "user_features_pure.csv",
    "videos": "video_features_basic_pure.csv",
}

TABLES_1K = {table: name.replace("_pure.csv", "_1k.csv") for table, name in TABLES.items()}

# Row counts of the raw files, matching the table published by KuaiRand.
RAW_ROWS = {
    "log_standard_early": 1_141_112,
    "log_standard_late": 295_497,
    "log_random": 1_186_059,
    "users": 27_285,
    "videos": 7_583,
}


# KuaiRand publishes one total for both standard logs, so 1K is checked that way.
# Its published 4,369,953 videos are those in the standard logs. The video table
# also has 1,915 videos that appear only in the random log.
RAW_ROWS_1K = {"standard logs": 11_713_045, "log_random": 43_028, "users": 1_000, "videos": 4_371_868}


def convert(raw: Path = RAW, out: Path = OUT, tables: dict[str, str] = TABLES) -> dict[str, tuple[int, int]]:
    """Write one Parquet file per table and return (raw rows, kept rows).

    Logs contain repeated events with the same user, video and timestamp. One
    row is kept for each, choosing the longest recorded play time.
    """
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    with duckdb.connect() as con:
        for table, filename in tables.items():
            # Scan every row for types, and keep tag as text: "12,65" is a list.
            types = ", types={'tag': 'VARCHAR'}" if table == "videos" else ""
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE t AS SELECT * FROM "
                f"read_csv('{_sql(raw / filename)}', header=true, sample_size=-1{types})"
            )
            query = "SELECT * FROM t"
            if table.startswith("log"):
                query = (
                    "SELECT * FROM t QUALIFY row_number() OVER ("
                    "PARTITION BY user_id, video_id, time_ms "
                    "ORDER BY play_time_ms DESC, is_click DESC, long_view DESC) = 1 "
                    "ORDER BY time_ms, user_id, video_id"
                )
            target = _sql(out / f"{table}.parquet")
            con.execute(f"COPY ({query}) TO '{target}' (FORMAT parquet)")
            counts[table] = (
                con.execute("SELECT count(*) FROM t").fetchone()[0],
                con.execute(f"SELECT count(*) FROM '{target}'").fetchone()[0],
            )
    return counts


def _sql(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def prepare(version: str = "pure") -> None:
    """Convert one version of the data and check its row counts."""
    if version == "pure":
        counts = convert()
        raw_rows, expected = {t: n for t, (n, _) in counts.items()}, RAW_ROWS
    elif version == "1k":
        counts = convert(RAW_1K, OUT_1K, TABLES_1K)
        raw_rows, expected = {t: n for t, (n, _) in counts.items()}, RAW_ROWS_1K
        raw_rows["standard logs"] = raw_rows.pop("log_standard_early") + raw_rows.pop("log_standard_late")
    else:
        raise SystemExit("Usage: python -m streamrank.prepare [pure|1k]")
    for table, (raw_count, kept) in counts.items():
        print(f"{table:20} raw {raw_count:>10,}  kept {kept:>10,}")
    if raw_rows != expected:
        raise SystemExit(f"Raw row counts {raw_rows} differ from the published {expected}")


if __name__ == "__main__":
    prepare(*sys.argv[1:2])
