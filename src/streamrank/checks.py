"""Print the measurements behind docs/DATA_REPORT.md.

Run with: python -m streamrank.checks
"""

from pathlib import Path

import duckdb

from streamrank.prepare import OUT, TABLES, _sql

TUNE_END = 20220428  # last day of the tuning slice of the random logs

QUERIES = {
    "Labels in the main feed (tab 1): random vs standard": """
        SELECT src, count(*) AS n, avg(is_click) AS click, avg(long_view) AS long_view,
               avg(is_like) AS likes, avg(play_time_ms) / 1000 AS mean_seconds,
               median(play_time_ms) / 1000 AS median_seconds
        FROM (SELECT 'random' AS src, * FROM log_random
              UNION ALL SELECT 'standard', * FROM log_standard_early)
        WHERE tab = 1 GROUP BY src ORDER BY src""",
    "Random labels by video duration (tab 1)": """
        SELECT CASE WHEN duration_ms <= 0 THEN '0: missing' WHEN duration_ms <= 18000 THEN '1: <=18s'
                    WHEN duration_ms <= 60000 THEN '2: 18-60s' WHEN duration_ms <= 120000 THEN '3: 1-2m'
                    ELSE '4: >2m' END AS bucket,
               count(*) AS n, avg(is_click) AS click, avg(long_view) AS long_view,
               avg(play_time_ms) / 1000 AS mean_seconds
        FROM log_random WHERE tab = 1 GROUP BY 1 ORDER BY 1""",
    "Daily random exposure (dispersion near 1 = uniform)": """
        WITH days AS (SELECT DISTINCT date FROM log_random),
             life AS (SELECT video_id, max(date) AS last_date FROM log_random GROUP BY 1),
             shown AS (SELECT date, video_id, count(*) AS n FROM log_random GROUP BY 1, 2),
             grid AS (SELECT date, video_id, coalesce(n, 0) AS n
                      FROM days JOIN life ON last_date >= date LEFT JOIN shown USING (date, video_id))
        SELECT date, count(*) AS pool, sum(n) AS shows, var_samp(n) / avg(n) AS dispersion
        FROM grid GROUP BY 1 ORDER BY 1""",
    "Random shows by training popularity (1 = least popular)": """
        WITH shown AS (SELECT video_id, count(*) AS n, avg(is_click) AS click FROM log_random GROUP BY 1),
             pop AS (SELECT video_id, count(*) AS p FROM log_standard_early GROUP BY 1)
        SELECT decile, avg(n) AS mean_shows, avg(click) AS click
        FROM (SELECT *, ntile(10) OVER (ORDER BY coalesce(p, 0), video_id) AS decile
              FROM shown LEFT JOIN pop USING (video_id))
        GROUP BY 1 ORDER BY 1""",
    "Random shows of a video the user saw in training (expected if ignored)": """
        WITH seen AS (SELECT DISTINCT user_id, video_id FROM log_standard_early),
             k AS (SELECT user_id, count(*) AS k FROM seen GROUP BY 1),
             n AS (SELECT user_id, count(*) AS n FROM log_random GROUP BY 1)
        SELECT (SELECT count(*) FROM log_random SEMI JOIN seen USING (user_id, video_id)) AS observed,
               (SELECT sum(n * k / 7400.0) FROM n JOIN k USING (user_id)) AS expected""",
    "Tuning and test slices (tab 1)": f"""
        SELECT CASE WHEN date <= {TUNE_END} THEN 'tune' ELSE 'test' END AS slice,
               sum(n) AS n, count(*) AS users, median(n) AS median_list, sum(lv) AS long_views,
               avg((clicks > 0 AND clicks < n)::INT) AS users_usable_click,
               avg((lv > 0 AND lv < n)::INT) AS users_usable_long_view
        FROM (SELECT least(greatest(date, {TUNE_END}), {TUNE_END} + 1) AS date, user_id, count(*) AS n,
                     sum(is_click) AS clicks, sum(long_view) AS lv
              FROM log_random WHERE tab = 1 GROUP BY 1, 2)
        GROUP BY 1 ORDER BY 1 DESC""",
    "Training rows per day": """
        SELECT date, count(*) AS n, count(DISTINCT video_id) AS videos
        FROM log_standard_early GROUP BY 1 ORDER BY 1""",
    "Coverage": """
        SELECT (SELECT count(DISTINCT user_id) FROM log_random ANTI JOIN log_standard_early USING (user_id))
                   AS test_users_without_training,
               (SELECT count(DISTINCT video_id) FROM log_random ANTI JOIN log_standard_early USING (video_id))
                   AS test_videos_without_training,
               (SELECT count(*) FROM videos WHERE video_duration IS NULL) AS videos_missing_duration,
               (SELECT min(upload_dt) FROM videos) AS first_upload,
               (SELECT max(upload_dt) FROM videos) AS last_upload""",
}


def connect(folder: Path = OUT) -> duckdb.DuckDBPyConnection:
    """Open an in-memory database with one view per prepared table."""
    con = duckdb.connect()
    for table in TABLES:
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM '{_sql(folder / f'{table}.parquet')}'")
    return con


def main() -> None:
    con = connect()
    for title, sql in QUERIES.items():
        result = con.execute(sql)
        print(f"\n{title}\n  " + " | ".join(d[0] for d in result.description))
        for row in result.fetchall():
            print("  " + " | ".join(f"{x:.4g}" if isinstance(x, float) else str(x) for x in row))


if __name__ == "__main__":
    main()
