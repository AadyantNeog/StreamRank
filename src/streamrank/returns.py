"""Check whether KuaiRand-1K return labels vary enough to be worth predicting.

A session ends after 30 minutes without an event. Its return label says whether
the user starts another session within a given number of hours. Sessions too
close to the end of the logs are dropped, because their outcome is unknown.

Run with: python -m streamrank.returns
"""

import duckdb

from streamrank.checks import connect
from streamrank.prepare import OUT_1K

SESSION_GAP_MIN = 30
HORIZONS_H = (1, 4, 12, 24, 48)


def create_sessions(con: duckdb.DuckDBPyConnection, gap_min: int = SESSION_GAP_MIN) -> None:
    """Build a sessions table from all three logs."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE sessions AS
        WITH events AS (
            SELECT user_id, time_ms, long_view, is_click, play_time_ms FROM log_standard_early
            UNION ALL SELECT user_id, time_ms, long_view, is_click, play_time_ms FROM log_standard_late
            UNION ALL SELECT user_id, time_ms, long_view, is_click, play_time_ms FROM log_random),
        marked AS (
            SELECT *, coalesce(time_ms - lag(time_ms) OVER w > {gap_min} * 60000, true) AS is_new
            FROM events WINDOW w AS (PARTITION BY user_id ORDER BY time_ms)),
        numbered AS (
            SELECT *, sum(is_new::INT) OVER (PARTITION BY user_id ORDER BY time_ms) AS session FROM marked),
        grouped AS (
            SELECT user_id, session, min(time_ms) AS start_ms, max(time_ms) AS end_ms, count(*) AS videos,
                   avg(long_view) AS long_view, avg(is_click) AS click
            FROM numbered GROUP BY ALL)
        SELECT *,
               (lead(start_ms) OVER (PARTITION BY user_id ORDER BY start_ms) - end_ms) / 3600000.0 AS hours_to_next,
               (max(end_ms) OVER () - end_ms) / 3600000.0 AS hours_observed
        FROM grouped""")


def horizon_table(con: duckdb.DuckDBPyConnection, hours: int) -> tuple:
    """Summarise the "returns within `hours`" label.

    AUC scores are for ranking sessions by one simple signal. The user's own
    rate leaves out the session being scored, so it cannot use its label.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE labelled AS
        SELECT *, (coalesce(hours_to_next <= {hours}, false))::INT AS y
        FROM sessions WHERE hours_observed >= {hours}""")
    n, rate, user_sd = con.execute("""
        SELECT sum(n), sum(s) / sum(n), stddev(s / n) FILTER (n >= 10)
        FROM (SELECT count(*) AS n, sum(y) AS s FROM labelled GROUP BY user_id)""").fetchone()
    con.execute("""
        CREATE OR REPLACE TEMP TABLE scored AS
        SELECT *, (sum(y) OVER u - y) / (count(*) OVER u - 1) AS user_rate,
               long_view - avg(long_view) OVER u AS lv_dev, ln(videos) - avg(ln(videos)) OVER u AS len_dev,
               avg(y) OVER u AS user_mean
        FROM labelled WINDOW u AS (PARTITION BY user_id) QUALIFY count(*) OVER u > 1""")
    user_auc = auc(con, "user_rate")
    within = con.execute(
        "SELECT corr(lv_dev, y - user_mean), corr(len_dev, y - user_mean) FROM scored"
    ).fetchone()
    return (hours, int(n), rate, user_sd, user_auc, *within)


def auc(con: duckdb.DuckDBPyConnection, score: str) -> float:
    """Area under the ROC curve of `score` for label y, with ties averaged."""
    return con.execute(f"""
        WITH r AS (SELECT y, rank() OVER (ORDER BY {score}) + (count(*) OVER (PARTITION BY {score}) - 1) / 2.0 AS rk
                   FROM scored)
        SELECT (sum(rk) FILTER (y = 1) - count(*) FILTER (y = 1) * (count(*) FILTER (y = 1) + 1) / 2.0)
               / (count(*) FILTER (y = 1)::DOUBLE * count(*) FILTER (y = 0)) FROM r""").fetchone()[0]


def main() -> None:
    con = connect(OUT_1K)
    for gap in (10, 30, 60):
        create_sessions(con, gap)
        n, users, videos, days = con.execute("""
            SELECT count(*), count(DISTINCT user_id), median(videos),
                   (max(end_ms) - min(start_ms)) / 86400000.0 FROM sessions""").fetchone()
        print(f"\nSession gap {gap} min: {n:,} sessions, {users} users, "
              f"median {videos:.0f} videos, {n / users / days:.1f} per user per day")
        print("  hours | sessions | return rate | sd across users | AUC user rate | "
              "within-user corr: long view, session length")
        for hours in HORIZONS_H:
            if hours * 60 <= gap:  # the next session always starts later than this
                continue
            row = horizon_table(con, hours)
            print("  " + " | ".join(f"{x:.3f}" if isinstance(x, float) else f"{x:,}" for x in row))

    create_sessions(con)
    horizon_table(con, 4)
    print("\nReturn within 4 hours by local hour the session ended (gap 30 min)")
    for hour, n, rate in con.execute("""
            SELECT hour(to_timestamp(end_ms / 1000) AT TIME ZONE 'Asia/Shanghai') AS h, count(*), avg(y)
            FROM labelled GROUP BY 1 ORDER BY 1""").fetchall():
        print(f"  {hour:02} | {n:>6,} | {rate:.3f}")

    active = con.execute("""
        SELECT quantile_cont(d, [0.05, 0.25, 0.5, 0.75]) FROM (
            SELECT count(DISTINCT date) AS d FROM (
                SELECT user_id, date FROM log_standard_early UNION ALL
                SELECT user_id, date FROM log_standard_late UNION ALL SELECT user_id, date FROM log_random)
            GROUP BY user_id)""").fetchone()[0]
    print(f"\nActive days per user, 5th/25th/50th/75th percentile: {active}")


if __name__ == "__main__":
    main()
