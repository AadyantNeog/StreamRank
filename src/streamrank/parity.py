"""Check that the live system's features and scores equal the offline ones.

Run with: python -m streamrank.parity [--samples 20000]
Run it after `streamrank.stream replay` and `consume` have finished. Offline values come from
the prepared tables, which never went through the stream.
"""

import argparse

import numpy as np
import torch

from streamrank.bundle import Bundle
from streamrank.checks import connect
from streamrank.data import create_all_events
from streamrank.online import OnlineStore, connect_redis
from streamrank.ranker import FeatureStore, Ranker
from streamrank.stream import EVENTS, FIELDS, HISTORY, read_history

TOLERANCE = 1e-4  # for scores, which use rounded arithmetic. Histories must match exactly.


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=20_000)
    parser.add_argument("--prefix", default="pure")
    args = parser.parse_args()
    n = args.samples
    con, bundle, online = connect(), Bundle(), OnlineStore(connect_redis(), args.prefix)
    table = create_all_events(con)
    offline = FeatureStore(con, bundle.config, "cpu", bundle.catalogue, events=table)
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= bool(passed)
        print(f"{'PASS' if passed else 'FAIL'}  {name}: {detail}")

    # 1. The history files hold exactly the logged events.
    view, columns = read_history(con, HISTORY / online.prefix / EVENTS), ", ".join(FIELDS)
    missing, extra = (con.execute(
        f"SELECT count(*) FROM (SELECT {columns} FROM {a} EXCEPT ALL SELECT {columns} FROM {b})").fetchone()[0]
        for a, b in ((table, view), (view, table)))
    total = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    check("history files", missing == extra == 0, f"{total:,} events, {missing} missing, {extra} extra")

    # 2. User histories at the moment of randomly chosen impressions, across the whole month.
    sample = con.execute(f"""SELECT user_id, video_id, time_ms, date FROM {table}
                             ORDER BY hash(user_id, video_id, time_ms, 'parity') LIMIT {n}""").fetchnumpy()
    user_rows = np.searchsorted(offline.user_ids, sample["user_id"])
    index = offline.history_rows(user_rows, sample["time_ms"])
    histories, wrong, empty = [], 0, 0
    for user, t, rows in zip(sample["user_id"].tolist(), sample["time_ms"].tolist(), index):
        live = online.history(user, bundle.config.history, t)
        wrong += live != offline.pos_video[rows[rows >= 0]].tolist()
        empty += not live
        histories.append(live)
    check("user histories", wrong == 0, f"{n:,} moments, {wrong} different ({empty:,} had no history yet)")

    # 3. Video statistics as known at the start of every day.
    stats = np.stack([online.compute_stats(offline.video_ids, int(d)) for d in offline.dates])
    gap = np.abs(stats - offline.stats.numpy()).max()
    check("video statistics", gap < 1e-6, f"{stats.size:,} values over {len(offline.dates)} days, largest gap {gap:.1e}")
    date, published = online.load_stats()
    day = np.searchsorted(offline.dates, date)
    check("published statistics", (published == stats[day]).all(), f"as of {date}")

    # 4. The same model gives the same score with either set of features.
    few = slice(0, 2000)
    p = Ranker(bundle.network, offline, bundle.config.tasks, 0.0, 1.0).predict(
        *(sample[c][few] for c in ("user_id", "video_id", "time_ms", "date")))["long_view"]
    videos, days = np.searchsorted(offline.video_ids, sample["video_id"]), np.searchsorted(offline.dates, sample["date"])
    live = np.array([
        bundle.long_view_logits(int(user_rows[i]), videos[i:i + 1],
                                np.searchsorted(offline.video_ids, histories[i]), stats[days[i], videos[i:i + 1]])[0]
        for i in range(len(p))])
    gap = np.abs(1 / (1 + np.exp(-live.astype(float))) - p).max()
    check("ranker scores", gap < TOLERANCE, f"{len(p):,} impressions, largest gap in probability {gap:.1e}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
