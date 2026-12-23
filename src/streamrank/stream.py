"""Send logged events through Redpanda, and turn them into live features and history files.

  python -m streamrank.stream replay [--until 20220428] [--late 0.01] [--duplicates 0.01]
  python -m streamrank.stream consume [--stop-when-idle]

The replay sends events in time order. It can also deliver some late (by up to 10 minutes) and
some twice, because real event streams do both.

The consumer updates Redis and writes Parquet, and only then marks events as done. After a
crash some events are processed again: Redis ignores repeats, and `read_history` removes them.
"""

import argparse
import json
import time
from pathlib import Path

import duckdb
import numpy as np
from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from streamrank.checks import connect
from streamrank.data import create_all_events
from streamrank.online import OnlineStore, connect_redis
from streamrank.prepare import ROOT, _sql

BROKER = "127.0.0.1:19092"
EVENTS, IMPRESSIONS, SHADOW = "events", "impressions", "shadow"
TOPICS = (EVENTS, IMPRESSIONS, SHADOW)
HISTORY = ROOT / "data" / "stream"
FIELDS = ("user_id", "video_id", "date", "time_ms", "tab", "is_click", "long_view", "play_time_ms",
          "duration_ms", "is_rand")
MAX_DELAY_MS = 600_000


def create_topics() -> None:
    admin = AdminClient({"bootstrap.servers": BROKER})
    existing = admin.list_topics(timeout=10).topics
    new = [NewTopic(t, num_partitions=4, replication_factor=1) for t in TOPICS if t not in existing]
    for future in admin.create_topics(new).values() if new else ():
        future.result()


def delivery_order(con: duckdb.DuckDBPyConnection, until: int, late: float, duplicates: float):
    """Every event up to a date in the order it is delivered, including late and repeated ones."""
    source = create_all_events(con)
    columns = ", ".join(FIELDS)
    chance = "(hash(user_id, video_id, time_ms, {}) % 1000000) / 1e6"
    return con.execute(f"""
        WITH e AS (SELECT {columns} FROM {source} WHERE date <= {until}),
        sent AS (
            SELECT *, time_ms + CASE WHEN {chance.format(1)} < {late}
                                THEN {chance.format(2)} * {MAX_DELAY_MS} ELSE 0 END AS arrives FROM e
            UNION ALL
            SELECT *, time_ms + {chance.format(3)} * {MAX_DELAY_MS} FROM e WHERE {chance.format(4)} < {duplicates})
        SELECT {columns} FROM sent ORDER BY arrives, user_id, video_id""")


def replay(until: int, late: float, duplicates: float) -> int:
    create_topics()
    producer = Producer({"bootstrap.servers": BROKER, "linger.ms": 20, "compression.type": "lz4",
                         "enable.idempotence": True, "queue.buffering.max.messages": 500_000})
    failed, sent, start = [], 0, time.perf_counter()

    def delivered(error, message):
        if error:
            failed.append(error)

    rows = delivery_order(connect(), until, late, duplicates)
    while batch := rows.fetchmany(20_000):
        for row in batch:
            # Same user, same partition: one user's events stay in order.
            while True:
                try:
                    producer.produce(EVENTS, json.dumps(dict(zip(FIELDS, row))), key=str(row[0]), on_delivery=delivered)
                    break
                except BufferError:
                    producer.poll(0.1)
        producer.poll(0)
        sent += len(batch)
    producer.flush()
    if failed:
        raise KafkaException(failed[0])
    print(f"sent {sent:,} events in {time.perf_counter() - start:.0f}s")
    return sent


class HistoryWriter:
    """Collects rows and writes them as Parquet files. A file appears only once it is complete."""

    def __init__(self, folder: Path):
        self.folder, self.rows = folder, []
        folder.mkdir(parents=True, exist_ok=True)

    def flush(self) -> None:
        if not self.rows:
            return
        name = f"part-{time.time_ns()}"
        lines, target = self.folder / f"{name}.tmp", self.folder / f"{name}.parquet"
        lines.write_text("\n".join(json.dumps(r) for r in self.rows), encoding="utf-8")
        partial = self.folder / f"{name}.partial"
        with duckdb.connect() as con:
            con.execute(f"""COPY (SELECT * FROM read_json('{_sql(lines)}', format='newline_delimited'))
                            TO '{_sql(partial)}' (FORMAT parquet)""")
        partial.rename(target)
        lines.unlink()
        self.rows = []


def read_history(con: duckdb.DuckDBPyConnection, folder: Path, name: str = "history") -> str:
    """A view of the streamed events with repeats removed, like the prepared tables."""
    con.execute(f"""CREATE OR REPLACE TEMP VIEW {name} AS
        SELECT {', '.join(FIELDS)} FROM '{_sql(folder)}/*.parquet'
        QUALIFY row_number() OVER (PARTITION BY user_id, video_id, time_ms ORDER BY play_time_ms DESC) = 1""")
    return name


def consume(store: OnlineStore, video_ids: np.ndarray, stop_when_idle: bool, flush_rows: int = 100_000) -> dict:
    create_topics()
    consumer = Consumer({"bootstrap.servers": BROKER, "group.id": f"streamrank-{store.prefix}",
                         "auto.offset.reset": "earliest", "enable.auto.commit": False,
                         "enable.partition.eof": False})
    consumer.subscribe(list(TOPICS))
    writers = {t: HistoryWriter(HISTORY / store.prefix / t) for t in TOPICS}
    count, new, today, start, idle_since, last_flush = 0, 0, 0, None, time.monotonic(), time.monotonic()
    busy, received = 0.0, 0

    def finish_batch():
        nonlocal last_flush
        for writer in writers.values():
            writer.flush()
        if today:
            store.publish_stats(video_ids, today)
        try:
            consumer.commit(asynchronous=False)  # only now, when everything above is safely stored
        except KafkaException as e:
            if e.args[0].name() != "_NO_OFFSET":
                raise
        last_flush = time.monotonic()

    try:
        while True:
            messages = consumer.consume(5000, timeout=0.5)
            now = time.monotonic()
            events = []
            for m in messages:
                if m.error():
                    raise KafkaException(m.error())
                row = json.loads(m.value())
                writers[m.topic()].rows.append(row)
                if m.topic() == EVENTS:
                    events.append(row)
            if events:
                start = start or time.perf_counter()
                new += store.apply(events)
                count += len(events)
                today = max(today, max(e["date"] for e in events))
                busy = time.perf_counter() - start
            if messages:
                idle_since, received = now, received + len(messages)
            waiting = sum(len(w.rows) for w in writers.values())
            if waiting >= flush_rows or (waiting and now - last_flush > 5):
                finish_batch()
            if stop_when_idle and received and now - idle_since > 5:
                break
    except KeyboardInterrupt:
        pass
    finally:
        finish_batch()
        consumer.close()
    result = {"events": count, "new": new, "other": received - count, "seconds": round(busy, 1)}
    print(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    r = steps.add_parser("replay")
    r.add_argument("--until", type=int, default=20220508)
    r.add_argument("--late", type=float, default=0.01)
    r.add_argument("--duplicates", type=float, default=0.01)
    c = steps.add_parser("consume")
    c.add_argument("--stop-when-idle", action="store_true")
    c.add_argument("--prefix", default="pure", help="separate copy of the features, history and progress")
    args = parser.parse_args()
    if args.step == "replay":
        replay(args.until, args.late, args.duplicates)
    else:
        ids = connect().execute("SELECT video_id FROM videos ORDER BY 1").fetchnumpy()["video_id"]
        consume(OnlineStore(connect_redis(), args.prefix), ids, args.stop_when_idle)


if __name__ == "__main__":
    main()
