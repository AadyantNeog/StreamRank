"""Run the whole system with one command.

  python -m streamrank.demo [--no-browser] [--port 8000]

The first run downloads KuaiRand-Pure (47MB), streams 2.6 million events into the live features,
trains both models, runs the release check and puts the model live. That takes several minutes.
Later runs skip whatever is already done. Docker must be running.
"""

import argparse
import hashlib
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import webbrowser

from streamrank.prepare import OUT, RAW, ROOT, TABLES, prepare

DATA_URL = "https://zenodo.org/records/10439422/files/KuaiRand-Pure.tar.gz"
DATA_MD5 = "0820331067a3784d9691136f772b35a7"


def step(text: str) -> None:
    print(f"\n== {text}", flush=True)


def wait_for(name: str, ready, seconds: int = 90) -> None:
    end = time.monotonic() + seconds
    while True:
        try:
            if ready():
                return
        except Exception as e:
            if time.monotonic() > end:
                raise SystemExit(f"{name} did not start within {seconds} seconds: {e}")
        time.sleep(1)


def start_services() -> None:
    try:
        ok = subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    except FileNotFoundError:
        raise SystemExit("Docker is not installed. Get it from https://docs.docker.com/get-docker/")
    if not ok:
        raise SystemExit("Docker is installed but not running. Start Docker Desktop, then try again.")
    if subprocess.run(["docker", "compose", "up", "-d"], cwd=ROOT).returncode:
        raise SystemExit("The services could not start. See the message above.")
    from qdrant_client import QdrantClient

    from streamrank.online import connect_redis
    from streamrank.stream import create_topics

    wait_for("Redis", lambda: connect_redis().ping())
    wait_for("Qdrant", lambda: QdrantClient("127.0.0.1", port=6333, timeout=5).get_collections() is not None)
    wait_for("Redpanda", lambda: create_topics() is None)


def get_data() -> None:
    if all((OUT / f"{t}.parquet").exists() for t in TABLES):
        print("already prepared")
        return
    if not all((RAW / f).exists() for f in TABLES.values()):
        archive = ROOT / "data" / "archives" / "KuaiRand-Pure.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        if not archive.exists():
            print(f"downloading {DATA_URL} (47MB)", flush=True)
            partial = archive.with_suffix(".partial")
            urllib.request.urlretrieve(DATA_URL, partial)
            partial.replace(archive)
        if hashlib.md5(archive.read_bytes()).hexdigest() != DATA_MD5:
            raise SystemExit(f"{archive} is damaged. Delete it and try again.")
        with tarfile.open(archive) as tar:
            tar.extractall(RAW.parents[1], filter="data")
        (RAW.parents[1] / "KuaiRand-Pure").rename(RAW.parent)
    prepare()


def fill_live_features() -> None:
    from confluent_kafka import Consumer, TopicPartition

    from streamrank.checks import connect
    from streamrank.online import OnlineStore, connect_redis
    from streamrank.stream import BROKER, EVENTS, consume, replay

    store = OnlineStore(connect_redis())
    last_day = connect().execute("SELECT max(date) FROM log_random").fetchone()[0]
    stats = store.load_stats()
    if stats and stats[0] >= last_day:
        print("already filled")
        return
    probe = Consumer({"bootstrap.servers": BROKER, "group.id": "streamrank-demo"})
    sent = sum(probe.get_watermark_offsets(TopicPartition(EVENTS, p), timeout=10)[1] for p in range(4))
    probe.close()
    if sent == 0:
        replay(last_day, late=0.01, duplicates=0.01)
    ids = connect().execute("SELECT video_id FROM videos ORDER BY 1").fetchnumpy()["video_id"]
    consume(store, ids, stop_when_idle=True)


def put_model_live() -> None:
    from streamrank.bundle import PATH, build, index
    from streamrank.registry import Registry

    registry = Registry()
    if registry.live:
        index(registry.model(registry.live))  # does nothing if its videos are already there
        print(f"{registry.live} is live")
        return
    if not PATH.exists():
        build()
    name = registry.add(PATH)
    if subprocess.run([sys.executable, "-m", "streamrank.release_check", name]).returncode:
        raise SystemExit("The model did not pass its release check, so it was not put live.")
    registry.promote(name)


def serve(port: int, browser: bool) -> None:
    import httpx

    url = f"http://127.0.0.1:{port}"

    def open_page():
        wait_for("The API", lambda: httpx.get(f"{url}/health", timeout=2).status_code == 200)
        print(f"\nReady: {url}\nPress Ctrl+C to stop the API. Stop the other services with: docker compose stop", flush=True)
        if browser:
            webbrowser.open(url)

    threading.Thread(target=open_page, daemon=True).start()
    try:
        subprocess.run([sys.executable, "-m", "uvicorn", "streamrank.service:app", "--port", str(port),
                        "--no-access-log", "--log-level", "warning"])
    except KeyboardInterrupt:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    for text, action in (("Starting Redis, Qdrant and Redpanda", start_services), ("Getting the data", get_data),
                         ("Filling the live features", fill_live_features), ("Putting a model live", put_model_live)):
        step(text)
        action()
    step(f"Starting the API (set-up took {time.monotonic() - start:.0f}s)")
    serve(args.port, not args.no_browser)


if __name__ == "__main__":
    main()
