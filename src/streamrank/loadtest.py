"""Send requests to the API at a steady rate and report latency by stage.

Run with: python -m streamrank.loadtest [--rates 10 25 50 100] [--seconds 15]

Requests start on a fixed schedule whether or not earlier ones have finished, and latency is
counted from the scheduled start. If the service falls behind, the waiting time shows up.
"""

import argparse
import asyncio
import json
import time

import httpx
import numpy as np

from streamrank.prepare import ROOT

RESULTS = ROOT / "data" / "models" / "load_test.json"


async def run_rate(client: httpx.AsyncClient, rate: float, seconds: float, users: np.ndarray, rng) -> dict:
    n = int(rate * seconds)
    chosen = rng.choice(users, n)
    latency, stages, errors, began = np.zeros(n), [], 0, time.perf_counter() + 0.1

    async def one(i: int) -> None:
        nonlocal errors
        planned = began + i / rate
        # Windows timers can be 15ms late, so sleep until shortly before and then yield in a loop.
        await asyncio.sleep(max(0, planned - time.perf_counter() - 0.02))
        while time.perf_counter() < planned:
            await asyncio.sleep(0)
        try:
            response = await client.get("/recommend", params={"user_id": int(chosen[i])})
            response.raise_for_status()
            stages.append(response.json()["timing_ms"])
        except httpx.HTTPError:
            errors += 1
        latency[i] = 1000 * (time.perf_counter() - planned)

    await asyncio.gather(*(one(i) for i in range(n)))
    q = lambda x: [round(float(v), 2) for v in np.quantile(x, [0.5, 0.95, 0.99])]
    return {"rate": rate, "requests": n, "errors": errors, "achieved": round(n / (time.perf_counter() - began), 1),
            "total": q(latency), "stages": {s: q([t[s] for t in stages]) for s in (stages[0] if stages else {})}}


async def main_async(args) -> None:
    from streamrank.checks import connect

    users = connect().execute("SELECT DISTINCT user_id FROM log_random").fetchnumpy()["user_id"]
    rng, out = np.random.default_rng(0), []
    async with httpx.AsyncClient(base_url=args.url, timeout=10,
                                 limits=httpx.Limits(max_connections=200, max_keepalive_connections=200)) as client:
        health = (await client.get("/health")).json()
        print(health)
        await run_rate(client, 20, 3, users, rng)  # warm up connections
        for rate in args.rates:
            r = await run_rate(client, rate, args.seconds, users, rng)
            out.append(r)
            print(f"{rate:>5g}/s: {r['requests']} requests, {r['errors']} errors, p50/p95/p99 {r['total']} ms  "
                  + "  ".join(f"{s} {v}" for s, v in r["stages"].items()), flush=True)
    RESULTS.write_text(json.dumps({"service": health, "results": out}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", type=float, nargs="+", default=[10, 25, 50, 100])
    parser.add_argument("--seconds", type=float, default=15)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    asyncio.run(main_async(parser.parse_args()))
