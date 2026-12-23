"""Live features in Redis.

What is stored (all keys start with a prefix, so tests and datasets stay apart):
  hist:{user}    sorted set of long-viewed videos, scored by the time of the FIRST long view
  seen:{user}    set of every video shown to the user
  shown:{date}, good:{date}   impressions and long views per video that day (random ones left out)
  dedupe:{date}  events already applied, so a repeated event changes nothing
  stats          the current video statistics, as one block of numbers

The definitions match `FeatureStore`, which training uses. Late events need no special care:
the first long view keeps the earliest time, and daily counts go to the day the event happened.
"""

import numpy as np
import redis

from streamrank.data import video_stats

DEDUPE_SECONDS = 7 * 86_400


def connect_redis() -> redis.Redis:
    # Not "localhost": Windows tries IPv6 first, and each new connection can then stall for 2 seconds.
    return redis.Redis(host="127.0.0.1")


# One event is applied completely or not at all, and only once.
APPLY_EVENT = """
if redis.call('SADD', KEYS[1], ARGV[1]) == 0 then return 0 end
redis.call('EXPIRE', KEYS[1], ARGV[6])
redis.call('SADD', KEYS[2], ARGV[2])
if ARGV[4] == '1' then redis.call('ZADD', KEYS[3], 'LT', ARGV[3], string.format('%010d', ARGV[2])) end
if ARGV[5] ~= '-1' then
  redis.call('HINCRBY', KEYS[4], ARGV[2], 1)
  if ARGV[5] == '1' then redis.call('HINCRBY', KEYS[5], ARGV[2], 1) end
end
return 1
"""


class OnlineStore:
    def __init__(self, client: redis.Redis, prefix: str = "pure"):
        self.redis, self.prefix = client, prefix
        self.script = client.register_script(APPLY_EVENT)

    def key(self, name: str, part="") -> str:
        return f"{self.prefix}:{name}:{part}" if part != "" else f"{self.prefix}:{name}"

    def apply(self, events: list[dict]) -> int:
        """Apply a batch of events. Returns how many were new."""
        pipe = self.redis.pipeline(transaction=False)
        for e in events:
            user, video, date = e["user_id"], e["video_id"], e["date"]
            self.script(
                keys=[self.key("dedupe", date), self.key("seen", user), self.key("hist", user),
                      self.key("shown", date), self.key("good", date)],
                args=[f"{user}:{video}:{e['time_ms']}", video, e["time_ms"],
                      int(e["long_view"] == 1 and e["duration_ms"] > 0),
                      -1 if e["is_rand"] else e["long_view"], DEDUPE_SECONDS],
                client=pipe,
            )
        return sum(pipe.execute())

    def history(self, user_id: int, length: int, before_ms: int | None = None) -> list[int]:
        """The user's latest long-viewed videos, newest first, strictly before `before_ms`."""
        newest = "+inf" if before_ms is None else f"({before_ms}"
        rows = self.redis.zrevrangebyscore(self.key("hist", user_id), newest, "-inf", start=0, num=length)
        return [int(v) for v in rows]

    def unseen(self, user_id: int, video_ids: np.ndarray) -> np.ndarray:
        """True for each video the user has not been shown."""
        if not len(video_ids):
            return np.zeros(0, bool)
        return ~np.array(self.redis.smismember(self.key("seen", user_id), video_ids.tolist()), dtype=bool)

    def compute_stats(self, video_ids: np.ndarray, date: int) -> np.ndarray:
        """Video statistics as known at the start of `date`, from the daily counts."""
        totals = np.zeros((2, len(video_ids)))
        for row, name in enumerate(("shown", "good")):
            for key in self.redis.scan_iter(match=self.key(name, "*"), count=1000):
                if int(key.decode().rsplit(":", 1)[1]) < date:
                    counts = self.redis.hgetall(key)
                    ids = np.fromiter((int(k) for k in counts), np.int64, len(counts))
                    values = np.fromiter((int(v) for v in counts.values()), np.float64, len(counts))
                    totals[row, np.searchsorted(video_ids, ids)] += values
        return video_stats(totals[0], totals[1])

    def publish_stats(self, video_ids: np.ndarray, date: int) -> None:
        data = self.compute_stats(video_ids, date).tobytes()
        self.redis.hset(self.key("stats"), mapping={"date": date, "data": data})

    def load_stats(self) -> tuple[int, np.ndarray] | None:
        date, data = self.redis.hmget(self.key("stats"), "date", "data")
        return None if data is None else (int(date), np.frombuffer(data, np.float32).reshape(-1, 3))

    def clear(self) -> None:
        """Delete everything under this prefix."""
        for key in self.redis.scan_iter(match=f"{self.prefix}:*", count=5000):
            self.redis.unlink(key)
