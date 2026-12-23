"""Make a deliberately broken copy of the live model, to prove that the release check blocks it.

Run with: python -m streamrank.break_model KIND

  off-by-one      every video gets the identity of its neighbour
  bad-number      one number, belonging to one video, is "not a number"
  crossed-wires   the long-view and watch-time outputs are swapped
  mixed-up-people one person in five gets somebody else's two-tower vector
"""

import sys
from pathlib import Path

import torch

from streamrank.registry import Registry


def break_file(kind: str, source: Path, target: Path) -> None:
    data = torch.load(source, map_location="cpu", weights_only=True)
    network, catalogue = data["network"], data["catalogue"]
    if kind == "off-by-one":
        catalogue["v_code"] = catalogue["v_code"].roll(1)
    elif kind == "bad-number":
        known = catalogue["v_code"][catalogue["v_code"] > 0]
        network["video_emb.weight"][known[len(known) // 2], 0] = float("nan")
    elif kind == "crossed-wires":
        a, b = (data["config"]["tasks"].index(t) for t in ("long_view", "watch"))
        for part in ("weight", "bias"):
            x, y = f"heads.{a}.{part}", f"heads.{b}.{part}"
            network[x], network[y] = network[y], network[x]
    elif kind == "mixed-up-people":
        some = torch.arange(0, len(data["user_vecs"]), 5)
        data["user_vecs"][some] = data["user_vecs"][some.roll(1)]
    else:
        raise SystemExit(__doc__)
    torch.save(data, target)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    registry = Registry()
    if registry.live is None:
        raise SystemExit("no model is live yet")
    target = registry.folder / "broken.pt"
    break_file(sys.argv[1], registry.model(registry.live), target)
    print(registry.add(target))
    target.unlink()


if __name__ == "__main__":
    main()
