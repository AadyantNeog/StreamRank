"""Keep every model version, and decide which one is live.

  python -m streamrank.registry list
  python -m streamrank.registry add [FILE]      copy a built model in and index its videos
  python -m streamrank.registry shadow VERSION  run it next to the live model, unseen by users ("off" stops it)
  python -m streamrank.registry promote VERSION make it live. Needs a passed check (streamrank.release_check)
  python -m streamrank.registry rollback        go back to the version that was live before

The API notices changes within a few seconds and switches without a restart.
"""

import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from streamrank.bundle import PATH, index, version
from streamrank.prepare import ROOT

FOLDER = ROOT / "data" / "models" / "registry"
RULES = 2  # raise this whenever release_check gets stricter, so that older passes no longer count


class Registry:
    def __init__(self, folder: Path = FOLDER):
        self.folder = folder
        self.file = folder / "state.json"

    def state(self) -> dict:
        """`stack` lists the versions that went live, newest last. The last one is live now."""
        if not self.file.exists():
            return {"stack": [], "shadow": None, "log": []}
        return json.loads(self.file.read_text(encoding="utf-8"))

    def _save(self, state: dict, action: str, name: str | None) -> None:
        state["log"].append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "action": action, "version": name})
        self.folder.mkdir(parents=True, exist_ok=True)
        # Write a new file and swap it in, so the API never reads half a file.
        new = self.file.with_suffix(".new")
        new.write_text(json.dumps(state, indent=1), encoding="utf-8")
        for attempt in range(50):
            try:
                os.replace(new, self.file)
                return
            except PermissionError:  # Windows refuses while someone is reading the file
                time.sleep(0.02)
        raise RuntimeError(f"could not update {self.file}")

    @property
    def live(self) -> str | None:
        stack = self.state()["stack"]
        return stack[-1] if stack else None

    def model(self, name: str) -> Path:
        path = self.folder / name / "service.pt"
        if not path.exists():
            raise ValueError(f"unknown version {name}")
        if version(path) != name:
            raise ValueError(f"the file of version {name} has changed since it was added")
        return path

    def check_file(self, name: str) -> Path:
        return self.folder / name / "check.json"

    def add(self, source: Path, indexer=index) -> str:
        name = version(source)
        target = self.folder / name / "service.pt"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            self._save(self.state(), "add", name)
        indexer(target)
        return name

    def set_shadow(self, name: str | None) -> None:
        state = self.state()
        if name is not None:
            self.model(name)
            if name == self.live:
                raise ValueError(f"{name} is already live")
        state["shadow"] = name
        self._save(state, "shadow", name)

    def promote(self, name: str) -> None:
        state = self.state()
        self.model(name)
        if name == self.live:
            raise ValueError(f"{name} is already live")
        file = self.check_file(name)
        if not file.exists():
            raise ValueError(f"{name} has not been checked. Run: python -m streamrank.release_check {name}")
        check = json.loads(file.read_text(encoding="utf-8"))
        if not check["passed"]:
            raise ValueError(f"{name} failed its check: " + ", ".join(c["name"] for c in check["checks"] if not c["passed"]))
        if check.get("rules") != RULES:
            raise ValueError(f"{name} was checked with older rules. Check it again")
        if check["against"] != self.live:
            raise ValueError(f"{name} was checked against {check['against']}, but {self.live} is live now. Check it again")
        state["stack"].append(name)
        if state["shadow"] == name:
            state["shadow"] = None
        self._save(state, "promote", name)

    def rollback(self) -> str:
        state = self.state()
        if len(state["stack"]) < 2:
            raise ValueError("there is no earlier version to go back to")
        state["stack"].pop()
        self.model(state["stack"][-1])
        self._save(state, "rollback", state["stack"][-1])
        return state["stack"][-1]


def main() -> None:
    registry, args = Registry(), sys.argv[1:]
    try:
        match args:
            case ["list"]:
                state = registry.state()
                for folder in sorted(registry.folder.glob("*/service.pt"), key=lambda p: p.stat().st_mtime):
                    name = folder.parent.name
                    file = registry.check_file(name)
                    checked = "not checked" if not file.exists() else (
                        "passed" if json.loads(file.read_text(encoding="utf-8"))["passed"] else "BLOCKED")
                    role = "live" if name == registry.live else "shadow" if name == state["shadow"] else ""
                    print(f"{name}  {checked:12} {role}")
            case ["add", *rest]:
                print("added", registry.add(Path(rest[0]) if rest else PATH))
            case ["shadow", name]:
                registry.set_shadow(None if name == "off" else name)
            case ["promote", name]:
                registry.promote(name)
                print(name, "is live")
            case ["rollback"]:
                print(registry.rollback(), "is live again")
            case _:
                raise SystemExit(__doc__)
    except ValueError as e:
        raise SystemExit(f"Refused: {e}")


if __name__ == "__main__":
    main()
