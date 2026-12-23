import json

import pytest

from streamrank.registry import RULES, Registry


@pytest.fixture
def registry(tmp_path):
    return Registry(tmp_path / "registry")


def add(registry, tmp_path, text):
    source = tmp_path / "built.pt"
    source.write_text(text)
    return registry.add(source, indexer=lambda path: None)


def approve(registry, name, passed=True, rules=RULES):
    checks = [{"name": "quality", "passed": passed}]
    registry.check_file(name).write_text(json.dumps({"passed": passed, "against": registry.live, "rules": rules, "checks": checks}))


def test_promote_and_roll_back(registry, tmp_path):
    a, b = add(registry, tmp_path, "a"), add(registry, tmp_path, "b")
    assert registry.live is None
    for name in (a, b):
        approve(registry, name)
        registry.promote(name)
        assert registry.live == name
    assert registry.rollback() == a == registry.live
    with pytest.raises(ValueError, match="no earlier version"):
        registry.rollback()
    assert [e["action"] for e in registry.state()["log"]] == ["add", "add", "promote", "promote", "rollback"]


def test_unchecked_failed_and_outdated_versions_are_refused(registry, tmp_path):
    a, b, c = (add(registry, tmp_path, t) for t in "abc")
    with pytest.raises(ValueError, match="has not been checked"):
        registry.promote(a)
    approve(registry, a, passed=False)
    with pytest.raises(ValueError, match="failed its check: quality"):
        registry.promote(a)
    approve(registry, b, rules=RULES - 1)
    with pytest.raises(ValueError, match="older rules"):
        registry.promote(b)
    approve(registry, b)
    approve(registry, c)
    registry.promote(b)
    with pytest.raises(ValueError, match="Check it again"):  # c was compared with what was live before b
        registry.promote(c)
    assert registry.live == b


def test_changed_and_unknown_files_are_refused(registry, tmp_path):
    a = add(registry, tmp_path, "a")
    approve(registry, a)
    registry.model(a).write_text("tampered")
    with pytest.raises(ValueError, match="has changed"):
        registry.promote(a)
    with pytest.raises(ValueError, match="unknown version"):
        registry.set_shadow("nope")


def test_promoting_the_shadow_ends_its_shadow_run(registry, tmp_path):
    a, b = add(registry, tmp_path, "a"), add(registry, tmp_path, "b")
    approve(registry, a)
    registry.promote(a)
    with pytest.raises(ValueError, match="already live"):
        registry.set_shadow(a)
    registry.set_shadow(b)
    assert registry.state()["shadow"] == b
    approve(registry, b)
    registry.promote(b)
    assert registry.state()["shadow"] is None
