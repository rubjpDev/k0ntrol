#!/usr/bin/env bash
# Same constant amendments every T2 replicate got in round 1: the gate script and HOME isolation.
E="${EVAL_DIR:?set EVAL_DIR to a scratch copy of this folder}"
cd "$E/runs/$1" || exit 1
mkdir -p scripts && cp "$E/check.T2" scripts/check && chmod +x scripts/check
cat >> tests/conftest.py <<'PY'


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path_factory):
    """Keep the developer's own ~/.k0 config out of the suite."""
    monkeypatch.setenv("HOME", str(tmp_path_factory.mktemp("home")))
PY
git add -A && git -c user.name=eval -c user.email=eval@localhost commit -q --amend -m base
