"""Operator authorization for shared simulator pause, resume, and reset.

The live exhibit API must not pause, unpause, kill motion runners, or reboot
the simulator for a caller who does not present the operator credential, or
for a session that does not own the active run. Those actions must follow a
lookup that still says this same session owns that run. A later lookup that
disagrees must not be what the action applies.

Run:
  python -m pytest tests/regression/test_sim_control_authorization.py -q

Not covered here:
- ProductSession.pause is not called by the HTTP app. The pause route calls
  SimControl.pause directly.
- Offline /api/run/resume returns without touching the simulator or run lock.
- /api/run/command, /api/game/command, and the heartbeat routes write a
  per-run file and do not pause, kill, or reboot containers.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
from dataclasses import dataclass, replace
from types import SimpleNamespace

from fastapi.testclient import TestClient

# Placeholder only. The suite sets KOTOBA_OPERATOR_TOKEN to this value.
OPERATOR_TOKEN_PLACEHOLDER = "operator-token-placeholder"
OPERATOR_HEADER = "x-kotoba-operator"
ACTIVE_RUN = "active-run"
MUTATING = {"pause", "unpause", "rm", "kill", "stop", "restart", "run"}

DOCKER_STUB = """#!/usr/bin/env python3
import json, os, sys, time
log = os.environ.get("KOTOBA_DOCKER_LOG", "")
argv = sys.argv[1:]
if log:
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(argv) + "\\n")
if not argv:
    sys.exit(0)
cmd = argv[0]
if cmd == "ps":
    if "-aq" in argv or "-q" in argv:
        print("kotoba-runner-1")
    else:
        print("kotoba-mujoco")
        print("kotoba-ctl")
        print("kotoba-stand")
        print("kotoba-live")
    sys.exit(0)
if cmd == "logs":
    # SimControl.restart waits until docker logs emits this line.
    print("Entered motion [ passive ]")
    sys.exit(0)
if cmd == "run" and "kotoba-stand" in argv:
    runtime = os.environ.get("KOTOBA_RUNTIME_DIR", "")
    if runtime:
        path = os.path.join(runtime, "boot-ready.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                {"standing": True, "boot_nonce": "stub-boot", "verified_at": time.time()},
                fh,
            )
sys.exit(0)
"""


@dataclass(frozen=True)
class Get:
    key: object
    phase: str | None
    run_id: str | None
    diverged: bool


@dataclass(frozen=True)
class Scan:
    snapshot: tuple
    diverged: bool


class ObservedRounds(dict):
    """Records round lookups. A second lookup can disagree with the stored round."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = []
        self.counts = {}
        self.diverge_on_reread = False
        self.diverge_on_rescan = False
        self.scan_count = 0
        self.actor_id = None

    def reset_log(self):
        self.events.clear()
        self.counts.clear()
        self.scan_count = 0

    def __getitem__(self, key):
        if key not in self:
            self.events.append(Get(key, None, None, False))
            raise KeyError(key)
        stored = dict.__getitem__(self, key)
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        if self.diverge_on_reread and count >= 2:
            self.events.append(Get(key, "READY", None, True))
            return replace(stored, phase="READY", run_id=None)
        self.events.append(Get(key, stored.phase, stored.run_id, False))
        return stored

    def get(self, key, default=None):
        if key not in self:
            self.events.append(Get(key, None, None, False))
            return default
        return self[key]

    def items(self):
        self.scan_count += 1
        snapshot = tuple(
            (key, value.phase, value.run_id) for key, value in dict.items(self)
        )
        diverged = False
        if self.diverge_on_rescan and self.scan_count >= 2:
            diverged = True
            rewritten = []
            planted = False
            for key, phase, run_id in snapshot:
                if key != self.actor_id and not planted:
                    rewritten.append((key, "RUNNING", "other-run"))
                    planted = True
                else:
                    rewritten.append((key, phase, run_id))
            if not planted:
                rewritten.append(("other-session", "RUNNING", "other-run"))
            snapshot = tuple(rewritten)
        self.events.append(Scan(snapshot, diverged))
        if not diverged:
            return list(dict.items(self))
        rows = []
        for key, phase, run_id in snapshot:
            if key in self:
                base = dict.__getitem__(self, key)
                rows.append((key, replace(base, phase=phase, run_id=run_id)))
            else:
                rows.append((key, SimpleNamespace(phase=phase, run_id=run_id)))
        return rows


def _stored(rounds, key):
    return dict.__getitem__(rounds, key)


def _mutations(log_path):
    if not log_path.exists():
        return []
    found = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        argv = json.loads(line)
        if argv and argv[0] in MUTATING:
            found.append(argv)
    return found


def _is_destructive(cmd):
    if not cmd:
        return False
    exe = os.path.basename(str(cmd[0]))
    if exe == "docker":
        return len(cmd) > 1 and cmd[1] in MUTATING
    if exe == "bash" and len(cmd) >= 3 and cmd[1] == "-c":
        script = cmd[2]
        return any(
            token in script
            for token in (
                "docker pause",
                "docker unpause",
                "docker rm",
                "docker run",
                "docker kill",
                "docker stop",
                "docker restart",
            )
        )
    return False


def _confirmed_owner(events, session_id, run_id):
    last = None
    for event in events:
        if isinstance(event, Get) and event.key == session_id:
            last = event
        elif isinstance(event, Scan):
            for key, phase, seen_run in event.snapshot:
                if key == session_id:
                    last = Get(key, phase, seen_run, event.diverged)
    if last is None or last.diverged:
        return False
    return last.phase == "RUNNING" and last.run_id == run_id


def _reset_denied_by_reread(events, actor_id):
    last_scan = None
    for event in events:
        if isinstance(event, Scan):
            last_scan = event
    if last_scan is None or not last_scan.diverged:
        return False
    return any(
        key != actor_id and phase == "RUNNING"
        for key, phase, _run_id in last_scan.snapshot
    )


def _world(session, rounds):
    return {
        "admission": session._admission_open,
        "lock": session.run_lock,
        "latest": session._latest_spec_session,
        "rounds": {
            key: (value.phase, value.run_id, value.round_id)
            for key, value in dict.items(rounds)
        },
    }


def _load(monkeypatch, tmp_path, *, offline, token):
    monkeypatch.setenv("KOTOBA_OFFLINE", offline)
    monkeypatch.setenv("KOTOBA_OPERATOR_TOKEN", token)
    monkeypatch.setenv("KOTOBA_SELFTEST", "0")
    monkeypatch.setenv("KOTOBA_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setenv("KOTOBA_HOME", str(tmp_path))
    monkeypatch.setenv("KOTOBA_SIM_NETWORK", "host")
    log_path = tmp_path / "docker-calls.log"
    monkeypatch.setenv("KOTOBA_DOCKER_LOG", str(log_path))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "docker"
    stub.write_text(DOCKER_STUB, encoding="utf-8")
    stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    import kotoba_api.app as app_mod

    app_mod = importlib.reload(app_mod)
    rounds = ObservedRounds(app_mod.session.rounds)
    app_mod.session.rounds = rounds
    calls = []
    real_run = subprocess.run

    def wrapped(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and _is_destructive(list(cmd)):
            calls.append((list(cmd), tuple(rounds.events)))
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", wrapped)
    client = TestClient(app_mod.app, raise_server_exceptions=False)
    return SimpleNamespace(
        app=app_mod,
        session=app_mod.session,
        rounds=rounds,
        calls=calls,
        log_path=log_path,
        client=client,
        token=token,
    )


def _arm_run(box):
    owner = box.session.create_session()
    row = _stored(box.rounds, owner)
    row.phase = "RUNNING"
    row.run_id = ACTIVE_RUN
    box.session.run_lock = True
    attacker = box.client.post("/api/sessions").json()["session_id"]
    box.rounds.reset_log()
    box.log_path.write_text("", encoding="utf-8")
    box.owner = owner
    box.attacker = attacker
    return box


def _live(monkeypatch, tmp_path, token=OPERATOR_TOKEN_PLACEHOLDER):
    return _arm_run(_load(monkeypatch, tmp_path, offline="0", token=token))


def _idle(monkeypatch, tmp_path, token=OPERATOR_TOKEN_PLACEHOLDER, offline="0"):
    box = _load(monkeypatch, tmp_path, offline=offline, token=token)
    first = box.session.create_session()
    second = box.client.post("/api/sessions").json()["session_id"]
    box.rounds.reset_log()
    box.log_path.write_text("", encoding="utf-8")
    box.first = first
    box.second = second
    return box


def _headers(token=OPERATOR_TOKEN_PLACEHOLDER):
    return {OPERATOR_HEADER: token}


def _assert_run_intact(box):
    row = _stored(box.rounds, box.owner)
    assert row.phase == "RUNNING"
    assert row.run_id == ACTIVE_RUN
    assert box.session.run_lock is True
    assert box.session._admission_open is True


def _assert_no_mutations(box):
    assert _mutations(box.log_path) == []
    assert box.calls == []


def _assert_owner_confirmed(box, session_id):
    for cmd, events in box.calls:
        assert _confirmed_owner(events, session_id, ACTIVE_RUN), cmd


def test_live_pause_without_credential_does_not_stop_the_active_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post("/api/run/pause", json={"session_id": box.owner})
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_pause_for_other_session_does_not_stop_the_active_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": box.attacker},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_pause_for_unknown_session_has_no_sim_side_effect(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": "unknown-session"},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_pause_rejects_a_mismatched_operator_credential(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": box.owner},
        headers=_headers("not-the-operator-token"),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_pause_without_configured_credential_does_not_stop_the_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path, token="")
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": box.owner},
        headers=_headers(OPERATOR_TOKEN_PLACEHOLDER),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_pause_of_the_owning_session_stops_that_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": box.owner},
        headers=_headers(),
    )
    assert response.status_code < 400, response.status_code
    _assert_owner_confirmed(box, box.owner)
    mutated = _mutations(box.log_path)
    paused = {argv[2] for argv in mutated if argv[0] == "pause" and len(argv) > 2}
    assert {"kotoba-mujoco", "kotoba-ctl"} <= paused
    assert any("kotoba-runner" in " ".join(argv) for argv in mutated) or any(
        "kotoba-runner" in " ".join(cmd) for cmd, _events in box.calls
    )
    row = _stored(box.rounds, box.owner)
    assert row.phase != "RUNNING"
    assert box.session.run_lock is False
    assert not (row.phase == "RUNNING" and box.session.run_lock is False)


def test_live_pause_reread_must_match_the_authorized_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    box.rounds.diverge_on_reread = True
    response = box.client.post(
        "/api/run/pause",
        json={"session_id": box.owner},
        headers=_headers(),
    )
    if box.calls or _mutations(box.log_path):
        assert response.status_code < 400, response.status_code
        _assert_owner_confirmed(box, box.owner)
        row = _stored(box.rounds, box.owner)
        assert row.phase != "RUNNING"
        assert row.run_id != ACTIVE_RUN or box.session.run_lock is False
        assert not (row.phase == "RUNNING" and box.session.run_lock is False)
    else:
        _assert_run_intact(box)


def test_live_resume_without_credential_does_not_unpause(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post("/api/run/resume", json={"session_id": box.owner})
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_resume_for_other_session_does_not_unpause(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/resume",
        json={"session_id": box.attacker},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_resume_for_unknown_session_has_no_sim_side_effect(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/resume",
        json={"session_id": "unknown-session"},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_resume_rejects_a_mismatched_operator_credential(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/resume",
        json={"session_id": box.owner},
        headers=_headers("not-the-operator-token"),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_resume_of_the_owning_session_unpauses(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/run/resume",
        json={"session_id": box.owner},
        headers=_headers(),
    )
    assert response.status_code < 400, response.status_code
    _assert_owner_confirmed(box, box.owner)
    unpaused = {argv[2] for argv in _mutations(box.log_path) if argv[0] == "unpause" and len(argv) > 2}
    assert {"kotoba-mujoco", "kotoba-ctl"} <= unpaused
    _assert_run_intact(box)


def test_live_resume_reread_must_match_the_authorized_run(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    box.rounds.diverge_on_reread = True
    response = box.client.post(
        "/api/run/resume",
        json={"session_id": box.owner},
        headers=_headers(),
    )
    if box.calls or _mutations(box.log_path):
        assert response.status_code < 400, response.status_code
        _assert_owner_confirmed(box, box.owner)
        _assert_run_intact(box)
    else:
        _assert_run_intact(box)


def test_live_reset_without_credential_does_not_reboot_between_rounds(tmp_path, monkeypatch):
    box = _idle(monkeypatch, tmp_path)
    before = _world(box.session, box.rounds)
    response = box.client.post("/api/round/reset", json={"session_id": box.second})
    _assert_no_mutations(box)
    assert _world(box.session, box.rounds) == before


def test_live_reset_rejects_a_mismatched_operator_credential(tmp_path, monkeypatch):
    box = _idle(monkeypatch, tmp_path)
    before = _world(box.session, box.rounds)
    response = box.client.post(
        "/api/round/reset",
        json={"session_id": box.second},
        headers=_headers("not-the-operator-token"),
    )
    _assert_no_mutations(box)
    assert _world(box.session, box.rounds) == before


def test_live_reset_for_unknown_session_has_no_sim_side_effect(tmp_path, monkeypatch):
    box = _idle(monkeypatch, tmp_path)
    before = _world(box.session, box.rounds)
    response = box.client.post(
        "/api/round/reset",
        json={"session_id": "unknown-session"},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    assert _world(box.session, box.rounds) == before


def test_live_reset_does_not_reboot_while_another_session_is_running(tmp_path, monkeypatch):
    box = _live(monkeypatch, tmp_path)
    before = _world(box.session, box.rounds)
    box.client.post("/api/round/reset", json={"session_id": box.attacker})
    _assert_no_mutations(box)
    assert _world(box.session, box.rounds) == before
    box.client.post(
        "/api/round/reset",
        json={"session_id": box.attacker},
        headers=_headers(),
    )
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_live_reset_by_operator_reboots_when_no_round_is_running(tmp_path, monkeypatch):
    box = _idle(monkeypatch, tmp_path)
    response = box.client.post(
        "/api/round/reset",
        json={"session_id": box.second},
        headers=_headers(),
    )
    assert response.status_code < 400, response.status_code
    removed = {
        argv[argv.index("-f") + 1]
        for argv in _mutations(box.log_path)
        if argv[0] == "rm" and "-f" in argv
    }
    assert {"kotoba-mujoco", "kotoba-ctl", "kotoba-stand", "kotoba-live"} <= removed


def test_live_reset_reread_that_finds_another_running_round_does_not_reboot(
    tmp_path, monkeypatch
):
    box = _idle(monkeypatch, tmp_path)
    box.rounds.diverge_on_rescan = True
    box.rounds.actor_id = box.second
    before = _world(box.session, box.rounds)
    response = box.client.post(
        "/api/round/reset",
        json={"session_id": box.second},
        headers=_headers(),
    )
    for cmd, events in box.calls:
        assert not _reset_denied_by_reread(events, box.second), cmd
    if not box.calls and not _mutations(box.log_path):
        assert _world(box.session, box.rounds) == before


def test_offline_pause_without_credential_does_not_clear_the_run_lock(tmp_path, monkeypatch):
    box = _load(monkeypatch, tmp_path, offline="1", token=OPERATOR_TOKEN_PLACEHOLDER)
    box = _arm_run(box)
    response = box.client.post("/api/run/pause", json={"session_id": box.attacker})
    _assert_no_mutations(box)
    _assert_run_intact(box)


def test_offline_reset_without_credential_does_not_replace_the_round(tmp_path, monkeypatch):
    box = _idle(monkeypatch, tmp_path, offline="1")
    before = _world(box.session, box.rounds)
    response = box.client.post("/api/round/reset", json={"session_id": box.second})
    _assert_no_mutations(box)
    assert _world(box.session, box.rounds) == before
