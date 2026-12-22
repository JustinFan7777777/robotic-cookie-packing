"""Run matched closed-loop controls or serve a blinded, recorded desktop sequence."""

import argparse
import hashlib
import json
import shlex
import subprocess
import time

import server
import transport
from ablation import COLUMNS, LIVE, LOGS, MILD, OUT, ROOT, TASKS, Script


def source(profile):
    raw = (ROOT / "simulation.py").read_bytes()
    if profile not in MILD:
        return raw
    marker = b"def install_tilt("
    assert raw.count(marker) == 1
    return raw.replace(marker, f"POSE_ERRORS.update({MILD!r})\n\n\n".encode() + marker)


def launch(run, task, seed, errors, short_pick, tilt_pick, profile):
    if profile not in MILD:
        return transport.launch(run, task, seed, errors, short_pick, tilt_pick, profile)
    assert task == "missing-columns" and not short_pick and tilt_pick == 1
    src = source(profile)
    settings = {
        "run": run,
        "task": task,
        "seed": str(seed),
        "short_pick": "0",
        "tilt_pick": "1",
        "profile": profile,
        "digest": hashlib.sha256(src).hexdigest(),
        "code": src.decode("utf-8"),
    }
    command = (
        "\n".join(f"{k}={shlex.quote(v)}" for k, v in settings.items())
        + "\n"
        + transport.REMOTE
    )
    return subprocess.Popen(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oConnectTimeout=8",
            "-oServerAliveInterval=10",
            "-oServerAliveCountMax=2",
            "a3-simulator",
            command,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=errors,
        text=True,
        bufsize=1,
    )


class Recorded(server.Console):
    def __init__(self, method, conditions):
        super().__init__()
        self.tilt = True
        self.protocol = "abl-" + method
        self.seeds, self.profiles = zip(*conditions, strict=True)
        self.sequence = [int(p != "clean") for p in self.profiles]

    def record(self, data):
        if data["kind"] == "start":
            digest = hashlib.sha256(source(data["profile"])).hexdigest()
            data = dict(
                data,
                adapter=digest,
                design=hashlib.sha256((ROOT / "ablation.py").read_bytes()).hexdigest(),
            )
        super().record(data)

    def apply_packet(self, msg):
        super().apply_packet(msg)
        if msg.get("gate") and msg["ticket"] > 14:
            self.record({"kind": "limit", "reason": "decision_budget"})
            self.stop()


class Blinded(server.Handler):
    def respond(self, value, code=200, mime="application/json"):
        if mime.startswith("text/html"):
            value = value.replace(
                b"</style>", b"#run,label:has(#seed){display:none!important}</style>"
            )
        super().respond(value, code, mime)


def history():
    """Include every closed attempt. Retry only interruptions and transport failures."""
    for trace in sorted(LOGS.glob("*/trace.jsonl")):
        with trace.open() as f:
            first = f.readline()
            if '"abl-' not in first:
                continue
            start = json.loads(first)
            rows = [json.loads(line) for line in f if line.endswith("\n")]
        status = "active"
        if rows and rows[-1]["kind"] == "closed":
            status = rows[-1]["status"]
            if any(r["kind"] == "limit" for r in rows):
                status = "limit"
        yield (
            (start["protocol"][4:], start["seed"], start["profile"]),
            status,
            trace.parent,
        )


def serve(port):
    prior = [(t, status) for t, status, _ in history() if t[0] == "skydive"]
    assert all(status != "active" for _, status in prior)
    done = [t[1:] for t, status in prior if status in {"finished", "limit"}]
    assert done == LIVE[: len(done)]
    if len(done) == len(LIVE):
        print("Desktop schedule complete.")
        return
    server.app = Recorded("skydive", LIVE[len(done) :])
    with server.Server(("127.0.0.1", port), Blinded) as httpd:
        httpd.address = f"127.0.0.1:{httpd.server_port}"
        print(
            f"{len(done)} done, {len(LIVE) - len(done)} remaining. http://{httpd.address}/?skydive",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            server.app.stop()


def single(method, seed, profile):
    script = Script(method, COLUMNS[seed])
    app = Recorded(method, [(seed, profile)])
    app.command(
        {
            "op": "start",
            "run": "",
            "operator": "UI test",
            "seed": seed,
            "task": "missing-columns",
        }
    )
    rev = -1
    try:
        while True:
            s = app.snapshot(rev)
            rev = s["rev"]
            if "status" not in s:
                continue
            if s["status"] not in server.ACTIVE:
                print(
                    s["run"],
                    method,
                    seed,
                    profile,
                    s["status"],
                    s.get("score"),
                    s.get("message"),
                    flush=True,
                )
                return s["status"]
            if s["status"] != "waiting":
                continue
            frame = s["frame"]
            if frame["gate"] == "pick":
                action = script.pick()
                if action is None:
                    with app.lock:
                        app.record({"kind": "limit", "reason": "no_remaining_source"})
                        app.stop()
                    continue
            else:
                action, edges = script.inspect(frame["wrist"])
                print(
                    s["run"],
                    method,
                    seed,
                    profile,
                    frame["step"],
                    action,
                    edges,
                    flush=True,
                )
            app.command(
                {
                    "op": "choose",
                    "run": s["run"],
                    "ticket": frame["ticket"],
                    "choice": action,
                }
            )
    finally:
        app.stop()


def batch(lane, lanes):
    assert 0 <= lane < lanes
    for task in TASKS[lane::lanes]:
        for retry in range(2):
            previous = [status for t, status, _ in history() if t == task]
            if "finished" in previous or "limit" in previous:
                break
            if "active" in previous:
                raise RuntimeError(f"Open session {task}")
            status = single(*task)
            if status != "error":
                break
            time.sleep(8)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", type=int)
    parser.add_argument("--lanes", type=int, default=3)
    parser.add_argument("--port", type=int, default=8885)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    server.launch = launch
    if args.lane is None:
        serve(args.port)
    else:
        batch(args.lane, args.lanes)
