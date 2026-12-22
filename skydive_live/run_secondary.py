"""Run matched closed-loop controls or serve a blinded, recorded desktop sequence."""

import argparse
import hashlib
import shlex
import subprocess
import time

import server
import transport
from run_ablation import Blinded
from run_ablation import Recorded as BaseRecorded
from secondary import (
    COLUMNS,
    LIVE,
    METHODS,
    OUT,
    freeze,
    history,
    make_policy,
    source,
)


def launch(run, task, seed, errors, short_pick, tilt_pick, profile):
    assert (seed, profile) in LIVE
    assert task == "missing-columns" and not short_pick and tilt_pick == 1
    src = source()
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


class Recorded(BaseRecorded):
    def __init__(self, method, conditions):
        super().__init__(method, conditions)
        self.protocol = "sec-" + method

    def record(self, data):
        if data["kind"] == "start":
            data = dict(
                data,
                adapter=hashlib.sha256(source()).hexdigest(),
                design=hashlib.sha256((OUT / "frozen.sha256").read_bytes()).hexdigest(),
            )
        server.Console.record(self, data)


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
    script = make_policy(method, COLUMNS[seed])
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


def batch(method):
    for seed, profile in LIVE:
        task = (method, seed, profile)
        for retry in range(2):
            previous = [s for t, s, _ in history() if t == task]
            if any(s in ("finished", "limit") for s in previous):
                break
            if "active" in previous:
                raise RuntimeError(f"Open session {task}")
            if single(*task) != "error":
                break
            time.sleep(8)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions are required.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, default="skydive")
    parser.add_argument("--port", type=int, default=8886)
    args = parser.parse_args()
    freeze()
    server.launch = launch
    if args.method == "skydive":
        serve(args.port)
    else:
        batch(args.method)
