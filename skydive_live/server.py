"""Local, same-origin Mac console for the A3 interactive SSH worker."""

import argparse
import base64
import hashlib
import json
import secrets
import signal
import subprocess
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from generalization import CASES
from transport import ROOT, TASKS, launch

TOKEN = secrets.token_urlsafe(24)
LOGS = ROOT.parent / "outputs" / "skydive-live"
ACTIVE = {"starting", "running", "waiting", "stopping"}
IMAGES = {"front", "wrist", "right", "source"}


class Console:
    def __init__(self):
        self.lock = threading.Condition()
        self.worker = None
        self.last_client = time.monotonic()
        self.state = {"status": "idle", "rev": 0, "run": "", "events": []}
        self.log = None
        self.stream = None
        self.sequence = None
        self.seeds = None
        self.profile = "tilt"
        self.profiles = None
        self.protocol = None
        self.tilt = False
        self.repeat = False
        self.trial = 0

    def change(self, **fields):
        self.state.update(fields)
        self.state["rev"] += 1
        self.lock.notify_all()

    def event(self, text):
        self.state["events"] = [*self.state["events"][-4:], text]

    def record(self, data):
        info = {k: v for k, v in data.items() if k not in IMAGES}
        if data.get("gate") or data["kind"] == "result":
            info["images"] = {
                k: hashlib.sha256(data[k].encode()).hexdigest() for k in IMAGES if k in data
            }
            # Save only simulator images. The operator's desktop is never captured here.
            prefix = f"decision-{data['ticket']:02d}" if data.get("gate") else "final"
            for camera in info["images"]:
                path = Path(self.log.name).parent / f"{prefix}-{camera}.jpg"
                path.write_bytes(base64.b64decode(data[camera], validate=True))
        info["elapsed"] = round(time.monotonic() - self.started, 3)
        self.log.write(json.dumps(info, ensure_ascii=True) + "\n")
        self.log.flush()
        if self.stream and data["kind"] in {"frame", "result"}:
            # One line per published camera update. Match to the trace by step and timestamp.
            self.stream.write(
                json.dumps(
                    {
                        "elapsed": info["elapsed"],
                        "step": data.get("step", data.get("steps")),
                        "front": data["front"],
                        "detail": data.get("source") or data["wrist"],
                    }
                )
                + "\n"
            )

    def command(self, data):
        with self.lock:
            s = self.state
            if data.get("run") != s["run"]:
                raise ValueError("This episode has changed.")
            op = data.get("op")
            if op == "start":
                task, seed = data.get("task"), data.get("seed")
                if s["status"] in ACTIVE or self.worker is not None:
                    raise ValueError("An episode is already active.")
                if task not in TASKS or type(seed) is not int or not 0 <= seed <= 999999:
                    raise ValueError("Invalid scene or seed.")
                if (
                    self.sequence is not None
                    and not self.repeat
                    and self.trial >= len(self.sequence)
                ):
                    raise ValueError("Study complete. No further episodes scheduled.")
                attempt = self.sequence[self.trial % len(self.sequence)] if self.sequence else 0
                if self.seeds is not None:
                    seed = self.seeds[self.trial]
                    if self.profiles is not None:
                        self.profile = self.profiles[self.trial]
                    if task != "missing-columns":
                        raise ValueError("This series uses Missing columns.")
                short_pick, tilt_pick = (0, attempt) if self.tilt else (attempt, 0)
                run = time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
                folder = LOGS / run
                folder.mkdir(parents=True)
                self.log = (folder / "trace.jsonl").open("x", encoding="utf8")
                capture = self.sequence is not None or data.get("record") is True
                self.stream = (
                    (folder / "stream.jsonl").open("x", encoding="utf8") if capture else None
                )
                self.started = self.last_client = time.monotonic()
                self.state = {"rev": s["rev"], "run": run, "events": [], "task": task, "seed": seed}
                self.state["operator"] = (
                    data.get("operator")
                    if data.get("operator") in ("Skydive", "UI test")
                    else "Manual"
                )
                self.record(
                    {
                        "kind": "start",
                        "task": task,
                        "seed": seed,
                        "run": run,
                        "record": capture,
                        "short_pick": short_pick,
                        "tilt_pick": tilt_pick,
                        "study": "tilt" if self.tilt else None,
                        "profile": self.profile if self.tilt else None,
                        "protocol": self.protocol,
                        "trial": self.trial + 1 if self.sequence is not None else None,
                        "operator": self.state["operator"],
                        "adapter": hashlib.sha256(
                            (ROOT / "simulation.py").read_bytes()
                        ).hexdigest(),
                    }
                )
                self.trial += 1
                if self.seeds is not None and self.trial < len(self.seeds):
                    self.state["next_seed"] = self.seeds[self.trial]
                self.change(
                    status="starting", message="Connecting to a3-simulator and loading the policy."
                )
                threading.Thread(
                    target=self.read_worker,
                    args=(folder, task, seed, short_pick, tilt_pick),
                    daemon=True,
                ).start()
            elif op == "stop" and s["status"] in ACTIVE:
                self.stop()
            elif op == "choose":
                if (
                    s["status"] != "waiting"
                    or type(data.get("ticket")) is not int
                    or data.get("ticket") != s["frame"]["ticket"]
                    or data.get("choice") not in s["frame"]["choices"]
                ):
                    raise ValueError("This decision is unavailable or already answered.")
                decision = {"ticket": data["ticket"], "choice": data["choice"]}
                self.record({"kind": "click", "step": s["frame"]["step"], **decision})
                self.change(status="running", message="Applying the decision.")
                self.worker.stdin.write(json.dumps(decision) + "\n")
                self.worker.stdin.flush()
            else:
                raise ValueError("Unavailable command.")

    def stop(self):
        with self.lock:
            if self.state["status"] not in ACTIVE or self.state["status"] == "stopping":
                return
            self.record({"kind": "stop"})
            self.change(status="stopping", message="Stopping the remote episode.")
            if self.worker:
                self.worker.stdin.close()
                threading.Thread(target=self.reap, args=(self.worker,), daemon=True).start()

    @staticmethod
    def reap(worker):
        try:
            worker.wait(timeout=8)
        except subprocess.TimeoutExpired:
            worker.terminate()

    def apply_packet(self, msg):
        self.record(msg)
        if self.state["status"] == "stopping":
            return
        kind = msg["kind"]
        step = msg.get("step", 0)
        if kind == "frame":
            self.change(
                frame=msg, status="waiting" if msg["gate"] else "running", message=msg["message"]
            )
        elif kind == "ready":
            self.change(message="Starting MuJoCo and calibrating the cameras.")
        elif kind == "plan":
            self.event(f"{step:04}   Pick {len(msg['pick'])} from {msg['column']}")
        elif kind == "accepted" and msg["choice"] in ("return", "carry"):
            self.event(f"{step:04}   {msg['choice'].title()} requested")
        elif kind == "rejected":
            self.event(f"{step:04}   {msg['choice']} rejected · no batch")
        elif kind == "phase" and msg["phase"] in ("open", "return_high", "retreat_source", "hold"):
            self.event(
                f"{step:04}   "
                + {
                    "open": "Release",
                    "return_high": "Return to source",
                    "retreat_source": "Empty lift or blocked approach",
                    "hold": "Controller hold",
                }[msg["phase"]]
            )

    def read_worker(self, folder: Path, task, seed, short_pick, tilt_pick):
        result = {}
        process = None
        try:
            with (folder / "errors.log").open("x") as errors:
                with self.lock:
                    if self.state["status"] == "stopping":
                        return
                    process = self.worker = launch(
                        folder.name, task, seed, errors, short_pick, tilt_pick, self.profile
                    )
                for line in process.stdout:
                    packet = json.loads(line)
                    with self.lock:
                        self.apply_packet(packet)
                        if packet["kind"] in ("result", "cancelled"):
                            result = packet
                code = process.wait()
                if code or not result:
                    raise RuntimeError(f"Worker closed with exit code {code}. See errors.log")
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
            result = {"kind": "error", "reason": str(error)}
            if process and process.poll() is None:
                process.terminate()
                self.reap(process)
        finally:
            with self.lock:
                if process:
                    process.stdin.close()
                    process.stdout.close()
                self.worker = None
                if self.state["status"] == "stopping" or result.get("kind") == "cancelled":
                    self.change(status="stopped", message=result.get("reason", "Episode stopped."))
                elif result.get("kind") == "result":
                    frame = dict(self.state.get("frame", {}))
                    frame.update({k: result[k] for k in ("front", "wrist", "right")})
                    frame.update(step=result["steps"], phase="finished", gate=None)
                    self.change(
                        status="finished",
                        frame=frame,
                        score=result["score"],
                        goal=result["goal"],
                        success=result["success"],
                        message="Target filled and stable."
                        if result["success"]
                        else (result.get("reason") or "Incomplete episode."),
                    )
                else:
                    self.change(status="error", message=result.get("reason", "Connection lost."))
                self.record(
                    {
                        "kind": "closed",
                        "status": self.state["status"],
                        "message": self.state["message"],
                    }
                )
                self.log.close()
                if self.stream:
                    self.stream.close()
                    self.stream = None

    def snapshot(self, since):
        with self.lock:
            self.last_client = time.monotonic()
            self.lock.wait_for(lambda: self.state["rev"] != since, timeout=4)
            if self.state["rev"] == since:
                return {"rev": since}
            return dict(self.state)


app = Console()


class Handler(BaseHTTPRequestHandler):
    def respond(self, value, code=200, mime="application/json"):
        body = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def valid(self):
        return self.headers.get("Host") == self.server.address

    def do_GET(self):
        if not self.valid():
            return self.respond({}, 403)
        url = urlsplit(self.path)
        if url.path == "/":
            html = (ROOT / "index.html").read_bytes().replace(b"__TOKEN__", TOKEN.encode())
            if app.sequence is not None:
                html = html.replace(b"__SESSION_MODE__", b"study")
            if app.tilt:
                html = html.replace(b"__WRIST_SCALE__", b"2")
            if app.seeds is not None:
                html = html.replace(b'value="20000"', f'value="{app.seeds[0]}" disabled'.encode())
                html = html.replace(b'id="task"', b'id="task" disabled')
            return self.respond(html, mime="text/html; charset=utf-8")
        if url.path == "/health":
            if app.tilt and app.repeat:
                return self.respond({"service": "a3-tilt-v1"})
            return self.respond({"service": "a3-recovery-v1" if app.repeat else "a3-live-v1"})
        if url.path == "/state":
            if self.headers.get("X-A3") != TOKEN:
                return self.respond({}, 403)
            return self.respond(
                app.snapshot(
                    int(url.query) if url.query.isdecimal() and len(url.query) < 14 else -1
                )
            )
        return self.respond({}, 404)

    def do_POST(self):
        if not (
            self.valid()
            and self.path == "/command"
            and self.headers.get("X-A3") == TOKEN
            and self.headers.get("Origin") == "http://" + self.server.address
            and self.headers.get_content_type() == "application/json"
        ):
            return self.respond({}, 403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= 1024:
                raise ValueError("Invalid request length")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise TypeError("Expected object")
            app.command(data)
        except (ValueError, TypeError, OSError) as error:
            return self.respond({"error": str(error)}, 409)
        return self.respond({"ok": True})

    def log_message(self, *args):
        pass


class Server(ThreadingHTTPServer):
    def service_actions(self):
        if time.monotonic() - app.last_client > 90:
            app.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8876)
    parser.add_argument("--open", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--recovery-demo",
        action="store_true",
        help="Narrow the first pick of every demo and save the camera stream",
    )
    modes.add_argument(
        "--study",
        nargs="+",
        type=int,
        choices=(0, 1, 2),
        help="Private sequence of normal (0) or narrowed pick (1 or 2) episodes",
    )
    modes.add_argument(
        "--tilt-study",
        nargs="+",
        type=int,
        choices=(0, 1, 2),
        help="Private sequence of normal (0) or single-cookie tilt (1 or 2) episodes",
    )
    modes.add_argument("--tilt-demo", action="store_true", help="Perturb the first lift and record")
    modes.add_argument(
        "--paired-study",
        nargs="+",
        metavar="SEED:ATTEMPT",
        help="Recorded multi-seed series. Attempt 0 leaves the entire episode untouched.",
    )
    modes.add_argument(
        "--generalization", action="store_true", help="Run the fixed rightmost-first test set"
    )
    opts = parser.parse_args()
    app.tilt = bool(opts.tilt_study or opts.tilt_demo)
    app.repeat = opts.recovery_demo or opts.tilt_demo
    app.sequence = [1] if app.repeat else opts.tilt_study or opts.study
    if opts.generalization:
        app.tilt = True
        app.protocol = "gen-live"
        app.seeds, _, app.profiles = zip(*CASES, strict=True)
        app.sequence = [int(profile != "clean") for profile in app.profiles]
    if opts.paired_study:
        try:
            cases = [tuple(map(int, case.split(":"))) for case in opts.paired_study]
            if not all(0 <= seed <= 999999 and pick in (0, 1, 2) for seed, pick in cases):
                raise ValueError()
        except ValueError:
            parser.error("Expected SEED:ATTEMPT with seed 0..999999 and attempt 0, 1 or 2")
        app.tilt = True
        app.protocol = "desktop"
        app.profile = "slip"
        app.seeds, app.sequence = zip(*cases)
    with Server(("127.0.0.1", opts.port), Handler) as httpd:
        httpd.address = f"127.0.0.1:{httpd.server_port}"
        url = "http://" + httpd.address + "/"
        print("A3 simulation console", url, flush=True)
        if opts.open:
            webbrowser.open(url + "?skydive")

        def shutdown(*args):
            raise KeyboardInterrupt()

        signal.signal(signal.SIGTERM, shutdown)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            app.stop()
            if app.worker:
                app.reap(app.worker)


if __name__ == "__main__":
    main()
