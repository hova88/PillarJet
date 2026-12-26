"""Local, single-owner training console. No cloud service or frontend build."""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
DATA = ROOT / "data"
lock = threading.Lock()
active = None
current = ""
operation = ""
stopped = False


def datasets():
    return sorted(
        str(p.parent.relative_to(DATA))
        for p in DATA.glob("**/train.jsonl")
        if p.with_name("val.jsonl").is_file()
        and DATA in p.resolve().parents
        and not p.parent.is_symlink()
    )


def directory(name):
    if (
        not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
        or (RUNS / name).is_symlink()
    ):
        raise ValueError("Choose a simple run name")
    return RUNS / name


def tail(file, size=65536):
    if not file.is_file() or file.is_symlink():
        return ""
    with file.open("rb") as f:
        f.seek(max(0, file.stat().st_size - size))
        return f.read().decode(errors="replace")


def lines(path):
    rows = []
    for line in tail(path, 256000).splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def state(name):
    names = sorted(
        (
            p.parent.name
            for p in RUNS.glob("*/config.json")
            if not p.parent.is_symlink()
        ),
        key=lambda n: (RUNS / n / "config.json").stat().st_mtime,
        reverse=True,
    )
    name = name or current or (names[0] if names else "")
    result = dict(
        runs=names,
        datasets=datasets(),
        current=current,
        operation=operation,
        selected=name,
        status="Idle",
    )
    if active:
        code = active.poll()
        result["status"] = (
            "Running"
            if code is None
            else "Stopped"
            if stopped
            else "Completed"
            if code == 0
            else "Failed"
        )
    if name:
        run = directory(name)
        config = tail(run / "config.json")
        result.update(
            metrics=lines(run / "metrics.jsonl"),
            steps=lines(run / "steps.jsonl")[-300:],
            log=tail(run / "console.log", 4000),
            resume=(run / "last.pt").exists(),
            best=(run / "best.pt").exists(),
            exported=(run / "export/head_288.onnx").exists(),
            config=json.loads(config) if config else {},
        )
    return result


def launch(d):
    global active, current, operation, stopped
    action = d["action"]
    if action == "stop":
        if active and active.poll() is None:
            stopped = True
            os.killpg(active.pid, signal.SIGTERM)
        return
    if active and active.poll() is None:
        raise ValueError("Wait for the active job to finish")
    run = directory(d["name"])
    cmd = [sys.executable, "-u", "-m"]
    if action == "export":
        if not (run / "best.pt").is_file():
            raise ValueError("Missing best checkpoint")
        cmd += ["pillarjet.weights", str(run / "best.pt"), str(run / "export")]
    elif action in ("train", "resume"):
        if action == "resume":
            if not (run / "last.pt").is_file():
                raise ValueError("Missing last checkpoint")
            cfg = json.loads((run / "config.json").read_text())
            dataset = Path(cfg["data"])
            if not dataset.is_absolute():
                dataset = ROOT / dataset
            dataset = dataset.relative_to(DATA)
            d = {
                **cfg,
                "epochs": d["epochs"],
                "dataset": str(dataset),
                "gpus": cfg["world"],
            }
            if int(d["epochs"]) <= lines(run / "metrics.jsonl")[-1]["epoch"]:
                raise ValueError("Increase total epochs to resume")
        if d["dataset"] not in datasets():
            raise ValueError("Choose a dataset under data/")

        def integer(key, lo, hi):
            num = int(d[key])
            if not lo <= num <= hi:
                raise ValueError("Invalid " + key)
            return str(num)

        gpus = integer("gpus", 1, 16)
        if gpus != "1":
            cmd += [
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                gpus,
                "--module",
            ]
        cmd += [
            "pillarjet.train",
            str(DATA / d["dataset"]),
            "--out",
            str(run),
            "--log-every",
            "5",
        ]
        for k, lo, hi in [
            ("batch", 1, 256),
            ("epochs", 1, 10000),
            ("workers", 0, 64),
            ("accumulate", 1, 256),
        ]:
            cmd += ["--" + k, integer(k, lo, hi)]
        if not 0 < float(d["lr"]) < 1 or not 0 <= float(d["ema"]) < 1:
            raise ValueError("Invalid LR or EMA")
        if d["precision"] not in ["auto", "bf16", "fp16", "fp32"]:
            raise ValueError("Invalid precision")
        cmd += [
            "--lr",
            str(float(d["lr"])),
            "--ema",
            str(float(d["ema"])),
            "--precision",
            d["precision"],
        ]
        if d.get("freeze_body"):
            cmd += ["--freeze-body"]
        if d.get("compile"):
            cmd += ["--compile"]
        if action == "resume":
            cmd += ["--resume", str(run / "last.pt")]
        else:
            if d.get("init"):
                if not (ROOT / "model/head_288.onnx").exists():
                    raise ValueError("Download pretrained model first")
                cmd += ["--init", "model"]
            if run.exists():
                raise ValueError("Use a new name or resume an existing run")
            run.mkdir()
    else:
        raise ValueError("Unknown action")
    with (run / "console.log").open("a") as log:
        print("Starting", action, flush=True, file=log)
        active = subprocess.Popen(
            cmd,
            cwd=ROOT,
            start_new_session=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS", "3"),
            },
        )
    current, operation, stopped = run.name, action, False


def preview(dataset, index):
    import cv2
    import numpy as np

    from .data import Frames
    from .view import render

    if dataset not in datasets():
        raise ValueError("Unknown dataset")
    frames = Frames(DATA / dataset / "val.jsonl")
    p, b = frames.raw(index % len(frames))
    boxes = np.column_stack((b[:, 1:], np.ones(len(b)), b[:, 0]))
    return cv2.imencode(".jpg", render(p, boxes, 0))[1].tobytes()


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime="application/json", status=200):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_request(self, write):
        host = "127.0.0.1:" + str(self.server.server_port)
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self.send_error(403)
        req = urlparse(self.path)
        q = parse_qs(req.query)
        try:
            if write:
                n = int(self.headers["Content-Length"] or 0)
                if (
                    req.path != "/job"
                    or self.headers.get("X-PillarJet") != "studio"
                    or not 0 < n < 8192
                ):
                    return self.send_error(403)
                with lock:
                    launch(json.loads(self.rfile.read(n)))
                self.reply({"ok": True})
            elif req.path == "/":
                self.reply(
                    Path(__file__).with_suffix(".html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif req.path == "/state":
                with lock:
                    result = state(q.get("run", [""])[0])
                self.reply(result)
            elif req.path == "/preview":
                self.reply(preview(q["data"][0], int(q["i"][0])), "image/jpeg")
            else:
                self.send_error(404)
        except (ValueError, KeyError, TypeError, OSError, IndexError, ImportError) as e:
            self.reply({"error": str(e)}, status=400)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def log_message(self, *args):
        pass


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--port", type=int, default=8765)
    args = a.parse_args()
    RUNS.mkdir(exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        "PillarJet Train Studio at http://127.0.0.1:" + str(server.server_port),
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
