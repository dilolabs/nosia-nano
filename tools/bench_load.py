#!/usr/bin/env python3
"""Compare cold HTTP serve startup time between a baseline and an optimized
Nosia Nano binary on an idle GPU.

Each trial spawns the binary with the inherited environment plus NANO_BIND,
polls /health until it answers, records wall time from spawn to healthy, and
parses the server log line for "Loaded FP4 + MTP in ... s". Trials alternate
the variant order; an optional warmup loads each variant once unrecorded.
Offline --self-test uses two tiny fake servers and needs no model or GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

LOADED_RE = re.compile(
    r"Loaded FP4 \+ MTP in ([0-9.]+) s, (\d+) sessions, (\d+) positions per session"
)
SERVING_RE = re.compile(r"Serving .* on (http://[^\s]+)")
METRIC_RE = re.compile(r"^(nosia_[A-Za-z0-9_]+)\s+([-+0-9.eE]+)$")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def http_get(url: str, timeout: float = 1.0) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, OSError):
        return 0, b""


def parse_loaded(text: str) -> dict | None:
    match = LOADED_RE.search(text)
    if not match:
        return None
    return {
        "log_loaded_s": float(match.group(1)),
        "log_sessions": int(match.group(2)),
        "log_positions": int(match.group(3)),
    }


def parse_metrics(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in text.splitlines():
        match = METRIC_RE.match(line.strip())
        if match:
            result[match.group(1)] = match.group(2)
    return {k: v for k, v in result.items() if k.startswith("nosia_")}


def free_port(bind: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((bind, 0))
        return int(sock.getsockname()[1])


def wait_port_free(bind: str, port: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.2)
            if sock.connect_ex((bind, port)) != 0:
                return
        time.sleep(0.05)


def run_trial(
    binary: Path,
    model_dir: Path,
    bind: str,
    port: int,
    timeout: float,
    variant: str,
    trial: int,
) -> dict:
    if not binary.exists():
        raise RuntimeError(f"{variant} binary not found: {binary}")
    if not model_dir.is_dir():
        raise RuntimeError(f"model directory not found: {model_dir}")
    env = os.environ.copy()
    env["NANO_BIND"] = bind
    log = tempfile.NamedTemporaryFile(
        mode="w+", encoding="utf-8", errors="replace", prefix="nosia-load-", suffix=".log"
    )
    started = time.perf_counter()
    proc = subprocess.Popen(
        [str(binary), str(model_dir), "serve", str(port)],
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    health = 0
    body = b""
    health_url = f"http://{bind}:{port}/health"
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log.flush()
                log.seek(0)
                raise RuntimeError(
                    f"{variant} trial {trial} exited before health: "
                    f"{log.read()[-2000:]}"
                )
            health, body = http_get(health_url, timeout=0.5)
            if health == 200 and json.loads(body or b"{}") == {"status": "ok"}:
                break
            time.sleep(0.05)
        else:
            raise RuntimeError(f"{variant} trial {trial} timed out after {timeout:.0f} s")
        ready_s = time.perf_counter() - started
        _, version_body = http_get(f"http://{bind}:{port}/version", timeout=1.0)
        _, metrics_body = http_get(f"http://{bind}:{port}/metrics", timeout=1.0)
        time.sleep(0.1)
        log.flush()
        log.seek(0)
        text = log.read()
        parsed = parse_loaded(text)
        if parsed is None:
            raise RuntimeError(f"{variant} trial {trial}: missing load log line")
        serving = SERVING_RE.search(text)
        version = json.loads(version_body) if version_body else {}
        metrics = parse_metrics(metrics_body.decode("utf-8", "replace"))
        return {
            "variant": variant,
            "trial": trial,
            "ready_s": ready_s,
            "http_status": health,
            "version": version,
            "serving_url_present": bool(serving),
            "switches": metrics,
            **parsed,
        }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        log.close()
        wait_port_free(bind, port)


def summarize(samples: list[dict]) -> dict:
    ready = [row["ready_s"] for row in samples]
    loaded = [row["log_loaded_s"] for row in samples]
    return {
        "trials": len(samples),
        "ready_s": ready,
        "loaded_s": loaded,
        "median_ready_s": median(ready),
        "median_loaded_s": median(loaded),
    }


def run(args) -> int:
    base = args.base_bin.resolve()
    opt = args.opt_bin.resolve()
    model_dir = args.model_dir.resolve()
    variants = {"base": base, "opt": opt}

    # Fail early when the bind port is already serving something.
    status, _ = http_get(f"http://{args.bind}:{args.port}/health", timeout=0.5)
    if status:
        raise RuntimeError(
            f"{args.bind}:{args.port} already responds; stop the server before benchmarking load"
        )

    started_utc = utc_now()
    warm_test = {"loaded_s": {}, "ready_s": {}}
    samples: dict[str, list[dict]] = {"base": [], "opt": []}
    names = ["base", "opt"]
    for round_index in range(args.warmup):
        order = names if round_index % 2 == 0 else list(reversed(names))
        for name in order:
            row = run_trial(
                variants[name], model_dir, args.bind, args.port,
                args.timeout, name, -(round_index + 1),
            )
            warm_test["loaded_s"][f"{name}-{round_index}"] = row["log_loaded_s"]
            warm_test["ready_s"][f"{name}-{round_index}"] = row["ready_s"]
    for trial in range(1, args.trials + 1):
        order = names if trial % 2 == 1 else list(reversed(names))
        for name in order:
            row = run_trial(
                variants[name], model_dir, args.bind, args.port,
                args.timeout, name, trial,
            )
            samples[name].append(row)

    summary = {name: summarize(samples[name]) for name in names}
    base_switches = samples["base"][0]["switches"] if samples["base"] else {}
    opt_switches = samples["opt"][0]["switches"] if samples["opt"] else {}
    report = {
        "protocol": 1,
        "tool": "tools/bench_load.py",
        "checkpoint": args.checkpoint or model_dir.name,
        "bind": args.bind,
        "port": args.port,
        "trials": args.trials,
        "warmup": args.warmup,
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "variants": {
            "base": {
                "sha256": file_sha256(base),
                "size": base.stat().st_size,
                **summary["base"],
            },
            "opt": {
                "sha256": file_sha256(opt),
                "size": opt.stat().st_size,
                **summary["opt"],
            },
        },
        "speedup": {
            "ready": summary["base"]["median_ready_s"] / summary["opt"]["median_ready_s"],
            "loaded": summary["base"]["median_loaded_s"] / summary["opt"]["median_loaded_s"],
        },
        "switches_equal": base_switches == opt_switches,
        "switches": {"base": base_switches, "opt": opt_switches},
        "warmup_runs": warm_test,
        "samples": samples,
    }
    md = render_markdown(report)
    print(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n")
    return 0


def render_markdown(report: dict) -> str:
    base = report["variants"]["base"]
    opt = report["variants"]["opt"]
    lines = [
        "# Cold HTTP serve load comparison",
        "",
        f"Checkpoint `{report['checkpoint']}`; bind `{report['bind']}`; "
        f"trials `{report['trials']}`; warmup `{report['warmup']}`.",
        "",
        "| Variant | Binary SHA-256 | Ready median s | Logged load median s | Ready trials s |",
        "|---|---|---:|---:|---|",
    ]
    for name, item in (("base", base), ("opt", opt)):
        trials = ", ".join(f"{value:.3f}" for value in item["ready_s"])
        lines.append(
            f"| {name} | `{item['sha256'][:16]}...` | {item['median_ready_s']:.3f} | "
            f"{item['median_loaded_s']:.3f} | {trials} |"
        )
    lines.extend(
        [
            "",
            f"Ready-to-health speedup: **{report['speedup']['ready']:.3f}x**; "
            f"logged load speedup: **{report['speedup']['loaded']:.3f}x**.",
            f"Switches equal: `{report['switches_equal']}`.",
        ]
    )
    return "\n".join(lines)


def self_test() -> None:
    assert parse_loaded("Loaded FP4 + MTP in 25.47 s, 2 sessions, 1048576 positions per session") == {
        "log_loaded_s": 25.47,
        "log_sessions": 2,
        "log_positions": 1048576,
    }
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        model = directory / "model"
        model.mkdir()
        template = """#!/usr/bin/env python3
import json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
delay = {delay}
bind = os.environ.get("NANO_BIND", "127.0.0.1")
port = int(sys.argv[3])
time.sleep(delay)
print(f"Loaded FP4 + MTP in {{delay:.2f}} s, 2 sessions, 1048576 positions per session", flush=True)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = b'{{"status":"ok"}}'
        elif self.path == "/version":
            body = b'{{"version":"Nosia Nano 9.0.0","engine":"nosia-nano"}}'
        elif self.path == "/metrics":
            body = b"nosia_sessions 2\\nnosia_nvfp4_kv_enabled 1\\nnosia_gb10_sparse_w2_enabled 1\\n"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
HTTPServer((bind, port), Handler).serve_forever()
"""
        base = directory / "base"
        opt = directory / "opt"
        base.write_text(template.format(delay=0.20))
        opt.write_text(template.format(delay=0.04))
        base.chmod(0o755)
        opt.chmod(0o755)
        bind = "127.0.0.1"
        port = free_port(bind)
        args = argparse.Namespace(
            base_bin=base,
            opt_bin=opt,
            model_dir=model,
            bind=bind,
            port=port,
            timeout=10.0,
            trials=1,
            warmup=0,
            checkpoint="selftest",
            json_out=None,
            md_out=None,
        )
        assert run(args) == 0
    print("bench_load self-test: ok")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-bin", type=Path, help="baseline engine binary")
    parser.add_argument("--opt-bin", type=Path, help="optimized engine binary")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(os.environ.get("MODEL_DIR", "~/.cache/nosia-nano/9cd610c3f4de49ebdaed5ca745acee74757713d6")),
    )
    parser.add_argument("--checkpoint", default=None, help="checkpoint label for the report")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18925)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--md-out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.base_bin or not args.opt_bin:
        parser.error("--base-bin and --opt-bin are required in live mode")
    if args.trials < 1:
        parser.error("--trials must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    args.model_dir = args.model_dir.expanduser()
    try:
        return run(args)
    except Exception as exc:
        print(f"bench_load: FAIL ({exc})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
