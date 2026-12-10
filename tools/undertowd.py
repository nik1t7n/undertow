#!/usr/bin/env python3
"""
undertowd - Lightweight, zero-dependency HTTP/SSE compute node daemon for Undertow.

Run on any Apple Silicon Mac (Mac Studio, Mac Mini, laptop) to serve Undertow-DiT
over LAN, Tailscale, or SSH tunnel with real-time step-by-step live previews,
instant adaptive image delivery (fast JPEG pop-in + lossless PNG upgrade),
and remote cancellation.

Usage:
  python3 tools/undertowd.py \
    --host 0.0.0.0 --port 7842 \
    --models-dir ~/undertow-data \
    --bin ./out/undertow_dit \
    --shader ./engine/udit_kernels.metal
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict
import http.server
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid


def sysctl_str(key: str, fallback: str = "") -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
        return out or fallback
    except Exception:
        return fallback


def inspect_udit_bundle(path: Path) -> dict | None:
    manifest = path / "manifest.json"
    required = ("manifest.json", "dit_layers.bin", "text_layers.bin", "vae.bin")
    if not all((path / f).is_file() for f in required):
        return None
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
    except Exception:
        return None
    if "dit" not in meta:
        return None

    total_bytes = sum(p.stat().st_size for p in path.iterdir() if p.is_file())
    dcfg = meta.get("dit", {}).get("config", {})
    tcfg = meta.get("text_encoder", {}).get("config", {})
    name = path.name
    if name.endswith(".udit"):
        name = name[:-5]
    if name.lower().startswith("ideogram-4.6"):
        name = "Ideogram 4.6 Dev"

    return {
        "id": path.name,
        "name": name,
        "path": str(path.resolve()),
        "disk_gib": round(total_bytes / 1_073_741_824.0, 2),
        "dit_layers": int(dcfg.get("num_layers", 34)),
        "text_layers": int(tcfg.get("num_hidden_layers", 36)),
    }


class NodeState:
    def __init__(self, args: argparse.Namespace):
        self.bin_path = Path(args.bin).resolve()
        self.shader_path = Path(args.shader).resolve()
        self.models_dirs = [Path(d).expanduser().resolve() for d in args.models_dir]
        self.token = args.token or ""
        self.node_name = args.name or socket.gethostname().removesuffix(".local")
        self.chip = sysctl_str("machdep.cpu.brand_string", "Apple Silicon")
        try:
            self.ram_gib = round(int(sysctl_str("hw.memsize", "0")) / 1_073_741_824.0, 1)
        except Exception:
            self.ram_gib = 0.0
        self.started_at = time.time()

        self.work_root = Path(tempfile.mkdtemp(prefix="undertowd-"))
        self.gpu_lock = threading.Lock()
        self.jobs_lock = threading.Lock()
        self.active_procs: dict[str, subprocess.Popen] = {}
        self.completed_jobs: OrderedDict[str, dict] = OrderedDict()
        self.max_kept_jobs = 24

    def discover_models(self) -> list[dict]:
        seen: set[str] = set()
        found: list[dict] = []
        for root in self.models_dirs:
            if not root.exists():
                continue
            candidates = [root]
            if root.is_dir():
                try:
                    candidates.extend(sorted(root.iterdir()))
                except OSError:
                    pass
            for c in candidates:
                if not c.is_dir():
                    continue
                rp = str(c.resolve())
                if rp in seen:
                    continue
                seen.add(rp)
                info = inspect_udit_bundle(c)
                if info:
                    found.append(info)
        return found

    def resolve_model_path(self, model_id: str) -> dict | None:
        models = self.discover_models()
        for m in models:
            if m["id"] == model_id or m["name"] == model_id:
                return m
        return models[0] if (not model_id and models) else None

    def register_completed(self, job_id: str, job_dir: Path, png_path: Path, jpg_path: Path | None):
        with self.jobs_lock:
            self.completed_jobs[job_id] = {
                "dir": job_dir,
                "png": png_path,
                "jpg": jpg_path,
                "created": time.time(),
            }
            while len(self.completed_jobs) > self.max_kept_jobs:
                _, old = self.completed_jobs.popitem(last=False)
                shutil.rmtree(old["dir"], ignore_errors=True)

    def cancel_job(self, job_id: str) -> bool:
        with self.jobs_lock:
            proc = self.active_procs.get(job_id)
        if proc and proc.poll() is None:
            proc.terminate()
            return True
        return False


def make_fast_jpeg(png_path: Path, jpg_path: Path, quality: int = 88) -> bool:
    if not png_path.is_file():
        return False
    try:
        subprocess.run(
            ["sips", "-s", "format", "jpeg", "-s", "formatOptions", str(quality), str(png_path), "--out", str(jpg_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )
        return jpg_path.is_file()
    except Exception:
        return False


class UndertowHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    state: NodeState  # injected on subclass

    def log_message(self, fmt: str, *args):
        sys.stderr.write(f"[undertowd] {self.address_string()} - {fmt % args}\n")

    def _check_auth(self) -> bool:
        tok = self.state.token
        if not tok:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {tok}":
            return True
        self._send_json(401, {"error": "Unauthorized"})
        return False

    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict | None:
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 64 * 1024 * 1024:
                return None
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:
            return None

    def _write_sse(self, event: str, data: dict):
        body = f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode("utf-8")
        chunk = f"{len(body):X}\r\n".encode("ascii") + body + b"\r\n"
        self.wfile.write(chunk)
        self.wfile.flush()

    def _end_chunked(self):
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_GET(self):
        if not self._check_auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/v1/health":
            with self.state.jobs_lock:
                active = len(self.state.active_procs)
            self._send_json(200, {
                "ok": True,
                "node_name": self.state.node_name,
                "chip": self.state.chip,
                "ram_gib": self.state.ram_gib,
                "uptime_sec": round(time.time() - self.state.started_at, 1),
                "active_jobs": active,
                "capabilities": {"dit": self.state.bin_path.is_file()},
            })
            return

        if path == "/v1/models":
            models = [
                {k: v for k, v in m.items() if k != "path"}
                for m in self.state.discover_models()
            ]
            self._send_json(200, {"models": models})
            return

        if path.startswith("/v1/jobs/") and path.endswith("/image"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                job_id = parts[2]
                fmt = (qs.get("format", ["png"])[0] or "png").lower()
                with self.state.jobs_lock:
                    rec = self.state.completed_jobs.get(job_id)
                if not rec:
                    self._send_json(404, {"error": "Job not found"})
                    return
                file_path = rec["jpg"] if (fmt == "jpeg" and rec.get("jpg") and rec["jpg"].is_file()) else rec["png"]
                ctype = "image/jpeg" if file_path.suffix == ".jpg" else "image/png"
                data = file_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if not self._check_auth():
            return
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path.startswith("/v1/jobs/") and path.endswith("/cancel"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                cancelled = self.state.cancel_job(parts[2])
                self._send_json(200, {"cancelled": cancelled})
                return

        if path == "/v1/image/generate":
            self._handle_image_generate()
            return

        self._send_json(404, {"error": "Not found"})

    def _handle_image_generate(self):
        req = self._read_json()
        if not req:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        prompt = str(req.get("prompt", "")).strip()
        if not prompt:
            self._send_json(400, {"error": "prompt is required"})
            return

        model = self.state.resolve_model_path(str(req.get("model_id", "")))
        if not model:
            self._send_json(404, {"error": "No matching .udit bundle on this node"})
            return

        width = max(256, min(2048, (int(req.get("width", 512)) // 16) * 16))
        height = max(256, min(2048, (int(req.get("height", 512)) // 16) * 16))
        steps = max(2, min(40, int(req.get("steps", 8))))
        seed = int(req.get("seed", 42))
        freeze_cond = max(0, min(20, int(req.get("freeze_cond", 0))))
        live_preview = bool(req.get("live_preview", True))
        ref_b64 = req.get("ref_image_b64")
        mask_b64 = req.get("mask_image_b64")

        job_id = uuid.uuid4().hex[:16]
        job_dir = self.state.work_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        out_png = job_dir / "out.png"
        out_jpg = job_dir / "out.jpg"
        prev_png = job_dir / "live.png"
        ref_path: Path | None = None
        mask_path: Path | None = None

        if ref_b64:
            try:
                raw_ref = base64.b64decode(ref_b64)
                ref_path = job_dir / "ref.img"
                ref_path.write_bytes(raw_ref)
            except Exception:
                shutil.rmtree(job_dir, ignore_errors=True)
                self._send_json(400, {"error": "Invalid base64 ref_image_b64"})
                return

        if mask_b64:
            try:
                raw_mask = base64.b64decode(mask_b64)
                mask_path = job_dir / "mask.png"
                mask_path.write_bytes(raw_mask)
            except Exception:
                shutil.rmtree(job_dir, ignore_errors=True)
                self._send_json(400, {"error": "Invalid base64 mask_image_b64"})
                return

        # Start SSE chunked response immediately
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        try:
            self._write_sse("job", {"job_id": job_id, "model_name": model["name"], "node_name": self.state.node_name})

            cmd = [
                str(self.state.bin_path),
                model["path"],
                "--prompt", prompt,
                "--width", str(width),
                "--height", str(height),
                "--steps", str(steps),
                "--seed", str(seed),
                "--shader", str(self.state.shader_path),
                "--out", str(out_png),
                "--json-events",
            ]
            if ref_path is not None:
                cmd.extend(["--ref", str(ref_path)])
            if mask_path is not None:
                cmd.extend(["--mask", str(mask_path)])
            if freeze_cond > 0:
                cmd.extend(["--freeze-cond", str(freeze_cond)])
            if live_preview:
                cmd.extend(["--live-preview", str(prev_png)])

            with self.state.gpu_lock:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                with self.state.jobs_lock:
                    self.state.active_procs[job_id] = proc

                done_payload: dict | None = None
                try:
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        line = line.strip()
                        if not line.startswith("@@UDIT_EVENT "):
                            continue
                        try:
                            ev = json.loads(line[len("@@UDIT_EVENT "):])
                        except Exception:
                            continue
                        phase = ev.get("phase", "")
                        if phase == "dit":
                            if live_preview and prev_png.is_file():
                                try:
                                    ev["preview_b64"] = base64.b64encode(prev_png.read_bytes()).decode("ascii")
                                except Exception:
                                    pass
                            self._write_sse("step", ev)
                        elif phase == "done":
                            done_payload = ev
                        else:
                            self._write_sse("phase", ev)

                    rc = proc.wait()
                    err_txt = (proc.stderr.read() if proc.stderr else "").strip()
                finally:
                    with self.state.jobs_lock:
                        self.state.active_procs.pop(job_id, None)

            if rc == 0 and out_png.is_file():
                has_jpg = make_fast_jpeg(out_png, out_jpg, quality=90)
                self.state.register_completed(job_id, job_dir, out_png, out_jpg if has_jpg else None)
                payload = dict(done_payload or {})
                payload["job_id"] = job_id
                payload["png_url"] = f"/v1/jobs/{job_id}/image?format=png"
                payload["png_bytes"] = out_png.stat().st_size
                if has_jpg:
                    # Inline crisp JPEG (~80-140 KB) so client renders finished image instantaneously while lossless PNG downloads!
                    payload["fast_jpeg_b64"] = base64.b64encode(out_jpg.read_bytes()).decode("ascii")
                self._write_sse("done", payload)
            else:
                shutil.rmtree(job_dir, ignore_errors=True)
                self._write_sse("error", {"code": rc, "message": err_txt or f"Engine exited with code {rc}"})
            self._end_chunked()
        except (BrokenPipeError, ConnectionResetError):
            self.state.cancel_job(job_id)


def main():
    ap = argparse.ArgumentParser(description="Undertow Remote Compute Node Daemon (HTTP/SSE)")
    ap.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=7842, help="Listen port (default: 7842)")
    ap.add_argument("--name", default="", help="Friendly node name (default: hostname)")
    ap.add_argument("--models-dir", action="append", default=[], help="Directory containing .udit bundles (repeatable)")
    ap.add_argument("--bin", default="./out/undertow_dit", help="Path to undertow_dit binary")
    ap.add_argument("--shader", default="./engine/udit_kernels.metal", help="Path to udit_kernels.metal")
    ap.add_argument("--token", default="", help="Optional Bearer token for authentication")
    args = ap.parse_args()

    if not args.models_dir:
        args.models_dir = [str(Path.home() / "undertow-data")]

    state = NodeState(args)
    models = state.discover_models()
    print(f"undertowd listening on http://{args.host}:{args.port} | node={state.node_name} ({state.chip}, {state.ram_gib:.0f} GiB)", flush=True)
    print(f"  bin={state.bin_path} | models={len(models)}: {[m['id'] for m in models]}", flush=True)

    handler_cls = type("BoundUndertowHandler", (UndertowHandler,), {"state": state})
    server = http.server.ThreadingHTTPServer((args.host, args.port), handler_cls)
    server.daemon_threads = True
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(state.work_root, ignore_errors=True)


if __name__ == "__main__":
    main()
