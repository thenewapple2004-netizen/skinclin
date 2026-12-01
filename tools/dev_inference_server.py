#!/usr/bin/env python3
"""DEVELOPMENT ONLY: run the skin model on this computer for testing in Expo Go.

Expo Go cannot contain the on-device runtime (ExecuTorch), so for testing the app can send the
already-preprocessed 224x224 model input to this server on your local network and get the backbone's
feature map back. The app then applies the same classifier head + Grad-CAM as on-device, so results
are real and identical in method. Photos never leave your network; only the 224x224 input is sent.

  .venv/bin/python tools/dev_inference_server.py            # prints the URL and token to put in .env

Then in .env (and restart `npx expo start -c`):
  EXPO_PUBLIC_DEV_INFERENCE_URL=http://<this computer's LAN IP>:8765
  EXPO_PUBLIC_DEV_INFERENCE_TOKEN=<token printed by the server>

Never use in production: no TLS, single-user, development network only.
"""
import argparse
import base64
import hashlib
import json
import secrets
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "assets/model/skinclin.meta.json").read_text())
MAX_BODY = 2_000_000


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packets are sent
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default: all interfaces, so the phone can reach it)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", help="access token (default: a new random one)")
    args = ap.parse_args()

    onnx_meta = META.get("onnx")
    if not onnx_meta:
        raise SystemExit("No verified ONNX model in assets/model (run tools/export_onnx.py).")
    model_path = ROOT / "assets/model" / onnx_meta["file"]
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != onnx_meta["sha256"]:
        raise SystemExit("skinclin.onnx does not match the checksum in skinclin.meta.json.")
    size = META["inputSize"]
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    token = args.token or secrets.token_urlsafe(16)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self):
            if secrets.compare_digest(self.headers.get("X-Dev-Token", ""), token):
                return True
            self._send(401, {"error": "bad token"})
            return False

        def do_GET(self):
            if self.path != "/v1/health" or not self._authorised():
                return None if self.path == "/v1/health" else self._send(404, {"error": "not found"})
            self._send(200, {"architecture": META["architecture"], "sha256": onnx_meta["sha256"], "inputSize": size})

        def do_POST(self):
            if self.path != "/v1/features":
                return self._send(404, {"error": "not found"})
            if not self._authorised():
                return None
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "bad size"})
            try:
                req = json.loads(self.rfile.read(n))
                px = np.frombuffer(base64.b64decode(req["pixels"]), dtype=np.uint8)
                if px.size != 3 * size * size:
                    return self._send(400, {"error": f"expected {3 * size * size} uint8 values (CHW)"})
                t = time.perf_counter()
                feat = sess.run([out], {inp: px.astype(np.float32).reshape(1, 3, size, size)})[0]
                ms = (time.perf_counter() - t) * 1000
                f = np.ascontiguousarray(feat[0], dtype=np.float32)
                self._send(200, {"feat": base64.b64encode(f.tobytes()).decode(), "shape": list(f.shape), "ms": round(ms, 1)})
            except (KeyError, ValueError) as e:
                self._send(400, {"error": str(e)})

        def log_message(self, fmt, *a):
            print(f"{self.address_string()} {fmt % a}")

    print(f"SkinClin DEV inference server ({META['architecture']}, ONNX Runtime CPU). Development only.")
    print("Put these in .env, then restart `npx expo start -c`:")
    print(f"  EXPO_PUBLIC_DEV_INFERENCE_URL=http://{lan_ip()}:{args.port}")
    print(f"  EXPO_PUBLIC_DEV_INFERENCE_TOKEN={token}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
