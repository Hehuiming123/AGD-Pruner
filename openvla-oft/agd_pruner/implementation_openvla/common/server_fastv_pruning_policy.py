#!/usr/bin/env python3
"""HTTP server for OpenVLA-OFT FastV pruning.

This is a separate entrypoint so the existing Gate/gradient server remains
unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from causal_pruning.common.fastv import run_fastv_in_layer
from causal_pruning.common.openvla_pruning_model import checkpoint_for_suite, OpenVLAPruningModel


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--method", choices=["full", "fastv"], default="fastv")
    p.add_argument("--prune_rate", type=float, default=0.5)
    p.add_argument("--fastv_k", type=int, default=3)
    p.add_argument("--fastv_query_mode", choices=["last_action", "mean_action", "last_token"], default="last_token")
    p.add_argument("--global_topk", dest="per_camera", action="store_false")
    p.add_argument("--per_camera", dest="per_camera", action="store_true", default=False)
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bf16")
    return p.parse_args()


class FastVPolicy:
    def __init__(self, args):
        self.args = args
        ckpt = checkpoint_for_suite(args.suite, args.pretrained_checkpoint)
        self.model = OpenVLAPruningModel(ckpt, suite=args.suite, device=args.device, dtype=args.dtype)

    def act(self, payload):
        images = [np.asarray(x, dtype=np.uint8) for x in payload["images"]]
        instruction = payload["instruction"]
        state = np.asarray(payload.get("state", np.zeros(8)), dtype=np.float32)
        t0 = time.perf_counter()
        prep = self.model.prepare(images, instruction, state)
        extra_tokens = int(prep.projected_extra.shape[1]) if prep.projected_extra is not None else 0
        full_seq_tokens = int(prep.n_vis + extra_tokens + prep.input_embeddings.shape[1])
        score_ms = 0.0
        if self.args.method == "full" or self.args.prune_rate <= 0:
            norm, pruned_s, kept = self.model.run_pruned(prep, np.ones(prep.n_vis, dtype=bool))
        else:
            s0 = time.perf_counter()
            norm, pruned_s, kept, fastv_info = run_fastv_in_layer(
                self.model,
                prep,
                prune_rate=float(self.args.prune_rate),
                fastv_k=self.args.fastv_k,
                query_mode=self.args.fastv_query_mode,
                per_camera=self.args.per_camera,
            )
            score_ms = (time.perf_counter() - s0) * 1000.0
            score_ms = 0.0
        actions = self.model.unnormalize(norm)
        total_ms = (time.perf_counter() - t0) * 1000.0
        pruned_seq_tokens = int(full_seq_tokens - (prep.n_vis - kept))
        return {
            "actions": np.asarray(actions, dtype=np.float32).tolist(),
            "normalized_actions": np.asarray(norm, dtype=np.float32).tolist(),
            "info": {
                "method": self.args.method,
                "prune_rate": float(self.args.prune_rate),
                "keep_ratio": 1.0 - float(self.args.prune_rate),
                "kept_tokens": int(kept),
                "num_vis_tokens": int(prep.n_vis),
                "score_ms": score_ms,
                "pruned_ms": pruned_s * 1000.0,
                "total_server_ms": total_ms,
                "full_seq_tokens": full_seq_tokens,
                "pruned_seq_tokens": pruned_seq_tokens,
                "nonvisual_tokens": int(full_seq_tokens - prep.n_vis),
                "fastv_k": int(self.args.fastv_k),
                "fastv_query_mode": self.args.fastv_query_mode,
                "per_camera": bool(self.args.per_camera),
                "pruned_in_layer": self.args.method == "fastv" and self.args.prune_rate > 0,
            },
        }


def main():
    args = parse_args()
    policy = FastVPolicy(args)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/metadata":
                self._send(
                    200,
                    {
                        "method": args.method,
                        "prune_rate": args.prune_rate,
                        "checkpoint": policy.model.cfg.pretrained_checkpoint,
                        "fastv_k": args.fastv_k,
                        "fastv_query_mode": args.fastv_query_mode,
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/act":
                self._send(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                self._send(200, policy.act(payload))
            except Exception as exc:
                self._send(500, {"error": str(exc)})

        def log_message(self, fmt, *args):
            return

    print(
        f"[SERVER] OpenVLA FastV pruning policy on port {args.port}: "
        f"method={args.method} prune={args.prune_rate} k={args.fastv_k}"
    )
    ThreadingHTTPServer(("0.0.0.0", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
