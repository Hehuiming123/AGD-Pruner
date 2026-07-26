#!/usr/bin/env python3
"""Retired legacy PI0.5 pruning server.

This entrypoint used to instantiate ``Pi0Pruned`` and then accidentally put
the original ``Pi0`` graph back into the policy.  It therefore could execute
the dense model while claiming pruning.  Keep it fail-closed so latency tables
cannot accidentally include mask/wrapper-only measurements.  Use
``server_pi05_pruning_policy.py`` instead.
"""

import argparse, logging, socket, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPENPI_ROOT = ROOT / "openpi"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OPENPI_ROOT / "src"))

from openpi.serving import websocket_policy_server
from openpi.training import config as _config
from openpi.policies import policy_config as _policy_config
from code_for_analysis.pi05_pruning.pi0_pruned import Pi0Pruned, BUCKET_RATIOS

log = logging.getLogger(__name__)


def create_pruned_policy(checkpoint: str, bucket: str = "normal"):
    del checkpoint, bucket
    raise RuntimeError(
        "server_pruned_pi05.py is retired because it could restore the dense Pi0 graph. "
        "Use server_pi05_pruning_policy.py, which performs jnp.take before prefix KV prefill."
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="gs://openpi-assets/checkpoints/pi05_libero")
    p.add_argument("--bucket", default="normal", choices=["coarse", "normal", "fine"])
    p.add_argument("--port", type=int, default=18082)
    p.add_argument("--default_prompt", default=None)
    args = p.parse_args()

    checkpoint = args.checkpoint
    if not checkpoint.startswith("gs://") and not Path(checkpoint).exists():
        checkpoint = str(Path(checkpoint).expanduser().resolve())

    policy = create_pruned_policy(checkpoint, args.bucket)

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    log.info("Creating pruned PI0.5 server on %s (%s), port=%d, bucket=%s", hostname, local_ip, args.port, args.bucket)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
