import os
import json
from typing import List, Tuple

from flask import Flask, request, jsonify, make_response
import numpy as np
import torch

# Reuse model and diffusion utilities from training script
from train_unet1d_ddpm import UNet1D, DDPM


def _get_device():
    """Prefer Apple MPS, then CUDA, else CPU."""
    try:
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except Exception:
        mps_ok = False
    if mps_ok:
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_app():
    app = Flask(__name__)

    # Configuration
    ckpt_path = os.environ.get(
        "GHOSTHAND_CKPT", os.path.join("runs", "ghosthand_unet1d", "unet1d_ddpm.pt")
    )
    base_channels = int(os.environ.get("GHOSTHAND_BASE", "64"))
    default_timesteps = int(os.environ.get("GHOSTHAND_TIMESTEPS", "200"))
    device = _get_device()

    # Load model
    model = UNet1D(in_ch=3, base=base_channels, t_dim=128, c_dim=128).to(device)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt_path}. Set GHOSTHAND_CKPT or train a model."
        )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])  # type: ignore[index]
    model.eval()

    def add_cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        return resp

    @app.route("/health", methods=["GET"])  # simple readiness check
    def health():
        return add_cors(jsonify({"ok": True}))

    @app.route("/sample", methods=["OPTIONS"])  # preflight
    def sample_options():
        return add_cors(make_response("", 204))

    @app.route("/sample", methods=["POST"])  # main sampling endpoint
    def sample_endpoint():
        """
        Request JSON:
          {
            "start": [x_px, y_px],
            "target": [x_px, y_px],
            "screen_w": int,
            "screen_h": int,
            "n_samples": int = 1,
            "timesteps": int = env default (200),
            "endpoint_blend": float = 0.2
          }
        Response JSON:
          { "positions": List[List[List[float]]]}  # (B,200,2) in pixels
        """
        try:
            payload = request.get_json(force=True, silent=False)
        except Exception:
            resp = jsonify({"error": "Invalid JSON"})
            return add_cors(resp), 400

        # Validate inputs
        required = ["start", "target", "screen_w", "screen_h"]
        missing = [k for k in required if k not in payload]
        if missing:
            resp = jsonify({"error": f"Missing fields: {', '.join(missing)}"})
            return add_cors(resp), 400

        try:
            start_px = payload["start"]
            target_px = payload["target"]
            sw = int(payload["screen_w"])  # screen width
            sh = int(payload["screen_h"])  # screen height
            n_samples = int(payload.get("n_samples", 1))
            timesteps = int(payload.get("timesteps", default_timesteps))
            endpoint_blend = float(payload.get("endpoint_blend", 0.2))
        except Exception as e:
            resp = jsonify({"error": f"Bad parameter types: {e}"})
            return add_cors(resp), 400

        if sw <= 0 or sh <= 0:
            return add_cors(jsonify({"error": "screen_w and screen_h must be > 0"})), 400

        # Normalize to [0,1]
        start = torch.tensor(
            [start_px[0] / max(sw, 1), start_px[1] / max(sh, 1)], dtype=torch.float32
        ).view(1, 2)
        target = torch.tensor(
            [target_px[0] / max(sw, 1), target_px[1] / max(sh, 1)], dtype=torch.float32
        ).view(1, 2)

        B, T = n_samples, 200
        start = start.repeat(B, 1).to(device)
        target = target.repeat(B, 1).to(device)
        duration = torch.ones(B, 1, device=device)
        cond = torch.cat([start, target, duration], dim=1)

        # Build diffusion schedule for requested timesteps
        ddpm = DDPM(timesteps=timesteps, device=device)

        # Prepare inputs
        x = torch.randn(B, 2, T, device=device)  # noisy velocities
        u = torch.linspace(0, 1, T, device=device).view(1, 1, T).repeat(B, 1, 1)

        with torch.no_grad():
            for ti in reversed(range(ddpm.timesteps)):
                t = torch.full((B,), ti, device=device, dtype=torch.long)
                x = ddpm.p_sample_vel(model, x, u, t, cond)

            vel = x.permute(0, 2, 1)  # (B,T,2)
            # Endpoint projection: ensure final position hits target exactly
            desired_delta = target - start  # (B,2)
            achieved_delta = vel.sum(dim=1)  # (B,2)
            corr = (desired_delta - achieved_delta) / T  # (B,2)
            vel = vel + corr.unsqueeze(1)  # broadcast over time
            pos = torch.cumsum(vel, dim=1) + start.unsqueeze(1)  # anchor at start
            # optional: blend (should be redundant now)
            alpha = endpoint_blend
            if alpha > 0:
                pos[:, -1, :] = (1 - alpha) * pos[:, -1, :] + alpha * target

        # Denormalize back to pixels
        pos_np = pos.detach().cpu().numpy()  # (B,T,2) in [0,1]
        pos_np[..., 0] = pos_np[..., 0] * sw
        pos_np[..., 1] = pos_np[..., 1] * sh

        resp = jsonify({"positions": pos_np.tolist()})
        return add_cors(resp)

    return app


if __name__ == "__main__":
    # Basic dev server
    app = make_app()
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="127.0.0.1", port=port, debug=False)
