import argparse, os, math, numpy as np, torch, subprocess, sys
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split


# ----------------------------
# Dataset
# ----------------------------
class TrajVelocityDataset(Dataset):
    """
    Loads residual NPZ for diffusion training.

    Required NPZ keys:
      - 'residual_velocities' (N,T,2)
      - 'line_path' (N,T,2)
    Optional:
      - 'u' (N,T) normalized time; if missing, a linear grid is generated.

    Returns per item:
      vel: (T,2) Δx,Δy with zero at first step (derived from reconstructed positions)
      u:   (T,)  normalized time in [0,1]
      start: (2,)
      target:(2,)
      duration:(1,) (1.0 by construction; kept for future conditioning)
    """

    def __init__(self, npz_path):
        data = np.load(npz_path)
        files = set(data.files)

        if not {"residual_velocities", "line_path"}.issubset(files):
            raise ValueError(
                "NPZ must contain 'residual_velocities' and 'line_path' (use prep_reparam.py)"
            )

        residual = data["residual_velocities"].astype(np.float32)  # (N,T,2)
        line = data["line_path"].astype(np.float32)  # (N,T,2)
        pos = line + np.cumsum(residual, axis=1)
        if "u" in files:
            u = data["u"].astype(np.float32)
        else:
            T = pos.shape[1]
            u = np.linspace(0.0, 1.0, num=T, dtype=np.float32)[None, :].repeat(
                pos.shape[0], axis=0
            )

        # Set fields
        self.pos = pos  # (N,T,2)
        self.u = u  # (N,T)
        vel = np.diff(self.pos, axis=1, prepend=self.pos[:, :1, :]).astype(np.float32)
        self.vel = vel  # (N,T,2)
        self.starts = self.pos[:, 0, :]
        self.targets = self.pos[:, -1, :]
        self.duration = np.ones((self.pos.shape[0], 1), dtype=np.float32)

    def __len__(self):
        return self.pos.shape[0]

    def __getitem__(self, i):
        return {
            "vel": torch.from_numpy(self.vel[i]),  # (200,2)
            "u": torch.from_numpy(self.u[i]),  # (200,)
            "start": torch.from_numpy(self.starts[i]),  # (2,)
            "target": torch.from_numpy(self.targets[i]),  # (2,)
            "duration": torch.from_numpy(self.duration[i]),  # (1,)
        }


# ----------------------------
# DDPM (linear beta schedule)
# ----------------------------
class DDPM:
    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02, device="cpu"):
        self.timesteps = timesteps
        self.device = torch.device(device)
        betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        self.betas = betas
        self.alphas = 1.0 - betas
        self.a_bar = torch.cumprod(self.alphas, dim=0)
        self.sqrt_a_bar = torch.sqrt(self.a_bar)
        self.sqrt_one_minus_a_bar = torch.sqrt(1.0 - self.a_bar)

    def add_noise(self, x0, noise, t):
        # x0, noise: (B,2,T); t: (B,)
        return (
            self.sqrt_a_bar[t].view(-1, 1, 1) * x0
            + self.sqrt_one_minus_a_bar[t].view(-1, 1, 1) * noise
        )

    def p_sample_vel(self, model, x_vel, u, t, cond):
        # one reverse step on velocity channels only
        betat = self.betas[t].view(-1, 1, 1)
        alpha_t = self.alphas[t].view(-1, 1, 1)
        a_bar_t = self.a_bar[t].view(-1, 1, 1)
        sqrt_one_minus_a_bar_t = self.sqrt_one_minus_a_bar[t].view(-1, 1, 1)

        x_in = torch.cat([x_vel, u], dim=1)  # (B,3,T)
        eps = model(x_in, t, cond)  # (B,2,T)

        mean = (1.0 / torch.sqrt(alpha_t)) * (
            x_vel - ((1 - alpha_t) / sqrt_one_minus_a_bar_t) * eps
        )

        nonzero = (t > 0).float().view(-1, 1, 1)
        z = torch.randn_like(x_vel)
        x_prev = mean + nonzero * torch.sqrt(betat).view(-1, 1, 1) * z
        return x_prev


# ----------------------------
# Embeddings & FiLM
# ----------------------------
def sinusoidal_time_embedding(t, dim):
    # t: (B,) integer timestep -> (B,dim)
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=t.device).float()
        * (-math.log(10000.0) / max(half - 1, 1))
    )
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


class FiLM(nn.Module):
    def __init__(self, ch, cond_dim, hidden=128):
        super().__init__()
        self.to_gamma = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, ch)
        )
        self.to_beta = nn.Sequential(
            nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, ch)
        )

    def forward(self, h, cond):  # h: (B,C,T), cond: (B,cond_dim)
        gamma = self.to_gamma(cond).unsqueeze(-1)  # (B,C,1)
        beta = self.to_beta(cond).unsqueeze(-1)  # (B,C,1)
        return h * (1 + gamma) + beta


# ----------------------------
# UNet1D
# ----------------------------
class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, t_dim, c_dim, groups=8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.t_proj = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.film = FiLM(out_ch, c_dim)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb, c_emb):
        h = self.conv1(x)
        h = self.gn1(h)
        h = F.silu(h)
        h = h + self.t_proj(t_emb).unsqueeze(-1)  # add time embedding
        h = self.film(h, c_emb)  # FiLM conditioning
        h = self.conv2(h)
        h = self.gn2(h)
        return F.silu(h + self.skip(x))


class UNet1D(nn.Module):
    """
    Input channels:
      - 2 noisy velocity channels (Δx,Δy)
      - 1 clean time channel u (concatenated to input)
    Output:
      - predicted noise for the 2 velocity channels
    """

    def __init__(self, in_ch=3, base=64, t_dim=128, c_dim=128):
        super().__init__()
        self.t_dim = t_dim
        self.c_dim = c_dim

        self.in_conv = nn.Conv1d(in_ch, base, 3, padding=1)
        self.rb1 = ResBlock1D(base, base, t_dim, c_dim)
        self.down1 = nn.Conv1d(base, base * 2, 4, stride=2, padding=1)
        self.rb2 = ResBlock1D(base * 2, base * 2, t_dim, c_dim)
        self.down2 = nn.Conv1d(base * 2, base * 4, 4, stride=2, padding=1)
        self.rb3 = ResBlock1D(base * 4, base * 4, t_dim, c_dim)

        self.mid = ResBlock1D(base * 4, base * 4, t_dim, c_dim)

        self.up1 = nn.ConvTranspose1d(base * 4, base * 2, 4, stride=2, padding=1)
        self.rb4 = ResBlock1D(base * 4, base * 2, t_dim, c_dim)
        self.up2 = nn.ConvTranspose1d(base * 2, base, 4, stride=2, padding=1)
        self.rb5 = ResBlock1D(base * 2, base, t_dim, c_dim)

        self.out = nn.Conv1d(base, 2, 3, padding=1)

        self.t_proj = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU())
        self.c_proj = nn.Sequential(
            nn.Linear(5, c_dim), nn.SiLU(), nn.Linear(c_dim, c_dim), nn.SiLU()
        )

    def forward(self, x, t, cond_vec):
        # x: (B,3,T), t: (B,), cond_vec: (B,5)
        t_emb = self.t_proj(sinusoidal_time_embedding(t, self.t_dim))
        c_emb = self.c_proj(cond_vec)

        h0 = self.in_conv(x)
        h1 = self.rb1(h0, t_emb, c_emb)
        d1 = self.down1(h1)
        h2 = self.rb2(d1, t_emb, c_emb)
        d2 = self.down2(h2)
        h3 = self.rb3(d2, t_emb, c_emb)

        m = self.mid(h3, t_emb, c_emb)

        u1 = self.up1(m)
        u1 = torch.cat([u1, h2], dim=1)
        h4 = self.rb4(u1, t_emb, c_emb)

        u2 = self.up2(h4)
        u2 = torch.cat([u2, h1], dim=1)
        h5 = self.rb5(u2, t_emb, c_emb)

        return self.out(h5)  # (B,2,T)


# ----------------------------
# Train / Eval / Sample
# ----------------------------
@torch.no_grad()
def eval_loss(model, ddpm, val_dl, device):
    model.eval()
    losses = []
    for batch in val_dl:
        vel = batch["vel"].to(device)  # (B,200,2)
        u = batch["u"].to(device)  # (B,200)
        start = batch["start"].to(device)  # (B,2)
        target = batch["target"].to(device)  # (B,2)
        duration = batch["duration"].to(device)  # (B,1)

        x0 = vel.permute(0, 2, 1)  # (B,2,T)
        u_ch = u.unsqueeze(1)  # (B,1,T)
        t = torch.randint(0, ddpm.timesteps, (vel.shape[0],), device=device).long()
        noise = torch.randn_like(x0)
        xt = ddpm.add_noise(x0, noise, t)
        x_in = torch.cat([xt, u_ch], dim=1)
        cond = torch.cat([start, target, duration], dim=1)  # (B,5)
        pred = model(x_in, t, cond)
        loss = F.mse_loss(pred, noise)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else 0.0


def _get_device():
    # Prefer Apple MPS if available, else CUDA, else CPU
    try:
        mps_ok = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    except Exception:
        mps_ok = False
    if mps_ok:
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(args):
    device = _get_device()
    full_ds = TrajVelocityDataset(args.data)

    # split
    n = len(full_ds)
    n_val = max(1, int(0.15 * n))
    n_train = n - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )

    train_dl = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
    )
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    ddpm = DDPM(timesteps=args.timesteps, device=device)

    model = UNet1D(in_ch=3, base=args.base, t_dim=128, c_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    os.makedirs(args.outdir, exist_ok=True)
    best_val = float("inf")
    global_step = 0

    while global_step < args.steps:
        for batch in train_dl:
            global_step += 1
            vel = batch["vel"].to(device)  # (B,200,2)
            u = batch["u"].to(device)  # (B,200)
            start = batch["start"].to(device)  # (B,2)
            target = batch["target"].to(device)  # (B,2)
            duration = batch["duration"].to(device)  # (B,1)

            x0 = vel.permute(0, 2, 1)  # (B,2,T)
            u_ch = u.unsqueeze(1)  # (B,1,T)
            t = torch.randint(0, ddpm.timesteps, (vel.shape[0],), device=device).long()
            noise = torch.randn_like(x0)
            xt = ddpm.add_noise(x0, noise, t)
            x_in = torch.cat([xt, u_ch], dim=1)
            cond = torch.cat([start, target, duration], dim=1)

            pred = model(x_in, t, cond)
            loss = F.mse_loss(pred, noise)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            if global_step == 1 or global_step % 100 == 0:
                vloss = eval_loss(model, ddpm, val_dl, device)
                print(
                    f"step {global_step}/{args.steps}  train {loss.item():.6f}  val {vloss:.6f}"
                )

                if vloss < best_val:
                    best_val = vloss
                    torch.save(
                        {"model": model.state_dict()},
                        os.path.join(args.outdir, "unet1d_ddpm.pt"),
                    )

            if global_step >= args.steps:
                break

    print("Training done. Best val:", best_val)


def sample(args):
    device = _get_device()
    ddpm = DDPM(timesteps=args.timesteps, device=device)

    model = UNet1D(in_ch=3, base=args.base, t_dim=128, c_dim=128).to(device)
    ckpt = torch.load(os.path.join(args.outdir, "unet1d_ddpm.pt"), map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    B, T = args.n_samples, 200
    start = (
        torch.tensor(args.start, dtype=torch.float32, device=device)
        .view(1, 2)
        .repeat(B, 1)
    )
    target = (
        torch.tensor(args.target, dtype=torch.float32, device=device)
        .view(1, 2)
        .repeat(B, 1)
    )
    duration = torch.ones(B, 1, device=device)
    cond = torch.cat([start, target, duration], dim=1)

    x = torch.randn(B, 2, T, device=device)  # noisy velocities
    u = torch.linspace(0, 1, T, device=device).view(1, 1, T).repeat(B, 1, 1)

    with torch.no_grad():
        for ti in reversed(range(ddpm.timesteps)):
            t = torch.full((B,), ti, device=device, dtype=torch.long)
            x = ddpm.p_sample_vel(model, x, u, t, cond)

        vel = x.permute(0, 2, 1)  # (B,T,2)
        # Endpoint projection: adjust velocities so cumsum ends exactly at target
        desired_delta = target - start  # (B,2)
        achieved_delta = vel.sum(dim=1)  # (B,2)
        corr = (desired_delta - achieved_delta) / T  # (B,2)
        vel = vel + corr.unsqueeze(1)  # broadcast over time
        pos = torch.cumsum(vel, dim=1) + start.unsqueeze(1)  # anchor at start

        # optional: small blend (kept, but should be redundant now)
        alpha = args.endpoint_blend
        if alpha > 0:
            pos[:, -1, :] = (1 - alpha) * pos[:, -1, :] + alpha * target

    np.savez(os.path.join(args.outdir, "samples.npz"), positions=pos.cpu().numpy())
    print("Saved samples.npz with positions (B,T,2)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "sample", "pipeline"], required=True)
    ap.add_argument("--data", type=str, help="path to residual npz ('residual_velocities' + 'line_path')")
    ap.add_argument("--outdir", type=str, default="runs/ghosthand_unet1d")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--timesteps", type=int, default=1000)
    ap.add_argument("--base", type=int, default=64)

    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--start", type=float, nargs=2, default=[0.5, 0.5])
    ap.add_argument("--target", type=float, nargs=2, default=[0.6, 0.6])
    ap.add_argument("--endpoint_blend", type=float, default=0.2)

    # Pipeline extras
    ap.add_argument("--input_raw", type=str, help="raw CSV/JSON/pickle/parquet to preprocess (pipeline mode)")
    ap.add_argument("--target_len", type=int, default=200, help="resample length for preprocessing (pipeline mode)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    if args.mode == "train":
        assert args.data, "--data npz is required for training"
        train(args)
    elif args.mode == "sample":
        sample(args)
    else:  # pipeline
        # 1) Preprocess raw sessions into residual NPZ under outdir
        assert args.input_raw, "--input_raw is required in pipeline mode"
        npz_path = os.path.join(args.outdir, "ghosthand_residuals.npz")
        print(f"[pipeline] Preprocessing {args.input_raw} -> {npz_path}")
        cmd = [
            sys.executable,
            os.path.join(os.getcwd(), "prep_reparam.py"),
            "--input_csv",
            args.input_raw,
            "--output_npz",
            npz_path,
            "--target_len",
            str(args.target_len),
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise SystemExit(f"Preprocessing failed with code {res.returncode}")

        # 2) Train
        print("[pipeline] Training on preprocessed data...")
        args.data = npz_path
        train(args)

        # 3) Sample
        print("[pipeline] Sampling...")
        sample(args)


if __name__ == "__main__":
    main()
