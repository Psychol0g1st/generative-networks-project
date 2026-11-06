"""Training loop for CFG DDPM."""

from __future__ import annotations

from pathlib import Path

import torch
from tqdm import tqdm

from .dataset import make_dataloader
from .ddpm import DDPM, make_beta_schedule
from .device import describe_device, get_device
from .unet_cfg import UNet, get_context_mask


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float = 0.999) -> None:
    for ep, p in zip(ema.parameters(), model.parameters()):
        ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


def train(
    steps: int = 500,
    batch_size: int = 64,
    img_size: int = 32,
    T: int = 200,
    n_per_class: int = 256,
    lr: float = 1e-4,
    c_drop_prob: float = 0.2,
    checkpoint_dir: str | Path = "checkpoints",
    save_every: int = 250,
    prefer_cuda: bool = True,
    seed: int = 42,
    ema_decay: float = 0.999,
) -> dict:
    device = get_device(prefer_cuda=prefer_cuda)
    print(f"Device: {describe_device(device)}")

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    loader = make_dataloader(
        n_per_class=n_per_class,
        batch_size=batch_size,
        size=img_size,
        seed=seed,
    )
    data_iter = iter(loader)

    B = make_beta_schedule(T).to(device)
    ddpm = DDPM(B, device)
    model = UNet(
        T=T,
        img_ch=3,
        img_size=img_size,
        down_chs=(64, 64, 128),
        c_embed_dim=6,
    ).to(device)
    ema = UNet(
        T=T,
        img_ch=3,
        img_size=img_size,
        down_chs=(64, 64, 128),
        c_embed_dim=6,
    ).to(device)
    ema.load_state_dict(model.state_dict())
    ema.eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    losses: list[float] = []
    model.train()
    pbar = tqdm(range(1, steps + 1), desc="train")
    for step in pbar:
        try:
            x, c, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x, c, _ = next(data_iter)

        x = x.to(device)
        c = c.to(device)
        t = torch.randint(0, T, (x.shape[0],), device=device)
        c_mask = get_context_mask(c, c_drop_prob, device)

        loss = ddpm.get_loss(model, x, t, c, c_mask)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        update_ema(ema, model, ema_decay)

        losses.append(float(loss.item()))
        pbar.set_postfix(loss=f"{losses[-1]:.4f}")

        if step % save_every == 0 or step == steps:
            path = ckpt_dir / f"unet_step{step}.pt"
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "T": T,
                    "img_size": img_size,
                    "down_chs": (64, 64, 128),
                    "beta_max": 0.02,
                    "c_drop_prob": c_drop_prob,
                    "losses": losses,
                    "device": str(device),
                },
                path,
            )
            print(f"Saved {path}")

    return {"model": model, "ema": ema, "ddpm": ddpm, "losses": losses, "device": device}


def smoke_forward(prefer_cuda: bool = True) -> None:
    """One forward + backward to verify the stack."""
    device = get_device(prefer_cuda=prefer_cuda)
    print(f"Smoke device: {describe_device(device)}")
    T = 50
    B = make_beta_schedule(T).to(device)
    ddpm = DDPM(B, device)
    model = UNet(T=T, img_ch=3, img_size=32, down_chs=(64, 64, 128), c_embed_dim=6).to(device)
    x = torch.randn(4, 3, 32, 32, device=device)
    c = torch.zeros(4, 6, device=device)
    c[:, 0] = 1.0
    c_mask = torch.ones_like(c)
    t = torch.randint(0, T, (4,), device=device)
    loss = ddpm.get_loss(model, x, t, c, c_mask)
    loss.backward()
    print(f"Smoke OK – loss={loss.item():.4f}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    if args.smoke:
        smoke_forward()
    else:
        train(steps=args.steps, batch_size=args.batch_size)
