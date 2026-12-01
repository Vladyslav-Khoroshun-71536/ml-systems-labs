import argparse
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, RandomSampler, Subset, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 10))

    def forward(self, x):
        return self.net(x)


def load_config(path, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return cfg


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        name = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, name + "."))
        else:
            out[name] = v
    return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def peak_rss_mb():
    if platform.system() == "Windows":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return kb / 2**20 if platform.system() == "Darwin" else kb / 1024


def make_data(cfg):
    d = cfg["data"]
    root = (ROOT / d["root"]).resolve()
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.2860,), (0.3530,))])
    full = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    train, val = random_split(full, [len(full) - d["val_size"], d["val_size"]],
                              generator=torch.Generator().manual_seed(cfg["seed"]))
    if d.get("subset"):
        train = Subset(train, range(d["subset"]))
        val = Subset(val, range(min(d["subset"] // 5, len(val))))
        test = Subset(test, range(min(d["subset"] // 5, len(test))))
    return train, val, test


def make_loader(ds, cfg, shuffle, generator=None):
    d = cfg["data"]
    workers = d["num_workers"]
    sampler = RandomSampler(ds, generator=generator) if shuffle else None
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], sampler=sampler,
                      num_workers=workers, pin_memory=d["pin_memory"],
                      persistent_workers=workers > 0)


def make_optimizer(model, cfg):
    o = cfg["train"]["optimizer"]
    if o["name"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=o["lr"], momentum=o["momentum"],
                               weight_decay=o["weight_decay"])
    if o["name"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])
    raise ValueError(f"unknown optimizer {o['name']}")


def make_scheduler(opt, cfg):
    s = cfg["train"]["scheduler"]
    epochs = cfg["train"]["epochs"]
    if s["name"] == "none":
        return None
    if s["name"] == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=s["step_size"], gamma=s["gamma"])
    if s["name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if s["name"] == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=s["factor"],
                                                          patience=s["patience"])
    raise ValueError(f"unknown scheduler {s['name']}")


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        out = model(x)
        loss_sum += loss_fn(out, y).item() * y.numel()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / total, correct / total


def group_sizes(n_samples, batch_size, accum):
    sizes = [batch_size] * (n_samples // batch_size)
    if n_samples % batch_size:
        sizes.append(n_samples % batch_size)
    groups = []
    for i in range(0, len(sizes), accum):
        groups.append(sizes[i:i + accum])
    return groups


def train_epoch(model, loader, opt, loss_fn, accum):
    from torch.profiler import record_function
    model.train()
    groups = group_sizes(len(loader.dataset), loader.batch_size, accum)
    group_total = {}
    idx = 0
    for g in groups:
        for _ in g:
            group_total[idx] = sum(g)
            idx += 1
    loss_sum, seen = 0.0, 0
    it = iter(loader)
    step = 0
    opt.zero_grad(set_to_none=True)
    while True:
        with record_function("data_loading"):
            try:
                x, y = next(it)
            except StopIteration:
                break
        with record_function("forward"):
            out = model(x)
            loss = loss_fn(out, y)
        with record_function("backward"):
            (loss * (y.numel() / group_total[step])).backward()
        last_in_group = (step + 1) % accum == 0 or step + 1 == len(loader)
        if last_in_group:
            with record_function("optimizer_step"):
                opt.step()
                opt.zero_grad(set_to_none=True)
        loss_sum += loss.item() * y.numel()
        seen += y.numel()
        step += 1
    return loss_sum / seen, seen


def save_checkpoint(path, model, opt, sched, epoch, history, gen, run_id):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict() if sched is not None else None,
        "history": history,
        "loader_generator": gen.get_state(),
        "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                "python": random.getstate()},
        "mlflow_run_id": run_id,
    }, path)


def load_checkpoint(path, model, opt, sched, gen):
    ck = torch.load(path, weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    if sched is not None and ck["scheduler"] is not None:
        sched.load_state_dict(ck["scheduler"])
    gen.set_state(ck["loader_generator"])
    torch.set_rng_state(ck["rng"]["torch"])
    np.random.set_state(ck["rng"]["numpy"])
    random.setstate(ck["rng"]["python"])
    return ck["epoch"], ck["history"], ck["mlflow_run_id"]


def plot_curves(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in history], "o-", label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], "s-", label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [100 * h["val_acc"] for h in history], "s-", color="tab:green")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation accuracy (%)"); ax[1].grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run(cfg, out_json=None):
    import mlflow
    set_seed(cfg["seed"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    name = cfg["mlflow"]["run_name"]
    train_ds, val_ds, test_ds = make_data(cfg)
    gen = torch.Generator().manual_seed(cfg["seed"])
    train_loader = make_loader(train_ds, cfg, shuffle=True, generator=gen)
    val_loader = make_loader(val_ds, cfg, shuffle=False)
    test_loader = make_loader(test_ds, cfg, shuffle=False)

    model = CNN()
    opt = make_optimizer(model, cfg)
    sched = make_scheduler(opt, cfg)
    loss_fn = nn.CrossEntropyLoss()
    t = cfg["train"]
    ck_path = ROOT / cfg["checkpoint"]["dir"] / name / "last.pt"

    start_epoch, history, run_id = 0, [], None
    if cfg["checkpoint"]["resume"] and ck_path.exists():
        start_epoch, history, run_id = load_checkpoint(ck_path, model, opt, sched, gen)
        print(f"[{name}] resumed from {ck_path.relative_to(ROOT)} after epoch {start_epoch}")

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    rss_before = rss_mb()
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else name) as active:
        run_id = active.info.run_id
        if start_epoch == 0:
            mlflow.log_params(flatten({k: v for k, v in cfg.items() if k != "mlflow"}))
            mlflow.log_param("n_params", sum(p.numel() for p in model.parameters()))
            mlflow.log_param("torch_threads", torch.get_num_threads())
            mlflow.log_dict(cfg, "config.yaml")
        else:
            mlflow.set_tag("resumed_at_epoch", start_epoch)

        stopped = False
        for epoch in range(start_epoch + 1, t["epochs"] + 1):
            lr = opt.param_groups[0]["lr"]
            t0 = time.perf_counter()
            train_loss, seen = train_epoch(model, train_loader, opt, loss_fn, t["grad_accum_steps"])
            train_time = time.perf_counter() - t0
            val_loss, val_acc = evaluate(model, val_loader, loss_fn)
            if sched is not None:
                sched.step(val_loss) if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau) \
                    else sched.step()
            rec = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
                   "lr": lr, "epoch_time_s": train_time, "samples_per_s": seen / train_time}
            history.append(rec)
            mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            print(f"[{name}] epoch {epoch}/{t['epochs']} train_loss {train_loss:.4f} "
                  f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} lr {lr:.2e} "
                  f"{rec['samples_per_s']:.0f} samples/s", flush=True)
            save_checkpoint(ck_path, model, opt, sched, epoch, history, gen, run_id)
            if t.get("stop_after_epoch") and epoch == t["stop_after_epoch"]:
                print(f"[{name}] simulated interruption after epoch {epoch}")
                mlflow.set_tag("interrupted_at_epoch", epoch)
                stopped = True
                break

        result = {"run_name": name, "mlflow_run_id": run_id, "history": history, "stopped": stopped,
                  "rss_before_mb": rss_before, "peak_rss_mb": peak_rss_mb()}
        if not stopped:
            test_loss, test_acc = evaluate(model, test_loader, loss_fn)
            result.update(test_loss=test_loss, test_acc=test_acc)
            mlflow.log_metrics({"test_loss": test_loss, "test_acc": test_acc,
                                "peak_rss_mb": result["peak_rss_mb"]})
            print(f"[{name}] test_acc {test_acc:.4f}")
            art = ROOT / "results" / "runs"
            art.mkdir(parents=True, exist_ok=True)
            plot_curves(history, art / f"{name}_curves.png", name)
            mlflow.log_artifact(str(art / f"{name}_curves.png"))
            torch.save(model.state_dict(), art / f"{name}_model.pt")
            mlflow.log_artifact(str(art / f"{name}_model.pt"))
            (art / f"{name}_model.pt").unlink()
        mlflow.log_dict({"history": history}, "history.json")

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def profile_epoch(cfg, out_json):
    from torch.profiler import ProfilerActivity, profile
    set_seed(cfg["seed"])
    train_ds, _, _ = make_data(cfg)
    loader = make_loader(train_ds, cfg, shuffle=True, generator=torch.Generator().manual_seed(cfg["seed"]))
    model = CNN()
    opt = make_optimizer(model, cfg)
    loss_fn = nn.CrossEntropyLoss()
    train_epoch(model, make_loader(Subset(train_ds, range(1024)), cfg, shuffle=False), opt, loss_fn, 1)
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
        train_epoch(model, loader, opt, loss_fn, 1)
    wall = time.perf_counter() - t0
    events = {e.key: e for e in prof.key_averages()}
    phases = ["data_loading", "forward", "backward", "optimizer_step"]
    phase_ms = {p: events[p].cpu_time_total / 1e3 if p in events else 0.0 for p in phases}
    top = sorted((e for e in prof.key_averages() if not e.key.startswith(("data_loading", "forward",
                  "backward", "optimizer_step", "ProfilerStep"))),
                 key=lambda e: e.self_cpu_time_total, reverse=True)[:10]
    result = {"num_workers": cfg["data"]["num_workers"], "batch_size": cfg["train"]["batch_size"],
              "wall_s": wall, "phase_ms": phase_ms,
              "top_ops": [{"op": e.key, "self_cpu_ms": e.self_cpu_time_total / 1e3, "calls": e.count}
                          for e in top]}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    total = sum(phase_ms.values())
    print(f"[profile workers={cfg['data']['num_workers']}] wall {wall:.1f}s; " +
          ", ".join(f"{p} {100 * v / total:.1f}%" for p, v in phase_ms.items()))
    return result


def main():
    ap = argparse.ArgumentParser(description="YAML-driven training (Lab 6)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default=None)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    cfg = load_config(ROOT / args.config, args.set)
    if args.profile:
        profile_epoch(cfg, args.out or "results/profile.json")
    else:
        run(cfg, args.out)


if __name__ == "__main__":
    main()
