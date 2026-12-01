import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
FIG = RESULTS / "figures"
QUICK = []


def train(name, *overrides, profile=False):
    out = RUNS / f"{name}.json"
    cmd = [sys.executable, str(ROOT / "train.py"), "--out", str(out),
           "--set", f"mlflow.run_name={name}", *QUICK, *overrides]
    if profile:
        cmd.append("--profile")
    print(">>", name, " ".join(overrides), flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    res = json.loads(out.read_text(encoding="utf-8"))
    res["process_wall_s"] = time.perf_counter() - t0
    return res


def md_table(rows):
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    return p


def task2():
    rows = []
    for w in (0, 2):
        r = train(f"profile_w{w}", f"data.num_workers={w}", profile=True)
        total = sum(r["phase_ms"].values())
        row = {"num_workers": w, "epoch wall (s)": f"{r['wall_s']:.1f}"}
        for p, v in r["phase_ms"].items():
            row[p] = f"{v / 1e3:.2f} s ({100 * v / total:.1f} %)"
        rows.append(row)
        top = r["top_ops"]
    text = ["# Task 2: profile of one training epoch (torch.profiler)", "",
            "Batch 128, Adam, CPU. Phases are `record_function` regions in `train_epoch`; "
            "times are CPU time of each region summed over the epoch.", "",
            md_table(rows), "",
            "Most expensive operators (num_workers = 2, self CPU time):", "",
            md_table([{"operator": t["op"], "self CPU (ms)": f"{t['self_cpu_ms']:.0f}", "calls": t["calls"]}
                      for t in top]), ""]
    (RESULTS / "task2_profile.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(figsize=(7, 2.8))
    phases = ["data_loading", "forward", "backward", "optimizer_step"]
    colors = ["#e07b39", "#3b75af", "#519e3e", "#8d69b8"]
    for i, w in enumerate((0, 2)):
        r = json.loads((RUNS / f"profile_w{w}.json").read_text())
        left = 0
        for ph, c in zip(phases, colors):
            v = r["phase_ms"][ph] / 1e3
            ax.barh(i, v, left=left, color=c, label=ph if i == 0 else None)
            left += v
    ax.set_yticks([0, 1], ["workers=0", "workers=2"])
    ax.set_xlabel("time in one epoch (s)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.25))
    fig.tight_layout()
    fig.savefig(FIG / "task2_profile.png", dpi=130)
    return rows


def task3(epochs):
    rows, xs, steady, first = [], [], [], []
    for w in (0, 1, 2, 4, 8):
        r = train(f"workers_{w}", f"data.num_workers={w}", f"train.epochs={epochs}")
        h = r["history"]
        xs.append(w)
        first.append(h[0]["samples_per_s"])
        steady.append(h[-1]["samples_per_s"])
        rows.append({"num_workers": w, "epoch 1 time (s)": f"{h[0]['epoch_time_s']:.1f}",
                     f"epoch {len(h)} time (s)": f"{h[-1]['epoch_time_s']:.1f}",
                     "steady samples/s": f"{h[-1]['samples_per_s']:.0f}",
                     "val acc": f"{h[-1]['val_acc']:.4f}"})
    best = xs[max(range(len(xs)), key=lambda i: steady[i])]
    text = ["# Task 3: num_workers study", "",
            f"Batch 128, Adam, {epochs} epochs each, persistent workers. Epoch 1 includes worker start-up; "
            "the last epoch is the steady state.", "", md_table(rows), "",
            f"Fastest steady state: **num_workers = {best}**.", ""]
    (RESULTS / "task3_workers.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(figsize=(6, 3.8))
    ax.plot(xs, steady, "o-", label="steady state (last epoch)")
    ax.plot(xs, first, "s--", label="epoch 1 (incl. worker start-up)")
    ax.set_xlabel("num_workers"); ax.set_ylabel("training samples / s")
    ax.set_xticks(xs); ax.grid(alpha=0.3); ax.legend()
    ax.set_title("Data-loader workers vs throughput")
    fig.tight_layout()
    fig.savefig(FIG / "task3_workers.png", dpi=130)
    return best


def task4(workers):
    rows, bs_list, thr, acc, mem = [], [], [], [], []
    for bs in (32, 64, 128, 256, 512):
        r = train(f"batch_{bs}", f"train.batch_size={bs}", "train.epochs=5", f"data.num_workers={workers}")
        h = r["history"]
        sps = sum(x["samples_per_s"] for x in h) / len(h)
        bs_list.append(bs); thr.append(sps); acc.append(100 * r["test_acc"])
        mem.append(r["peak_rss_mb"] - r["rss_before_mb"])
        rows.append({"batch size": bs, "steps/epoch": -(-len_train() // bs),
                     "throughput (samples/s)": f"{sps:.0f}",
                     "peak RSS (MB)": f"{r['peak_rss_mb']:.0f}",
                     "peak growth during training (MB)": f"{mem[-1]:.0f}",
                     "val acc (5 ep)": f"{100 * h[-1]['val_acc']:.2f} %",
                     "test acc (5 ep)": f"{100 * r['test_acc']:.2f} %"})
    text = ["# Task 4: batch-size study", "",
            f"Adam lr 1e-3, 5 epochs, num_workers = {workers}. Each run is a separate process, so the "
            "peak resident memory (RSS) belongs to that batch size only. 'Peak growth' = peak RSS minus "
            "RSS after the model and data were set up (activations, gradients, batch tensors).", "",
            md_table(rows), ""]
    (RESULTS / "task4_batch_size.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(1, 3, figsize=(12, 3.5))
    ax[0].plot(bs_list, thr, "o-"); ax[0].set_ylabel("samples / s")
    ax[1].plot(bs_list, mem, "o-", color="tab:red"); ax[1].set_ylabel("peak memory growth (MB)")
    ax[2].plot(bs_list, acc, "o-", color="tab:green"); ax[2].set_ylabel("test accuracy after 5 epochs (%)")
    for a in ax:
        a.set_xscale("log", base=2); a.set_xticks(bs_list, [str(b) for b in bs_list])
        a.set_xlabel("batch size"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "task4_batch_size.png", dpi=130)


def len_train():
    return 55000 if not QUICK else int(QUICK[-1].split("=")[1])


def task5(workers, epochs):
    runs = []
    for opt, lr in (("sgd", 0.05), ("adam", 0.001)):
        for sched in ("step", "cosine", "plateau"):
            name = f"{opt}_{sched}"
            r = train(name, f"train.optimizer.name={opt}", f"train.optimizer.lr={lr}",
                      f"train.scheduler.name={sched}", f"train.epochs={epochs}",
                      f"data.num_workers={workers}")
            runs.append((opt, sched, lr, r))
    rows = []
    for opt, sched, lr, r in runs:
        h = r["history"]
        best = max(h, key=lambda x: x["val_acc"])
        rows.append({"optimizer": "SGD + momentum 0.9" if opt == "sgd" else "Adam",
                     "start lr": lr, "scheduler": {"step": "StepLR(4, 0.1)", "cosine": "CosineAnnealingLR",
                                                   "plateau": "ReduceLROnPlateau(0.5, 1)"}[sched],
                     "final lr": f"{h[-1]['lr']:.1e}",
                     "best val acc": f"{100 * best['val_acc']:.2f} % (ep {best['epoch']})",
                     "final val loss": f"{h[-1]['val_loss']:.4f}",
                     "test acc": f"{100 * r['test_acc']:.2f} %"})
    text = ["# Task 5: learning-rate schedules and optimizers", "",
            f"Equal budget: {epochs} epochs, batch 128, same seed and data order for every run.", "",
            md_table(rows), ""]
    (RESULTS / "task5_schedules.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(1, 3, figsize=(13, 3.6))
    styles = {"step": "-", "cosine": "--", "plateau": ":"}
    colors = {"sgd": "tab:blue", "adam": "tab:orange"}
    for opt, sched, lr, r in runs:
        h = r["history"]; ep = [x["epoch"] for x in h]
        lab = f"{'SGD+mom' if opt == 'sgd' else 'Adam'} {sched}"
        ax[0].plot(ep, [x["lr"] / lr for x in h], styles[sched], color=colors[opt], label=lab)
        ax[1].plot(ep, [x["val_loss"] for x in h], styles[sched], color=colors[opt], label=lab)
        ax[2].plot(ep, [100 * x["val_acc"] for x in h], styles[sched], color=colors[opt], label=lab)
    ax[0].set_ylabel("lr / start lr"); ax[0].set_yscale("log")
    ax[1].set_ylabel("validation loss"); ax[2].set_ylabel("validation accuracy (%)")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "task5_schedules.png", dpi=130)


def task6(workers, epochs):
    a = train("accum_64x4", "train.batch_size=64", "train.grad_accum_steps=4", f"train.epochs={epochs}",
              f"data.num_workers={workers}")
    b = train("batch_256", "train.batch_size=256", f"train.epochs={epochs}", f"data.num_workers={workers}")
    rows = []
    for ha, hb in zip(a["history"], b["history"]):
        rows.append({"epoch": ha["epoch"], "train loss 64×4": f"{ha['train_loss']:.5f}",
                     "train loss 256": f"{hb['train_loss']:.5f}",
                     "val acc 64×4": f"{100 * ha['val_acc']:.2f} %", "val acc 256": f"{100 * hb['val_acc']:.2f} %",
                     "samples/s 64×4": f"{ha['samples_per_s']:.0f}", "samples/s 256": f"{hb['samples_per_s']:.0f}"})
    diff = max(abs(x["val_loss"] - y["val_loss"]) for x, y in zip(a["history"], b["history"]))
    text = ["# Task 6: gradient accumulation (64 × 4) vs real batch 256", "",
            f"Adam lr 1e-3, {epochs} epochs, same seed and shuffling. Loss of each micro-batch is scaled by "
            "its share of the effective batch, and `optimizer.step()` runs once per 4 micro-batches.", "",
            md_table(rows), "",
            f"- max |val loss difference| over all epochs: **{diff:.2e}**",
            f"- test accuracy: 64×4 = {100 * a['test_acc']:.2f} %, 256 = {100 * b['test_acc']:.2f} %",
            f"- peak RSS: 64×4 = {a['peak_rss_mb']:.0f} MB, 256 = {b['peak_rss_mb']:.0f} MB", ""]
    (RESULTS / "task6_accumulation.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    for r, lab, st in ((a, "batch 64 × accumulation 4", "o-"), (b, "real batch 256", "x--")):
        ep = [x["epoch"] for x in r["history"]]
        ax[0].plot(ep, [x["train_loss"] for x in r["history"]], st, label=lab)
        ax[1].plot(ep, [100 * x["val_acc"] for x in r["history"]], st, label=lab)
    ax[0].set_ylabel("train loss"); ax[1].set_ylabel("validation accuracy (%)")
    for x in ax:
        x.set_xlabel("epoch"); x.grid(alpha=0.3); x.legend()
    fig.tight_layout()
    fig.savefig(FIG / "task6_accumulation.png", dpi=130)


def task7(workers, epochs):
    import shutil
    shutil.rmtree(ROOT / "checkpoints" / "resume_demo", ignore_errors=True)
    ref = train("uninterrupted", f"train.epochs={epochs}", f"data.num_workers={workers}")
    part = train("resume_demo", f"train.epochs={epochs}", "train.stop_after_epoch=3", f"data.num_workers={workers}")
    full = train("resume_demo", f"train.epochs={epochs}", "checkpoint.resume=true", f"data.num_workers={workers}")
    rows = []
    for x, y in zip(ref["history"], full["history"]):
        rows.append({"epoch": x["epoch"], "source": "before crash" if y["epoch"] <= 3 else "after resume",
                     "train loss (uninterrupted)": f"{x['train_loss']:.6f}",
                     "train loss (interrupted + resumed)": f"{y['train_loss']:.6f}",
                     "val acc (uninterrupted)": f"{100 * x['val_acc']:.2f} %",
                     "val acc (resumed)": f"{100 * y['val_acc']:.2f} %"})
    diff = max(abs(x["val_loss"] - y["val_loss"]) for x, y in zip(ref["history"], full["history"]))
    text = ["# Task 7: interrupt at epoch 3 and resume from checkpoint", "",
            "The run stops after epoch 3 (`train.stop_after_epoch=3`), the process exits, and a new process "
            "continues with `checkpoint.resume=true`. The checkpoint holds model, optimizer and scheduler "
            "state, the epoch number, the history, the DataLoader shuffling generator and the Python / NumPy / "
            "torch RNG states. The resumed run writes to the same MLflow run id, so its curves are one line.", "",
            md_table(rows), "",
            f"- max |val loss difference| vs the uninterrupted run: **{diff:.2e}**",
            f"- same MLflow run before and after the crash: {part['mlflow_run_id'] == full['mlflow_run_id']} "
            f"(`{full['mlflow_run_id']}`)", ""]
    (RESULTS / "task7_resume.md").write_text("\n".join(text), encoding="utf-8")
    p = plt()
    fig, ax = p.subplots(1, 2, figsize=(10, 3.6))
    ep = [x["epoch"] for x in ref["history"]]
    for key, a, ylab in (("train_loss", ax[0], "train loss"), ("val_acc", ax[1], "validation accuracy")):
        a.plot(ep, [x[key] for x in ref["history"]], "-", lw=6, alpha=0.3, color="gray", label="uninterrupted")
        before = [x for x in full["history"] if x["epoch"] <= 3]
        after = [x for x in full["history"] if x["epoch"] >= 3]
        a.plot([x["epoch"] for x in before], [x[key] for x in before], "o-", color="tab:blue", label="run 1 (crashes after ep 3)")
        a.plot([x["epoch"] for x in after], [x[key] for x in after], "s-", color="tab:red", label="run 2 (resumed)")
        a.axvline(3, color="k", ls=":", lw=1)
        a.set_xlabel("epoch"); a.set_ylabel(ylab); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "task7_resume.png", dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", type=int, default=[2, 3, 4, 5, 6, 7])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if args.quick:
        QUICK.extend(["data.subset=5000"])
    for d in (RESULTS, RUNS, FIG):
        d.mkdir(parents=True, exist_ok=True)
    e = 1 if args.quick else None
    t0 = time.perf_counter()
    if 2 in args.only:
        task2()
    workers = args.workers
    if 3 in args.only:
        best = task3(2)
        workers = best if workers is None else workers
    if workers is None:
        workers = 2
    if 4 in args.only:
        task4(workers)
    if 5 in args.only:
        task5(workers, e or 10)
    if 6 in args.only:
        task6(workers, e or 5)
    if 7 in args.only:
        task7(workers, 6 if not args.quick else 4)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min; see results/*.md and results/figures/")


if __name__ == "__main__":
    main()
