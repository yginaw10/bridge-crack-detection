"""U-Net (ResNet-34 encoder, ImageNet weights) for UAV-CrackX crack segmentation.

Trains on the train split, keeps the epoch with the best validation F1, and saves
predicted masks as <out>/<zoom>/<image name>.png, the same layout as the baseline,
so evaluate.py, crack_size.py and plot_results.py work on it unchanged.

Images are never resized for training: random 384 x 384 crops, flips and 90-degree
turns keep the GSD of every tile. Brightness and contrast are varied to help with shadows.

Usage (PowerShell, in yassin_crack with the venv active):
  python scripts\\train_unet.py train --epochs 40
  python scripts\\train_unet.py predict --split splits\\crackx_test.csv --out outputs\\unet_test
  python scripts\\train_unet.py predict --split splits\\bridge.csv --out outputs\\unet_bridge --max-width 1024

Expected output while training: one line per epoch, e.g.
  epoch 12/40  loss 0.231  val F1 x4 0.71 x8 0.74 x16 0.76 all 0.74  (best)  38 s
"""
import argparse
import csv
import random
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import segmentation_models_pytorch as smp
except ImportError:
    raise SystemExit("Install it first:  pip install segmentation-models-pytorch")

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---------------------------------------------------------------- data
def read_split(path, root="."):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path} is empty")
    keys = list(rows[0].keys())
    ik = next((k for k in keys if "image" in k.lower() or k.lower() in ("img", "photo")), keys[0])
    mk = next((k for k in keys if "mask" in k.lower() or "label" in k.lower() or k.lower() == "gt"), None)
    zk = next((k for k in keys if "zoom" in k.lower()), None)
    out = []
    for r in rows:
        img = Path(r[ik])
        if not img.is_absolute():
            img = Path(root) / img
        m = (r.get(mk) or "").strip() if mk else ""
        mp = None
        if m:
            mp = Path(m)
            if not mp.is_absolute():
                mp = Path(root) / mp
        out.append({"image": img, "mask": mp, "zoom": (r.get(zk) or "all") if zk else "all"})
    print(f"{path}: {len(out)} rows (columns used: image='{ik}', mask='{mk}', zoom='{zk}')")
    return out


def load_image(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def load_mask(p, shape):
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(p)
    if m.ndim == 3:
        m = m[..., 0]
    m = (m > 0).astype(np.float32)
    if m.shape != shape[:2]:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def to_tensor(im):
    x = (im.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def random_crop(im, m, size):
    h, w = m.shape
    ph, pw = max(0, size - h), max(0, size - w)
    if ph or pw:
        im = np.pad(im, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        m = np.pad(m, ((0, ph), (0, pw)), mode="constant")
        h, w = m.shape
    # half the crops are centred on a crack pixel, so the model sees enough cracks
    ys, xs = np.nonzero(m)
    if len(ys) and random.random() < 0.5:
        i = random.randrange(len(ys))
        y0 = int(np.clip(ys[i] - size // 2, 0, h - size))
        x0 = int(np.clip(xs[i] - size // 2, 0, w - size))
    else:
        y0, x0 = random.randint(0, h - size), random.randint(0, w - size)
    return im[y0:y0 + size, x0:x0 + size], m[y0:y0 + size, x0:x0 + size]


def augment(im, m):
    if random.random() < 0.5:
        im, m = im[:, ::-1], m[:, ::-1]
    if random.random() < 0.5:
        im, m = im[::-1], m[::-1]
    k = random.randint(0, 3)
    im, m = np.rot90(im, k), np.rot90(m, k)
    a, b = random.uniform(0.7, 1.3), random.uniform(-30, 30)
    im = np.clip(im.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(im), np.ascontiguousarray(m)


# ---------------------------------------------------------------- model
def make_model(pretrained=True):
    return smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, in_channels=3, classes=1)


def pad32(x):
    h, w = x.shape[-2:]
    H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    return F.pad(x, (0, W - w, 0, H - h), mode="reflect"), (h, w)


@torch.no_grad()
def predict_prob(model, im, device, max_width=None):
    h0, w0 = im.shape[:2]
    if max_width and w0 > max_width:
        s = max_width / w0
        im = cv2.resize(im, (max_width, int(round(h0 * s))), interpolation=cv2.INTER_AREA)
    x = to_tensor(im).unsqueeze(0).to(device)
    x, (h, w) = pad32(x)
    with torch.autocast(device.type, enabled=device.type == "cuda"):
        p = torch.sigmoid(model(x))[0, 0, :h, :w].float().cpu().numpy()
    if p.shape != (h0, w0):
        p = cv2.resize(p, (w0, h0), interpolation=cv2.INTER_LINEAR)
    return p


def f1_counts(pred, gt):
    tp = np.logical_and(pred, gt).sum()
    return tp, np.logical_and(pred, ~gt).sum(), np.logical_and(~pred, gt).sum()


def f1(tp, fp, fn):
    return 2 * tp / max(1, 2 * tp + fp + fn)


# ---------------------------------------------------------------- commands
def train(a):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU (this will be slow)")
    tr = read_split(a.train, a.root)
    va = read_split(a.val, a.root)
    print("loading images into memory ...")
    tr_data = []
    for r in tr:
        im = load_image(r["image"])
        tr_data.append((im, load_mask(r["mask"], im.shape)))
    va_data = []
    for r in va:
        im = load_image(r["image"])
        va_data.append((r["zoom"], im, load_mask(r["mask"], im.shape) > 0))
    print(f"tile size example: {tr_data[0][0].shape[1]} x {tr_data[0][0].shape[0]} px")

    model = make_model(pretrained=not a.no_pretrained).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    dice = smp.losses.DiceLoss("binary")
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    log = open("results/unet_train_log.csv", "w", newline="")
    lw = csv.writer(log)
    zooms = sorted({z for z, _, _ in va_data})
    lw.writerow(["epoch", "loss"] + [f"val_f1_{z}" for z in zooms] + ["val_f1_all", "seconds"])
    best = -1.0
    steps = max(1, (len(tr_data) * a.crops_per_image) // a.batch)
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        tot = 0.0
        for _ in range(steps):
            xs, ys = [], []
            for _ in range(a.batch):
                im, m = random.choice(tr_data)
                im, m = augment(*random_crop(im, m, a.crop))
                xs.append(to_tensor(im)); ys.append(torch.from_numpy(m)[None])
            x, y = torch.stack(xs).to(dev), torch.stack(ys).to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                out = model(x)
                loss = F.binary_cross_entropy_with_logits(out, y) + dice(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        model.eval()
        c = {z: [0, 0, 0] for z in zooms}
        for z, im, gt in va_data:
            pr = predict_prob(model, im, dev) > 0.5
            for i, v in enumerate(f1_counts(pr, gt)):
                c[z][i] += v
        per = {z: f1(*c[z]) for z in zooms}
        allf = f1(*[sum(c[z][i] for z in zooms) for i in range(3)])
        tag = ""
        if allf > best:
            best = allf
            torch.save(model.state_dict(), a.model)
            tag = "  (best)"
        sec = time.time() - t0
        print(f"epoch {ep}/{a.epochs}  loss {tot / steps:.3f}  val F1 "
              + " ".join(f"{z} {per[z]:.3f}" for z in zooms) + f" all {allf:.3f}{tag}  {sec:.0f} s", flush=True)
        lw.writerow([ep, round(tot / steps, 4)] + [round(per[z], 4) for z in zooms] + [round(allf, 4), round(sec, 1)])
        log.flush()
    log.close()
    print(f"best validation F1 {best:.3f}; model saved to {a.model}; log in results/unet_train_log.csv")


def mask_value():
    for p in Path("outputs").glob("baseline_*/*/*.png"):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is not None and m.max() > 0:
            return int(m.max())
    return 255


def out_name(r):
    """Same file name as the baseline masks: <image name without _leftImg8bit>.png"""
    stem = r["image"].stem
    cands = [stem, re.sub(r"_leftImg8bit$", "", stem), r["image"].name]
    for base in Path("outputs").glob("baseline_*"):
        for c in cands:
            if (base / r["zoom"] / (c + ".png")).exists():
                return c + ".png"
    return cands[1] + ".png"


def predict(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(pretrained=False).to(dev)
    model.load_state_dict(torch.load(a.model, map_location=dev))
    model.eval()
    rows = read_split(a.split, a.root)
    val = mask_value()
    print(f"writing masks with crack value {val} (same as the baseline masks)")
    t = []
    for r in rows:
        im = load_image(r["image"])
        t0 = time.time()
        p = predict_prob(model, im, dev, a.max_width)
        t.append(time.time() - t0)
        d = Path(a.out) / r["zoom"]
        d.mkdir(parents=True, exist_ok=True)
        name = out_name(r)
        if not t[1:]:
            print(f"first mask: {d / name}")
        cv2.imwrite(str(d / name), ((p > a.thr) * val).astype(np.uint8))
    print(f"{len(rows)} masks saved to {a.out}; mean {1000 * np.mean(t[1:] or t):.1f} ms per image on {dev.type}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", default="splits/crackx_train.csv")
    t.add_argument("--val", default="splits/crackx_val.csv")
    t.add_argument("--epochs", type=int, default=40)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--crop", type=int, default=384)
    t.add_argument("--crops-per-image", type=int, default=2)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--model", default="models/unet_resnet34.pt")
    t.add_argument("--root", default=".")
    t.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet download (testing only)")
    p = sub.add_parser("predict")
    p.add_argument("--split", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="models/unet_resnet34.pt")
    p.add_argument("--max-width", type=int, default=None)
    p.add_argument("--thr", type=float, default=0.5)
    p.add_argument("--root", default=".")
    a = ap.parse_args()
    train(a) if a.cmd == "train" else predict(a)
