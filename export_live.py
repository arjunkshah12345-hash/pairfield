"""Export seed 0 noise 0.5 raw & topology models for in-browser inference."""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from scipy.linalg import orthogonal_procrustes
import neural as n

torch.set_num_threads(1)


def f32(arr, digits=6):
    a = np.asarray(arr, dtype=np.float32)
    return np.round(a, digits).astype(float).tolist()


def train_model(x, train, w, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Linear(128, 32))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    p = torch.tensor(w.toarray(), dtype=torch.float32)
    p /= p.sum()
    lap = torch.diag(p.sum(1)) - p
    xt = x[train]
    for _ in range(n.EPOCHS):
        z = net(xt)
        inv = 2 * (z * (lap @ z)).sum() / z.shape[1]
        z = z - z.mean(0)
        cov = z.T @ z / (len(train) - 1)
        var = torch.relu(1 - (cov.diag() + 1e-4).sqrt()).mean()
        off = (cov - torch.diag(cov.diag())).square().sum() / z.shape[1]
        loss = 25 * inv + 25 * var + off
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        emb = normalize(net(x)).numpy().astype(float)
    return net, emb


def infer_browser_sim(images_400x64, mean, scale, gallery, model):
    """Simulate exact in-browser float32 gradient + MLP + Procrustes inference."""
    imgs = np.asarray(images_400x64, dtype=np.float32).reshape(-1, 8, 8)
    gy, gx = np.gradient(imgs, axis=(1, 2))
    g = np.stack([gx, gy, np.hypot(gx, gy)], axis=1).reshape(len(imgs), 192).astype(np.float32)
    g = (g - np.asarray(mean, dtype=np.float32)) / np.asarray(scale, dtype=np.float32)

    w1 = np.asarray(model["w1"], dtype=np.float32)
    b1 = np.asarray(model["b1"], dtype=np.float32)
    w2 = np.asarray(model["w2"], dtype=np.float32)
    b2 = np.asarray(model["b2"], dtype=np.float32)
    R = np.asarray(model["R"], dtype=np.float32)
    gal = np.asarray(gallery, dtype=np.float32)

    h = g @ w1.T + b1
    # Exact GELU (erf) matching PyTorch nn.GELU()
    h = 0.5 * h * (1.0 + torch.erf(torch.from_numpy(h) / np.sqrt(2.0)).numpy())
    out = h @ w2.T + b2
    out = out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
    proj = out @ R
    sim = proj @ gal.T
    return sim.argmax(axis=1).tolist()


def main():
    seed = 0
    noise = 0.5
    train, anchors, test = n.split(seed)

    imgs = load_digits().images
    gy, gx = np.gradient(imgs, axis=(1, 2))
    g_raw = np.stack([gx, gy, np.hypot(gx, gy)], axis=1).reshape(len(imgs), -1)
    x_raw = imgs.reshape(len(imgs), -1)

    x_scaler = StandardScaler().fit(x_raw[train])
    g_scaler = StandardScaler().fit(g_raw[train])
    x = torch.tensor(x_scaler.transform(x_raw), dtype=torch.float32)
    g = torch.tensor(g_scaler.transform(g_raw), dtype=torch.float32)

    _, a = train_model(x, train, n.build_knn_graph(x[train].numpy()), 100 + seed)
    clean = n.build_knn_graph(g[train].numpy())
    w = n.corrupt_graph_edge_swaps(clean, noise, np.random.default_rng(900 + seed))

    payload = {
        "images": imgs[test].astype(int).reshape(-1, 64).tolist(),
        "mean": f32(g_scaler.mean_),
        "scale": f32(g_scaler.scale_),
        "gallery": f32(a[test]),
        "expected": {},
    }

    for name, graph in [("raw", w), ("topology", n.topology(w))]:
        net, b = train_model(g, train, graph, 200 + seed)
        R, _ = orthogonal_procrustes(b[anchors], a[anchors])
        payload[name] = {
            "w1": f32(net[0].weight.detach().numpy()),
            "b1": f32(net[0].bias.detach().numpy()),
            "w2": f32(net[2].weight.detach().numpy()),
            "b2": f32(net[2].bias.detach().numpy()),
            "R": f32(R),
        }
        payload["expected"][name] = (b[test] @ R @ a[test].T).argmax(1).tolist()

    out_path = Path("docs/live.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":")))

    # Verify against gallery.json and simulated float32 in-browser inference
    ref = json.loads(Path("gallery.json").read_text())
    loaded = json.loads(out_path.read_text())

    assert loaded["images"] == ref["images"], "images mismatch vs gallery.json"
    assert len(loaded["mean"]) == 192 and len(loaded["scale"]) == 192
    assert len(loaded["gallery"]) == 400 and len(loaded["gallery"][0]) == 32
    for name in ("raw", "topology"):
        m = loaded[name]
        assert (len(m["w1"]), len(m["w1"][0])) == (128, 192)
        assert len(m["b1"]) == 128
        assert (len(m["w2"]), len(m["w2"][0])) == (32, 128)
        assert len(m["b2"]) == 32
        assert (len(m["R"]), len(m["R"][0])) == (32, 32)
        assert loaded["expected"][name] == ref[name], f"expected.{name} mismatch vs gallery.json"
        sim_pred = infer_browser_sim(
            loaded["images"], loaded["mean"], loaded["scale"], loaded["gallery"], m
        )
        assert sim_pred == ref[name], f"float32 sim {name} mismatch vs gallery.json"

    size_kb = out_path.stat().st_size / 1024
    raw_acc = sum(i == p for i, p in enumerate(loaded["expected"]["raw"]))
    top_acc = sum(i == p for i, p in enumerate(loaded["expected"]["topology"]))
    print(f"OK: {out_path} ({size_kb:.1f} KB) | raw={raw_acc}/400 topology={top_acc}/400 | 100% match vs gallery.json & float32 sim")


if __name__ == "__main__":
    main()
