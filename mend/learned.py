"""Two small models trained on this building: a conditional normalizing flow and a quantile network.
Both see the same inputs, so the comparison shows whether generating whole curves adds anything."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import DAY, SERIES, WEEK
from .gaps import candidates
from .methods import LEVELS, rows, scale

BINS = 24
VALID_FROM = "2020-10-01"      # last training months, used only for early stopping


def _bins(a):
    """Average every row into 24 bins (repeating values when the gap is shorter)."""
    n = a.shape[1]
    if n < BINS:
        return a[:, np.arange(BINS) * n // BINS]
    return a.reshape(len(a), BINS, n // BINS).mean(2)


def inputs(df, series, starts, length):
    """Base curve, spread and condition vector. Never touches the hidden values."""
    y = df[series].to_numpy()
    s = scale(y, starts)[:, None]

    def base(shift, n):
        return np.mean([rows(y, starts, n, shift - k * WEEK) for k in range(1, 5)], 0)

    b = base(0, length)
    mu = np.array([y[t - 4 * WEEK:t].mean() for t in starts])[:, None]
    parts = [_bins((rows(y, starts, DAY, -DAY) - base(-DAY, DAY)) / s)]
    # base(length, DAY) reads the day after the gap minus 1 to 4 weeks, which is always before the gap starts
    parts += [_bins((rows(y, starts, DAY, length) - base(length, DAY)) / s), _bins((b - mu) / s)]
    parts += [_bins((rows(y, starts, length, -WEEK) - b) / s)]
    for key, unit in (("Ta", 10.0), ("Igm", 300.0)):
        v = df[key].to_numpy()
        now = rows(v, starts, length)
        parts += [_bins(now / unit), _bins((now - np.mean([rows(v, starts, length, -k * WEEK) for k in range(1, 5)], 0)) / unit)]
    c = df["closed"].to_numpy().astype("float32")
    parts += [_bins(rows(c, starts, length))]
    parts += [_bins(np.mean([rows(c, starts, length, -k * WEEK) for k in range(1, 5)], 0))]
    dow, slot = df["dow"].to_numpy()[starts], df["slot"].to_numpy()[starts] * 2 * np.pi / DAY
    parts += [np.eye(7)[dow], np.c_[np.sin(slot), np.cos(slot)]]
    parts += [np.eye(len(SERIES))[[list(SERIES).index(series)] * len(starts)]]
    return b, s, np.concatenate(parts, 1).astype("float32")


def mlp(i, o, h=256, drop=0.1):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, h), nn.SiLU(), nn.Dropout(drop),
                         nn.Linear(h, o))


class Flow(nn.Module):
    """Conditional RealNVP over the whole gap at once."""

    def __init__(self, dim, cond, layers=6):
        super().__init__()
        self.dim = dim
        self.first = mlp(cond, 2 * dim)
        self.nets = nn.ModuleList(mlp(dim + cond, 2 * dim) for _ in range(layers))
        for net in [self.first, *self.nets]:
            nn.init.zeros_(net[-1].weight), nn.init.zeros_(net[-1].bias)
        self.register_buffer("masks", torch.stack([(torch.arange(dim) + k) % 2 for k in range(layers)]).float())

    def _coupling(self, net, m, x, c):
        a, t = net(torch.cat([x * m, c], 1)).chunk(2, 1)
        return 2 * torch.tanh(a / 2) * (1 - m), t * (1 - m)

    def nll(self, x, c):
        a, t = self.first(c).chunk(2, 1)
        a = 3 * torch.tanh(a / 3)
        z, logdet = (x - t) * torch.exp(-a), -a.sum(1)
        for net, m in zip(self.nets, self.masks):
            a, t = self._coupling(net, m, z, c)
            z, logdet = (z - t) * torch.exp(-a), logdet - a.sum(1)
        return (0.5 * (z ** 2).sum(1) + 0.5 * self.dim * np.log(2 * np.pi) - logdet).mean() / self.dim

    def sample(self, c):
        z = torch.randn(len(c), self.dim)
        for net, m in reversed(list(zip(self.nets, self.masks))):
            a, t = self._coupling(net, m, z, c)
            z = z * torch.exp(a) + t
        a, t = self.first(c).chunk(2, 1)
        return z * torch.exp(3 * torch.tanh(a / 3)) + t


class QuantileNet(nn.Module):
    def __init__(self, dim, cond):
        super().__init__()
        self.dim, self.net = dim, mlp(cond, dim * len(LEVELS))
        self.register_buffer("levels", torch.tensor(LEVELS, dtype=torch.float32))

    def forward(self, c):
        return self.net(c).view(-1, self.dim, len(self.levels))

    def nll(self, x, c):
        e = x[..., None] - self(c)
        return torch.maximum(self.levels * e, (self.levels - 1) * e).mean()


def training_set(df, length, n, years, rng):
    X, C, late = [], [], []
    cut = df.index.searchsorted(pd.Timestamp(VALID_FROM, tz="UTC"))
    for series in SERIES:
        t = candidates(df, series, length, years)
        t = rng.choice(t, min(n, len(t)), replace=False)
        t = t[(t >= cut) | (t + length < cut)]
        b, s, c = inputs(df, series, t, length)
        X.append((rows(df[series].to_numpy(), t, length) - b) / s)
        C.append(c)
        late.append(t >= cut)
    return np.concatenate(X).astype("float32"), np.concatenate(C), np.concatenate(late)


def fit(kind, X, C, late, seed, epochs=60, patience=8, batch=256):
    torch.manual_seed(seed)
    X, C = torch.from_numpy(np.clip(X, -8, 8)), torch.from_numpy(C)
    tr, va = torch.from_numpy(np.flatnonzero(~late)), torch.from_numpy(np.flatnonzero(late))
    model = {"flow": Flow, "quantile_net": QuantileNet}[kind](X.shape[1], C.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for i in tr[torch.randperm(len(tr))].split(batch):
            x = X[i] + (0.02 * torch.randn_like(X[i]) if kind == "flow" else 0)   # keeps flat stretches finite
            loss = model.nll(x, C[i])
            opt.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = model.nll(X[va], C[va]).item()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: p.clone() for k, p in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return model.eval()


def predict(model, df, series, starts, length, samples=200, seed=0):
    b, s, c = inputs(df, series, starts, length)
    c = torch.from_numpy(c)
    torch.manual_seed(seed)
    with torch.no_grad():
        if isinstance(model, Flow):
            x = model.sample(c.repeat_interleave(samples, 0)).view(len(c), samples, length).numpy()
            q = np.moveaxis(np.quantile(x, LEVELS, axis=1), 0, -1)
        else:
            q = np.sort(model(c).numpy(), -1)
    q = b[..., None] + s[..., None] * q
    return q[..., 4], q
