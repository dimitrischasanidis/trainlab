"""Byte-level text corpora held entirely on the training device.

A corpus is one long tensor of bytes. Training batches are random windows cut
from the training part with a device-side random generator, so there is no
data loader, no tokeniser and no host-to-device copy in the training loop.
The vocabulary is always the 256 byte values.

Splits follow the usual enwik8 convention: the first 90% is training data, the
next 5% validation, the last 5% test.
"""
from __future__ import annotations

import pathlib
import urllib.request
import zipfile
from typing import Iterator, Optional, Tuple

import numpy as np
import torch

VOCAB = 256
ENWIK8_URL = "http://mattmahoney.net/dc/enwik8.zip"
TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt"


class ByteCorpus:
    def __init__(self, data: torch.Tensor, name: str, device: torch.device | str = "cpu"):
        if data.dtype != torch.uint8 or data.ndim != 1:
            raise ValueError("corpus data must be a 1-D uint8 tensor")
        if data.numel() < 10_000:
            raise ValueError("corpus is too small to split")
        self.name = name
        self.device = torch.device(device)
        n = data.numel()
        a, b = int(0.90 * n), int(0.95 * n)
        self.train = data[:a].to(self.device)
        self.val = data[a:b].to(self.device)
        self.test = data[b:].to(self.device)
        self._offsets: dict[int, torch.Tensor] = {}

    def _window(self, ctx: int) -> torch.Tensor:
        if ctx not in self._offsets:
            self._offsets[ctx] = torch.arange(ctx + 1, device=self.device)
        return self._offsets[ctx]

    def sample(self, batch: int, ctx: int, generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
        """A random training batch: inputs (B, ctx) and next-byte targets (B, ctx)."""
        hi = self.train.numel() - ctx - 1
        start = torch.randint(hi, (batch,), device=self.device, generator=generator)
        w = self.train[start[:, None] + self._window(ctx)].long()
        return w[:, :-1], w[:, 1:]

    def eval_batches(self, split: str, ctx: int, max_tokens: int, batch: int = 128) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        """Deterministic, non-overlapping windows spread evenly over a held-out split."""
        data = {"val": self.val, "test": self.test, "train": self.train}[split]
        n_windows = min((data.numel() - 1) // ctx, max(1, max_tokens // ctx))
        # Evenly spaced starts; spacing is at least ctx because n_windows * ctx <= len - 1.
        starts = torch.linspace(0, data.numel() - ctx - 1, n_windows, device=self.device).long()
        for i in range(0, starts.numel(), batch):
            w = data[starts[i : i + batch, None] + self._window(ctx)].long()
            yield w[:, :-1], w[:, 1:]


# ------------------------------------------------------------------------ loading


def _download(url: str, dest: pathlib.Path, max_bytes: Optional[int] = None) -> None:
    """Download ``url`` to ``dest`` (optionally only its first ``max_bytes``), atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "trainlab/0.1"})
    print(f"downloading {url}")
    with urllib.request.urlopen(req) as resp, open(part, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        want = min(total, max_bytes) if (max_bytes and total) else (max_bytes or total)
        done, next_report = 0, 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            if max_bytes is not None and done + len(chunk) > max_bytes:
                chunk = chunk[: max_bytes - done]
            out.write(chunk)
            done += len(chunk)
            if done >= next_report:
                print(f"  {done / 1e6:8.1f} MB" + (f" of {want / 1e6:.1f}" if want else ""), flush=True)
                next_report += 50 << 20
            if max_bytes is not None and done >= max_bytes:
                break
    part.rename(dest)


def synthetic_corpus(n_bytes: int = 400_000, seed: int = 0, device: torch.device | str = "cpu") -> ByteCorpus:
    """A small generated corpus with real sequential structure, for tests and dry runs.

    Sentences are drawn from a tiny grammar, so a language model can reduce its
    loss well below the 8 bits per byte of a uniform guess.
    """
    rng = np.random.default_rng(seed)
    subj = ["the cat", "a dog", "my friend", "the old king", "every child", "the quiet river", "one bird"]
    verb = ["sees", "likes", "follows", "remembers", "paints", "carries", "finds"]
    obj = ["the moon", "a red ball", "its shadow", "the long road", "an apple", "the open door", "nothing at all"]
    tail = ["today", "again", "in the morning", "without a sound", "every day", "at last"]
    parts = []
    size = 0
    while size < n_bytes:
        s = f"{rng.choice(subj)} {rng.choice(verb)} {rng.choice(obj)} {rng.choice(tail)}. "
        if rng.random() < 0.2:
            s = s.capitalize()
        parts.append(s)
        size += len(s)
    raw = "".join(parts).encode()[:n_bytes]
    return ByteCorpus(torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone(), "synthetic", device)


def load_corpus(
    name: str = "enwik8",
    data_dir: str | pathlib.Path = "data",
    device: torch.device | str = "cpu",
    max_bytes: Optional[int] = None,
) -> ByteCorpus:
    """Load a corpus by name, downloading it on first use.

    ``enwik8``       the first 100 MB of an English Wikipedia dump (36 MB download)
    ``tinystories``  the first ``max_bytes`` (default 300 MB) of TinyStoriesV2-GPT4-train.txt
    ``synthetic``    a generated toy corpus, no download
    anything else    a path to a file, read as raw bytes
    """
    data_dir = pathlib.Path(data_dir)
    if name == "synthetic":
        return synthetic_corpus(max_bytes or 400_000, device=device)
    if name == "enwik8":
        path = data_dir / "enwik8"
        if not path.exists():
            zpath = data_dir / "enwik8.zip"
            if not zpath.exists():
                _download(ENWIK8_URL, zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extract("enwik8", data_dir)
    elif name == "tinystories":
        limit = max_bytes or 300_000_000
        path = data_dir / f"tinystories_{limit // 1_000_000}MB.txt"
        if not path.exists():
            _download(TINYSTORIES_URL, path, max_bytes=limit)
    else:
        path = pathlib.Path(name)
        if not path.exists():
            raise FileNotFoundError(f"{name!r} is not a known corpus name and not a file")
    raw = np.fromfile(path, dtype=np.uint8, count=max_bytes if max_bytes else -1)
    return ByteCorpus(torch.from_numpy(raw), path.name, device)
