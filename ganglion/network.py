"""Integer ReLU network: a stack of affine layers, ReLU on all but the last."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Layer:
    W: np.ndarray  # shape (out, in), int64
    b: np.ndarray  # shape (out,), int64
    relu: bool


@dataclass
class Network:
    input_labels: list
    output_labels: list
    layers: list
    # Lemmas a builder states about its hidden units (see symbolic.py).  The verifier proves each one
    # before using it, so a wrong claim costs time, never soundness.  Tied to the weights by a digest:
    # once the layers change (shrink, hand edits) the claims are ignored.
    claims: list = field(default_factory=list)
    claims_digest: str = ""

    def digest(self) -> str:
        h = hashlib.sha256()
        for L in self.layers:
            h.update(np.ascontiguousarray(L.W, dtype=np.int64).tobytes())
            h.update(np.ascontiguousarray(L.b, dtype=np.int64).tobytes())
            h.update(bytes([L.relu]) + repr(L.W.shape).encode())
        return h.hexdigest()[:16]

    def set_claims(self, claims: list) -> None:
        self.claims, self.claims_digest = list(claims), self.digest()

    def valid_claims(self) -> list:
        return self.claims if self.claims and self.claims_digest == self.digest() else []

    def forward(self, X) -> np.ndarray:
        """X: (n_inputs,) or (batch, n_inputs) integers."""
        h = np.asarray(X, dtype=np.int64)
        for L in self.layers:
            h = h @ L.W.T + L.b
            if L.relu:
                h = np.maximum(h, 0)
        return h

    # -- size
    def hidden_sizes(self) -> list:
        return [L.W.shape[0] for L in self.layers if L.relu]

    def neuron_count(self) -> int:
        return sum(self.hidden_sizes())

    def param_count(self) -> int:
        """Non-zero weights and biases."""
        return int(sum(np.count_nonzero(L.W) + np.count_nonzero(L.b) for L in self.layers))

    def max_abs_weight(self) -> int:
        vals = [int(np.abs(a).max()) for L in self.layers for a in (L.W, L.b) if a.size]
        return max(vals, default=0)

    def summary(self) -> str:
        sizes = [len(self.input_labels)] + [L.W.shape[0] for L in self.layers]
        return (
            f"shape {' -> '.join(map(str, sizes))}  |  "
            f"{len(self.hidden_sizes())} hidden layers, {self.neuron_count()} ReLU neurons, "
            f"{self.param_count()} non-zero params, max |w| = {self.max_abs_weight()}"
        )

    # -- serialization
    def to_dict(self) -> dict:
        d = {
            "format": "ganglion-net/0.1",
            "inputs": self.input_labels,
            "outputs": self.output_labels,
            "layers": [
                {"W": L.W.tolist(), "b": L.b.tolist(), "relu": L.relu} for L in self.layers
            ],
        }
        if self.valid_claims():
            d["claims"] = {"digest": self.claims_digest, "items": self.claims}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Network":
        layers = []
        prev = len(d["inputs"])
        for i, ld in enumerate(d["layers"]):
            W = np.array(ld["W"], dtype=object).reshape(-1, prev) if ld["W"] else np.zeros((0, prev), dtype=object)
            b = np.array(ld["b"], dtype=object)
            for a in (W, b):
                if any(not isinstance(x, int) or isinstance(x, bool) for x in a.flat):
                    raise ValueError(f"layer {i}: weights must be integers")
            if W.shape[0] != b.shape[0]:
                raise ValueError(f"layer {i}: W has {W.shape[0]} rows but b has {b.shape[0]}")
            layers.append(Layer(W.astype(np.int64), b.astype(np.int64), bool(ld["relu"])))
            prev = W.shape[0]
        if prev != len(d["outputs"]):
            raise ValueError(f"last layer has {prev} units but {len(d['outputs'])} outputs are declared")
        if layers and layers[-1].relu:
            raise ValueError("last layer must be linear (relu: false)")
        net = cls(list(d["inputs"]), list(d["outputs"]), layers)
        c = d.get("claims")
        if isinstance(c, dict) and isinstance(c.get("items"), list):
            net.claims, net.claims_digest = c["items"], str(c.get("digest", ""))
        return net

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path: str) -> "Network":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
