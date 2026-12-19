"""
Looped Transformers in ~200 lines of NumPy
==========================================

A small, runnable companion to the presentation on
"How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference"
(Ekbote et al., 2026, arXiv:2610.40325).

It implements, with random weights (no training):

1. A pre-norm causal Transformer block (single-head attention + MLP + RMSNorm).
2. Ordinary looping, Full-Stack and Middle-Stack, with a count of block executions.
3. Normalized cross-loop parallelism (shifted PLT with separate RMSNorm and a fixed mix),
   in two forms:
     - plt_forward_train : the whole sequence at once (training-style forward pass)
     - plt_decode        : token by token, with one KV cache per loop (inference)
4. Checks that the two PLT forms give the same outputs, and that the loops inside one
   decoding step can run in ANY order (they do not depend on each other).

Teaching simplifications: one attention head, a fixed 0.5/0.5 mix instead of the paper's
learned rank-8 gate, no learnable RMSNorm scale, no LM head training.

Run:  python looped_transformer.py      (needs only NumPy)
"""
import numpy as np

EPS = 1e-6


# --------------------------------------------------------------------------- basics
def rmsnorm(x):
    """Normalize each row (token vector) by its root mean square."""
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + EPS)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Block:
    """Pre-norm Transformer block: x + Attn(norm(x)), then x + MLP(norm(x))."""

    def __init__(self, d, rng):
        s = 1 / np.sqrt(d)
        self.Wq, self.Wk, self.Wv, self.Wo = (rng.normal(0, s, (d, d)) for _ in range(4))
        self.W1 = rng.normal(0, s, (d, 4 * d))
        self.W2 = rng.normal(0, 1 / np.sqrt(4 * d), (4 * d, d))
        self.d = d

    def n_params(self):
        return sum(w.size for w in (self.Wq, self.Wk, self.Wv, self.Wo, self.W1, self.W2))

    def _mlp(self, x):
        return np.maximum(rmsnorm(x) @ self.W1, 0) @ self.W2

    def forward(self, x):
        """Whole sequence x: (T, d) with a causal mask."""
        T = x.shape[0]
        h = rmsnorm(x)
        q, k, v = h @ self.Wq, h @ self.Wk, h @ self.Wv
        scores = q @ k.T / np.sqrt(self.d)
        scores[np.triu(np.ones((T, T), bool), 1)] = -np.inf   # causal mask
        x = x + softmax(scores) @ v @ self.Wo
        return x + self._mlp(x)

    def step(self, x_t, cache):
        """One new token x_t: (d,). cache holds this block's keys/values of earlier tokens."""
        h = rmsnorm(x_t)
        cache["k"].append(h @ self.Wk)
        cache["v"].append(h @ self.Wv)
        K, V = np.stack(cache["k"]), np.stack(cache["v"])
        att = softmax((h @ self.Wq) @ K.T / np.sqrt(self.d))
        x_t = x_t + att @ V @ self.Wo
        return x_t + self._mlp(x_t)


class Counter:
    """Counts block executions (compute)."""

    def __init__(self):
        self.executions = 0


def run_stack(blocks, x, counter=None):
    for b in blocks:
        x = b.forward(x)
        if counter is not None:
            counter.executions += 1
    return x


# ------------------------------------------------------------- ordinary looping
def looped_forward(x, blocks, L, placement="full", M=1, counter=None):
    """
    Full-Stack:   repeat all D blocks L times             -> D_eff = D * L
    Middle-Stack: run prefix once, repeat M middle blocks
                  L times, run suffix once                -> D_eff = (D - M) + M * L
    Each loop reads the previous loop's output: a read-after-write chain.
    """
    D = len(blocks)
    if placement == "full":
        for _ in range(L):
            x = run_stack(blocks, x, counter)
        return x
    pre = (D - M) // 2
    x = run_stack(blocks[:pre], x, counter)
    for _ in range(L):
        x = run_stack(blocks[pre:pre + M], x, counter)
    return run_stack(blocks[pre + M:], x, counter)


def d_eff(D, L, placement="full", M=1):
    return D * L if placement == "full" else (D - M) + M * L


# ------------------------------------------- normalized cross-loop parallelism
def mix(e, s, g=0.5):
    """Normalize the current-token embedding and the previous-token state separately,
    then combine them. (The paper learns this combination with a rank-8 gate.)"""
    return g * rmsnorm(e) + (1 - g) * rmsnorm(s)


def shift_right(H):
    """[h1, h2, h3, h4] -> [0, h1, h2, h3]: each token receives the preceding token's state."""
    return np.vstack([np.zeros((1, H.shape[1])), H[:-1]])


def plt_forward_train(E, blocks, L):
    """Training-style forward pass over the whole sequence (matches the slide's algorithm).
    Loops are still computed one after another here; the parallelism appears at decoding."""
    H = run_stack(blocks, E)
    for _ in range(1, L):
        H = run_stack(blocks, mix(E, shift_right(H)))
    return H


def plt_decode(E, blocks, L, loop_order=None):
    """Token-by-token decoding. For token n:
         X[0] = e[n]
         X[l] = Mix(e[n], previous_states[l-1])   for l >= 1
       All X[l] exist before any loop runs, so the loops are independent
       ("parallel_for"): `loop_order` lets us run them in any order to prove it.
       Each loop keeps its own KV cache per block: cache[l][b]."""
    T, d = E.shape
    cache = [[{"k": [], "v": []} for _ in blocks] for _ in range(L)]
    previous_states = np.zeros((L, d))          # states of token n-1, one per loop
    outputs = []
    order = list(range(L)) if loop_order is None else loop_order
    for n in range(T):
        X = [E[n]] + [mix(E[n], previous_states[l - 1]) for l in range(1, L)]
        H = [None] * L
        for l in order:                          # parallel_for l in range(L)
            h = X[l]
            for b, blk in enumerate(blocks):
                h = blk.step(h, cache[l][b])
            H[l] = h
        previous_states = np.stack(H)
        outputs.append(H[L - 1])                 # logits would be LMHead(H[L-1])
    return np.stack(outputs)


# ------------------------------------------------------------------------ demo
def main():
    rng = np.random.default_rng(0)
    d, T, D = 16, 8, 3
    blocks = [Block(d, rng) for _ in range(D)]
    E = rng.normal(0, 1, (T, d))

    print("1) Storage vs. compute (D = 3 physical blocks)")
    print(f"   parameters per block: {blocks[0].n_params():,}")
    for placement, L in [("full", 1), ("full", 3), ("middle", 3), ("full", 8), ("middle", 8)]:
        c = Counter()
        looped_forward(E, blocks, L, placement, M=1, counter=c)
        print(f"   {placement:6s} L={L}:  weight sets={D}  block executions={c.executions:2d}"
              f"  (formula {d_eff(D, L, placement)})")

    print("\n2) Weight sharing: a looped model stores 1 block but runs it L times")
    c = Counter()
    looped_forward(E, blocks[:1], 3, counter=c)
    print(f"   1 stored block, L=3 -> {c.executions} executions")

    print("\n3) Normalized PLT: training forward pass == token-by-token decoding?")
    L = 3
    train = plt_forward_train(E, blocks, L)
    dec = plt_decode(E, blocks, L)
    print(f"   max |difference| = {np.abs(train - dec).max():.2e}")

    print("\n4) Are the loops within one decoding step independent?")
    shuffled = plt_decode(E, blocks, L, loop_order=[2, 0, 1])
    print(f"   loops run in order 2,0,1 -> max |difference| = {np.abs(dec - shuffled).max():.2e}")
    print("   Ordinary looping cannot do this: loop l needs loop l-1 of the SAME token.")

    print("\n5) Why separate normalization: relative L2 magnitudes")
    e, h = np.array([1.0, 2.0]), np.array([20.0, 10.0])
    ne, nh = np.linalg.norm(e), np.linalg.norm(h)
    print(f"   before: current {ne / (ne + nh):.1%}, previous {nh / (ne + nh):.1%}")
    re, rh = rmsnorm(e), rmsnorm(h)
    print(f"   after RMSNorm: current {np.linalg.norm(re) / (np.linalg.norm(re) + np.linalg.norm(rh)):.1%}")


if __name__ == "__main__":
    main()
