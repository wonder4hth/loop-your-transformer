# Loop Your Transformer: Building a Better Transformer with Limited Resources

A self-contained learning resource on **"How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference"** (Ekbote et al., 2026, [arXiv:2610.40325](https://arxiv.org/abs/2610.40325)), explained through the lens of **digital computer design** (DCD).

| | |
|---|---|
| 🎬 **Video (15 min)** | `[Youtube Link](https://www.youtube.com/watch?v=7FujC6xzQMk)` |
| 🕹️ **Interactive lab** | [GitHub Pages version](https://wonder4hth.github.io/loop-your-transformer/) · [Claude Artifact version](https://claude.ai/artifact/6ybZnYSGrGNSDrnNFX56mA) (source: [`docs/index.html`](docs/index.html)) |
| 📑 **Slides** | [`slides/Loop_complete.pdf`](slides/Loop_complete.pdf) · [`.pptx` with speaker notes](slides/Loop_complete.pptx) |
| 💻 **Runnable code** | [`code/looped_transformer.py`](code/looped_transformer.py) (NumPy only) |

Presenter: Tianhui Hou

---

## 1. Problem and contribution

**Can we make a Transformer deeper without making it larger?** Adding layers normally raises three costs at once: parameter storage, training FLOPs and inference latency.

**Prior approach.** Looped (recurrent-depth) Transformers reuse the same block's weights several times, trading extra computation for effective depth. Earlier work showed this can help, but left open *where* to loop, *how much*, whether shared loops can *specialize*, and how to avoid the strictly *serial* execution that looping creates at inference.

**What this paper contributes**, from a controlled study of dense decoder-only models up to 1B parameters, 155B training tokens, 1.07×10²¹ FLOPs and 32 loops:

1. **Loop scaling:** where to loop (Full-Stack vs. Middle-Stack) and how loop count trades off against budgets.
2. **Loop specialization:** per-loop low-rank corrections (Loop LoRA / Loop Matrix) that let shared weights behave differently in each loop for a few percent more parameters.
3. **Parallel inference:** a fix (separate normalization plus a small learned gate) that makes the Parallel Loop Transformer (PLT) keep the quality gains of ordinary looping, so loops can run concurrently during decoding.

**Why it matters:** the best design depends on which resource is your bottleneck: storage, training compute, or latency.

## 2. Technical mechanism

### 2.1 Looping = resource sharing

| Standard (3 weight sets, 3 executions) | Looped (1 weight set, 3 executions) |
|---|---|
| `h = block1(h); h = block2(h); h = block3(h)` | `for i in range(3): h = block(h)` |

Weight sharing saves **storage**, not **computation**. In DCD terms it is a multi-cycle datapath reusing one ALU.

### 2.2 Where and how much to loop

With $D$ physical blocks, $M$ repeated middle blocks and loop count $L$:

$$D_\text{eff}^\text{Full} = D \times L \qquad D_\text{eff}^\text{Middle} = (D - M) + M \times L$$

Both store $D$ weight sets. Full-Stack spends more compute per parameter, and Middle-Stack less.

### 2.3 Loop-specific specialization (LoRA across loops)

$$W^{(\ell)} = W + \tfrac{\alpha}{r} B^{(\ell)} A^{(\ell)}, \qquad A^{(\ell)} \in \mathbb{R}^{r\times d},\; B^{(\ell)} \in \mathbb{R}^{d\times r}$$

Example: $d = 1024$, $r = 8$ gives 16,384 adapter parameters, versus 1,048,576 for a full correction (1.56%). The paper's best variant, **Loop Matrix**, mixes rank-≤8 components with a learned $L\times L$ matrix.

### 2.4 The serial bottleneck and cross-loop parallelism

Ordinary looping has a **read-after-write** dependency: $h_{n,\ell} = F(h_{n,\ell-1})$. Loop $\ell$ must wait for loop $\ell-1$ of the *same* token.

Parallel looping changes the dependency to the *previous* token, whose states already exist during decoding:

$$h_{n,\ell} = F\big(\mathrm{Mix}(e_n,\; h_{n-1,\ell-1})\big), \qquad \mathrm{Mix}(e, s) = g\,\mathrm{RMSNorm}(e) + (1-g)\,\mathrm{RMSNorm}(s)$$

Separate RMSNorm stops the large hidden state from drowning the embedding. In the toy example, the shares go from 9.1% / 90.9% before normalization to 50% / 50% after (relative L2 norms). The paper learns the mix with a rank-8 gate shared across loops, which adds under 0.015% parameters.

### 2.5 Pseudocode

**Training forward pass (normalized cross-loop parallelism)**

```python
E = Embed(tokens)
H = Transformer(E, causal=True)
for l in range(1, L):
    S = ShiftRight(H, pad=0)                 # [h1,h2,h3,h4] -> [0,h1,h2,h3]
    X = 0.5 * RMSNorm(E) + 0.5 * RMSNorm(S)  # paper: learned rank-8 gate
    H = Transformer(X, causal=True)          # same shared weights every loop
logits = LMHead(H)
```

**Inference (simplified PLT decoding, one token)**

```python
X[0] = embedding
for l in range(1, L):
    X[l] = Mix(embedding, previous_states[l-1])
# All loop inputs are now available
parallel_for l in range(L):
    H[l] = Transformer(X[l], cache[l])       # one KV cache per loop
previous_states = H
logits = LMHead(H[L-1])
```

### 2.6 Run it yourself

```bash
pip install numpy
python code/looped_transformer.py
```

The script builds small random-weight blocks and prints:

1. block executions for Full-/Middle-Stack configurations, matching the formulas above;
2. a check that the **training-style** PLT forward pass and **token-by-token decoding with per-loop KV caches** give identical outputs (difference ≈ 1e-15);
3. a check that the loops inside one decoding step can run **in any order** (difference = 0), which is exactly what makes them parallelizable;
4. the 9.1% → 50% normalization example.

## 3. Results and critique

**Key results** (DCLM validation bits per byte, lower is better):

- **Placement:** Full-Stack gives the lowest BPB under a fixed parameter or data budget. Middle-Stack gives the best return per training FLOP at lower budgets (Fig. 3).
- **Loop count:** gains diminish with $L$ and can reverse or become unstable at large $L$, especially at 100M.
- **Specialization:** marginal at $L=2$ and clear at $L\in\{4,8\}$, for only 1.1–4.3% extra non-embedding parameters at 300M. Doubling depth (+51.4%) still reaches lower BPB at similar FLOPs (Fig. 5).
- **Parallel looping:** original PLT underperforms Full-Stack looping. Separate normalization plus a gate recovers most of the loss, and keeping the current-token embedding is critical. At 1B and $L=2$, Normalized Shifted PLT beats Full-Stack looping at every displayed budget (Fig. 8).
- **Efficiency:** two-loop models at 80 tokens/parameter reach comparable BPB with fewer total FLOPs than vanilla at 160. Fig. 1 shows FLOPs-efficiency gains of roughly 1.06–1.37× (read from the plot). At TPP 160, looping improves 6 of 8 downstream tasks.

**Critique and open questions**

- *Scale:* the conclusions come from models of 1B parameters or smaller. The 1B sweeps reach only $L=4$, and the 32-loop results come from 70M–100M models.
- *Latency is argued, not measured:* PLT removes the dependency on paper, but there is no wall-clock decoding benchmark. Memory bandwidth and the **L separate KV caches** may eat the gain.
- *Compute still grows:* parallelism moves work in time but does not remove it. Every design still runs $D_\text{eff}$ block executions per token.
- *Specialization vs. depth:* at matched FLOPs, simply doubling depth still wins on BPB. Specialization is a parameter-efficiency tool, not a free lunch.
- *Untested combination:* Middle-Stack looping plus cross-loop parallelism could suit compute- and latency-bound deployment, but the paper does not evaluate it.

| Design | Gain | Cost |
|---|---|---|
| Full-Stack | Parameter efficiency | More computation |
| Middle-Stack | Training-compute efficiency | Less repeated processing |
| Loop-specific LoRA | Flexibility per loop | Extra parameters |
| Normalized PLT | Parallelizable decoding | Changed information flow, L KV caches |

## 4. Discussion question

> You are designing a real-time game assistant. You can store **3 equal-sized blocks** and afford **5 block executions per token**, and you want latency as low as possible.
> **A:** Full-Stack, 3 iterations (9 executions) · **B:** Middle-Stack, 3 middle iterations (5) · **C:** Full-Stack Parallel, 3 stages (9)
> 1. Which design satisfies both budgets? 2. Can parallel execution solve the compute-budget problem? 3. What would you change to improve latency?

<details><summary>Answer</summary>

Only **B** meets both budgets. Parallel execution shortens the critical path but still needs 9 executions, so it cannot fix a compute budget. To cut latency, combine Middle-Stack looping with cross-loop parallelism: per-token latency drops from 5 to 3 cycles with 3 lanes in the interactive lab. Its quality would still need to be tested experimentally.
</details>

You can try every design in the [interactive lab](docs/index.html).

## 5. Interactive component: Loop datapath lab

**Play it:** [GitHub Pages](https://wonder4hth.github.io/loop-your-transformer/) or the [Claude Artifact version](https://claude.ai/artifact/6ybZnYSGrGNSDrnNFX56mA) (same page; works in any browser, including on a phone).

[`docs/index.html`](docs/index.html) is a single self-contained web page (no build step). It treats a looped Transformer as a digital datapath. You change the block count, loop placement, loop count, dependency type (ordinary vs. parallel) and number of hardware lanes. The page updates live:

- a datapath diagram (colour = weight set, with feedback paths);
- weight sets, executions per token, cycles per token and lane utilization, with budget checks;
- a cycle-by-cycle schedule that shows idle lanes under RAW hazards and full lanes under parallel looping;
- DCD analogy cards, an RMSNorm mixing toy and the design challenge above.

**Host it:** in the repository go to *Settings → Pages*, choose *Deploy from a branch*, then select `main` and the `/docs` folder. You can also open the file locally in any browser.

## 6. Repository map

```
README.md                  this guide
slides/Loop_complete.pdf   slides (19 pages)
slides/Loop_complete.pptx  editable slides with speaker notes
docs/index.html            interactive lab (GitHub Pages)
code/looped_transformer.py runnable reference implementation (NumPy)
```

## References

1. Ekbote, C., Pagnoni, A., Sachan, D. S., et al. (2026). *How to Loop Your Transformer: Loop Scaling, Specialization, and Parallel Inference.* arXiv:2610.40325.
2. Wu et al. (2025). *Parallel Loop Transformer for Efficient Test-Time Computation Scaling.* arXiv:2510.24824.
3. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
4. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS. arXiv:1706.03762.

Figures 1, 3, 5 and 8 on the results slides are reproduced from Ekbote et al. (2026) for educational use.
