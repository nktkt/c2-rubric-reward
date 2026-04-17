# C2: Scalable Rubric-Augmented Reward Modeling from Binary Preferences

Mathematically faithful PyTorch reference implementation of
**["C2: Scalable Rubric-Augmented Reward Modeling from Binary Preferences"](https://arxiv.org/abs/2604.13618)**.

C2 enables rubric-augmented verification from **binary preferences alone**
(no human-annotated rubrics) by jointly training:

- a **cooperative rubric generator** `G_φ` (DPO-trained to propose helpful rubrics), and
- a **critical rubric-augmented verifier** `V_θ` (GRPO-trained to simultaneously judge the preference *and* assess whether the rubric is trustworthy).

At inference, the verifier either follows the rubric or reverts to rubric-free evaluation — *selective inference*.

## Paper to code

| Paper element | Location |
|---|---|
| Eq. 1 — m_∅ = log p_M_v(l ❘ c) − log p_M_v(l̄ ❘ c) | `c2.py::judge_margin` (rubric=None path) |
| Eq. 2 — m(r_k) = log p_M_v(l ❘ c, r_k) − log p_M_v(l̄ ❘ c, r_k) | `c2.py::judge_margin` |
| Eq. 3 — R+ = { r_k ❘ m(r_k) > max(0, m_∅) } | `c2.py::synthesize_rubric_pairs` |
| Eq. 4 — R− = { r_k ❘ m(r_k) < min(0, m_∅) } | `c2.py::synthesize_rubric_pairs` |
| Eqs. 5–6 — r+ = argmax m, r− = argmin m | `c2.py::synthesize_rubric_pairs` |
| §4.1 end-to-end — given K rubric candidates → (r+, r−) | `c2.py::synthesize_from_candidates` |
| Eq. 7 — DPO on (c, r+, r−) for G_φ | `c2.py::dpo_rubric_loss` |
| §4.3 — R_f, R_p, R_r rewards | `c2.py::format_reward`, `preference_reward`, `rubric_reward` |
| Eq. 8 — rubric-free R = R_f + R_p; rubric-aug. R = R_f + R_p + R_r | `c2.py::c2_total_reward` |
| Eq. 9 — GRPO group-relative advantage | `c2.py::grpo_advantages` |
| Eq. 10 — PPO-clipped surrogate + KL(π_θ ❘❘ π_ref) | `c2.py::grpo_loss` |
| Eq. 11 — selective inference (trust if q=helpful) | `c2.py::selective_inference` |
| K = 16 rubric candidates, temperature 1.0 | `c2.py::DEFAULT_K_RUBRICS`, `DEFAULT_RUBRIC_TEMP` |

### The core synthesis step (§4.1)

Given the verifier's rubric-free judge margin `m_∅` and K per-rubric
margins `m(r_k)`, C2 labels rubrics by how they shift the verifier's
confidence on the gold label:

```
R+ = { r_k | m(r_k) > max(0, m_∅) }      # rubric decisively helps
R− = { r_k | m(r_k) < min(0, m_∅) }      # rubric decisively misleads
```

The `max(0, ·)` / `min(0, ·)` floors ensure that **helpful rubrics must
flip wrong predictions to right, or amplify correct ones — never just
ride along with a correct baseline** (and symmetrically for misleading).
Only examples with both sets nonempty are retained for training.

### The cooperative-critical split

- **Cooperative side (§4.2):** `G_φ` is DPO-trained with `r+` as chosen
  and `r−` as rejected, so it learns to propose helpful rubrics.
- **Critical side (§4.3):** `V_θ` is GRPO-trained to output both a
  preference prediction `l̂` and a rubric assessment `q ∈ {helpful, misleading}`,
  with a binary rubric reward `R_r = +1` iff `q` matches the synthesized label.

### Selective inference (§4.4)

```python
r ~ G_φ(· | c)
q, l_hat = V_θ(c, r)
answer = l_hat if q == HELPFUL else V_θ(c)   # else fall back rubric-free
```

## Run

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch
./.venv/bin/python train_c2.py
```

Runs on CPU in under a minute.

## Verified result

Tiny toy reward model + tiny toy rubric generator over a synthetic
binary-preference dataset (512 train / 256 held-out, ground-truth
preference direction `w*`).  The rubric codebook mixes directions
aligned with `w*` (helpful), anti-aligned (misleading), and random.

|  | first 10 steps | last 10 steps |
|---|---|---|
| DPO loss (generator) | 0.6831 | 0.0009 |
| GRPO loss (verifier) | 0.0000 | 0.0020 |
| GRPO mean reward `R` | −0.883 | +1.314 |

Held-out accuracy (seed=0):

|  | accuracy |
|---|---|
| rubric-free baseline | 0.586 |
| always-use-rubric | 0.645 |
| **§4.4 selective inference** | **0.637** |

The demo asserts (a) DPO loss decreases, (b) GRPO mean reward
increases, (c) selective inference does not regress vs. the rubric-free
baseline — the three behaviours Figures 3 and 5 of the paper verify at
scale.

## Public API

```python
from c2 import (
    # §4.1 rubric synthesis
    judge_margin,                      # Eq. 1 / Eq. 2
    synthesize_rubric_pairs,           # Eqs. 3–6
    synthesize_from_candidates,        # one-shot §4.1 pipeline
    SynthesizedRubrics,

    # §4.2 generator
    dpo_rubric_loss,                   # Eq. 7

    # §4.3 verifier rewards and GRPO
    format_reward, preference_reward, rubric_reward,
    c2_total_reward,                   # Eq. 8
    grpo_advantages,                   # Eq. 9
    grpo_loss,                         # Eq. 10

    # §4.4 inference
    selective_inference,               # Eq. 11

    # Protocols
    Verifier, RubricGenerator,

    # Hyperparameters
    DEFAULT_K_RUBRICS,                 # 16 (§4.1 footnote 7)
    DEFAULT_RUBRIC_TEMP,               # 1.0
    DEFAULT_DPO_BETA,                  # 0.1
    DEFAULT_CLIP_EPS,                  # 0.2 (GRPO clip)
    DEFAULT_KL_BETA,                   # 0.01
    HELPFUL, MISLEADING,
)
```

## Plugging in real HuggingFace models

`c2.py` is architecture-agnostic — it operates only on per-example
log-probabilities.

- **Base model `M`** (and initializations for `M_g`, `M_v`): any
  `AutoModelForCausalLM` (the paper uses Tulu3-8B-SFT and Qwen3-8B).
- **Rubric generator `G_φ`**: fine-tune `M` with `dpo_rubric_loss` on
  pairs produced by `synthesize_from_candidates`.  Provide per-example
  `log π(r | c)` by feeding the generator the concatenation of the
  verifier prompt and the rubric string, then summing log-probs over
  rubric tokens (masking the prompt).  Prompt template: Appendix A.1.
- **Rubric-augmented verifier `V_θ`**: fine-tune `M` with `grpo_loss`
  on a chat template that emits
  `<rubric>helpful|misleading</rubric><analyze>…</analyze><answer>A|B</answer>`
  (Appendix A.3).  Parse the three components after sampling:
    - `R_f` = +1 iff the regex matches the full template
    - `R_p` = +1 iff the final answer equals `l`
    - `R_r` = +1 iff the rubric tag equals the synthesized label
- **Dataset**: the paper uses 5,000 UltraFeedback prompts, keeping
  examples for which both `R+` and `R−` are nonempty (4,903 for Tulu3,
  4,648 for Qwen3).

## Hyperparameters (paper)

| Symbol | Value | Source |
|---|---|---|
| K (rubric candidates) | 16 | §4.1, footnote 7 |
| rubric sampling temperature | 1.0 | §4.1 |
| DPO β | 0.1 (default) | §4.2, standard DPO |
| GRPO clip ε | 0.2 | GRPO/DeepSeek-Math default |
| GRPO KL β | 0.01 | GRPO default |
| training prompts | 5,000 from UltraFeedback | §5, Training Data |
| combined dataset size | 14,806 (Tulu3) / 14,296 (Qwen3) | §5, Training Data |

## Citation

```
@article{c22026,
  title   = {C2: Scalable Rubric-Augmented Reward Modeling from Binary Preferences},
  journal = {arXiv preprint arXiv:2604.13618},
  year    = {2026}
}
```

## License

MIT.
