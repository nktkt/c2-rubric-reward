"""
C2: Cooperative yet Critical Rubric-Augmented Reward Modeling — faithful to
https://arxiv.org/abs/2604.13618 (§4.1, §4.2, §4.3, §4.4).

Notation (paper §3, §4):
    c  = (x, y_A, y_B)         : context — prompt + two candidate responses
    l  ∈ {A, B}                 : gold preference label
    l̄  = opposite of l
    M  : base model, used both as rubric generator M_g and verifier M_v
    G_φ: learned rubric generator (DPO-tuned from M)
    V_θ: learned rubric-augmented verifier (GRPO-tuned from M)
    r   : a rubric (reasoning + yes/no checklist)
    q   ∈ {helpful, misleading} : verifier's rubric assessment
    l̂   ∈ {A, B}                : verifier's preference prediction

§4.1 — Synthesizing Helpful and Misleading Rubrics
    Judge margin without rubric:
        m_∅(c, l) = log p_{M_v}(l | c) − log p_{M_v}(l̄ | c)            (Eq. 1)

    Judge margin with a sampled rubric r_k ~ M_g(· | c), K = 16, temp = 1.0:
        m(r_k) = log p_{M_v}(l | c, r_k) − log p_{M_v}(l̄ | c, r_k)     (Eq. 2)

    Contrastive sets:
        R+ = { r_k | m(r_k) > max(0, m_∅) }                              (Eq. 3)
        R− = { r_k | m(r_k) < min(0, m_∅) }                              (Eq. 4)

    Picked extrema:
        r+ = argmax_{r ∈ R+} m(r)                                         (Eq. 5)
        r− = argmin_{r ∈ R−} m(r)                                         (Eq. 6)

    An example is retained only if both R+ and R− are nonempty.

§4.2 — Training Rubric Generator (DPO)
    G_φ is trained with DPO on pairs (c, r+, r−), r+ chosen:
        L_DPO(φ) = − E_{(c, r+, r−)} [
            log σ( β · ( log π_φ(r+|c) − log π_ref(r+|c)
                        − log π_φ(r−|c) + log π_ref(r−|c) ) ) ]          (Eq. 7)

§4.3 — Training Rubric-Augmented Verifier (GRPO)
    Binary (±1) rewards:
        R_f  = format reward:   +1 iff <analyze>..</analyze><answer>..</answer>
        R_p  = preference:      +1 iff l̂ == l
        R_r  = rubric reward:   +1 iff q matches the synthesized label for r
    Total reward:
        rubric-free task:           R = R_f + R_p
        rubric-augmented task:      R = R_f + R_p + R_r                   (Eq. 8)

    GRPO: per-prompt group-relative advantage (G samples per context):
        A_i  = (R_i − mean(R)) / (std(R) + ε)                              (Eq. 9)
        L_GRPO = − E [ min( ρ_i · A_i, clip(ρ_i, 1−ε_c, 1+ε_c) · A_i ) ]
                 + β_KL · KL(π_θ || π_ref)                                (Eq. 10)
        with ρ_i = π_θ(o_i|c) / π_old(o_i|c).

§4.4 — Selective Inference with Rubric
    At test time, sample r ~ G_φ(·|c) and query V_θ to get (q, l̂).
      - if q == helpful    → return l̂                                    (Eq. 11)
      - otherwise          → revert to rubric-free V_θ(c), return l̂'

This file is the model-agnostic PyTorch core of C2. It never assumes any
particular architecture: everything is expressed in terms of per-example
log-probabilities from a generator and a verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import torch
import torch.nn.functional as F

# Defaults from the paper / Appendix B / Appendix C
DEFAULT_K_RUBRICS = 16          # §4.1, footnote 7
DEFAULT_RUBRIC_TEMP = 1.0       # §4.1
DEFAULT_DPO_BETA = 0.1          # standard DPO temperature
DEFAULT_CLIP_EPS = 0.2          # GRPO PPO-style clip
DEFAULT_KL_BETA = 0.01          # GRPO KL regularization
HELPFUL = 1                     # q == helpful
MISLEADING = 0                  # q == misleading


# ---------------------------------------------------------------------------
# Protocols: architecture-agnostic interfaces to a verifier and a generator
# ---------------------------------------------------------------------------


class Verifier(Protocol):
    """Produces log-probabilities for each preference label, optionally
    conditioned on a rubric."""

    def label_logprobs(
        self, context: torch.Tensor, rubric: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return log p(l | context [, rubric]) of shape (B, 2)."""
        ...


class RubricGenerator(Protocol):
    """Produces per-example log-prob of a rubric given a context."""

    def rubric_logprob(
        self, context: torch.Tensor, rubric: torch.Tensor
    ) -> torch.Tensor:
        """Return log π(rubric | context) of shape (B,)."""
        ...


# ---------------------------------------------------------------------------
# §4.1 — Synthesize helpful/misleading rubric pairs from binary preferences
# ---------------------------------------------------------------------------


@dataclass
class SynthesizedRubrics:
    """Per-example output of the rubric-synthesis step."""
    kept: torch.Tensor          # (B,) bool: example has both R+ and R−
    m_empty: torch.Tensor       # (B,) m_∅
    m_rubrics: torch.Tensor     # (B, K) m(r_k)
    plus_idx: torch.Tensor      # (B,) index into K of r+
    minus_idx: torch.Tensor     # (B,) index into K of r−


def judge_margin(
    label_logprobs: torch.Tensor,      # (B, 2) log p(l=A), log p(l=B) [| rubric]
    gold_label: torch.Tensor,          # (B,) ∈ {0, 1}
) -> torch.Tensor:
    """Eq. 1 / Eq. 2:  m = log p(l | c [,r]) − log p(l̄ | c [,r]).

    A positive margin means the verifier is leaning toward the correct
    response; negative means it is leaning toward the incorrect one."""
    lp_gold = label_logprobs.gather(-1, gold_label.unsqueeze(-1)).squeeze(-1)
    lp_other = label_logprobs.gather(-1, (1 - gold_label).unsqueeze(-1)).squeeze(-1)
    return lp_gold - lp_other


def synthesize_rubric_pairs(
    m_empty: torch.Tensor,             # (B,)
    m_rubrics: torch.Tensor,           # (B, K)
) -> SynthesizedRubrics:
    """Eqs. 3–6.  Given rubric-free judge margin m_∅ and K per-rubric
    judge margins m(r_k), return for each example (a) whether both R+
    and R− are nonempty, and (b) the indices of r+ = argmax m and
    r− = argmin m within those sets."""
    B, K = m_rubrics.shape

    # Thresholds per the paper (Eqs. 3–4): helpful must improve over
    # max(0, m_∅); misleading must fall below min(0, m_∅).  Using 0 as a
    # floor matters when m_∅ > 0 (already correct) or m_∅ < 0 (already
    # wrong): it forces rubrics to meaningfully shift behavior, not
    # merely echo the baseline.
    hi = torch.clamp(m_empty, min=0.0)      # (B,) max(0, m_∅)
    lo = torch.clamp(m_empty, max=0.0)      # (B,) min(0, m_∅)

    pos_mask = m_rubrics > hi.unsqueeze(-1)  # (B, K)
    neg_mask = m_rubrics < lo.unsqueeze(-1)  # (B, K)

    kept = pos_mask.any(dim=-1) & neg_mask.any(dim=-1)  # (B,)

    # Select r+ = argmax on positive set; r− = argmin on negative set.
    # For rows where the sets are empty, we still return an index (0) —
    # the `kept` mask signals whether the example is usable.
    pos_scores = torch.where(
        pos_mask, m_rubrics, torch.full_like(m_rubrics, float("-inf"))
    )
    neg_scores = torch.where(
        neg_mask, m_rubrics, torch.full_like(m_rubrics, float("+inf"))
    )
    plus_idx = pos_scores.argmax(dim=-1)
    minus_idx = neg_scores.argmin(dim=-1)
    # Safe fallback for rows with empty sets
    plus_idx = torch.where(kept, plus_idx, torch.zeros_like(plus_idx))
    minus_idx = torch.where(kept, minus_idx, torch.zeros_like(minus_idx))

    return SynthesizedRubrics(
        kept=kept,
        m_empty=m_empty,
        m_rubrics=m_rubrics,
        plus_idx=plus_idx,
        minus_idx=minus_idx,
    )


# ---------------------------------------------------------------------------
# §4.2 — DPO loss for the rubric generator
# ---------------------------------------------------------------------------


def dpo_rubric_loss(
    logp_chosen_policy: torch.Tensor,   # (B,) log π_φ(r+ | c)
    logp_rejected_policy: torch.Tensor, # (B,) log π_φ(r− | c)
    logp_chosen_ref: torch.Tensor,      # (B,) log π_ref(r+ | c)
    logp_rejected_ref: torch.Tensor,    # (B,) log π_ref(r− | c)
    beta: float = DEFAULT_DPO_BETA,
) -> torch.Tensor:
    """Eq. 7 — DPO on (r+, r−) contrastive pairs produced by §4.1."""
    pi_logratio = logp_chosen_policy - logp_rejected_policy
    ref_logratio = logp_chosen_ref - logp_rejected_ref
    return -F.logsigmoid(beta * (pi_logratio - ref_logratio)).mean()


# ---------------------------------------------------------------------------
# §4.3 — GRPO training of the rubric-augmented verifier
# ---------------------------------------------------------------------------


def format_reward(has_valid_format: torch.Tensor) -> torch.Tensor:
    """R_f = +1 if <analyze>..</analyze><answer>..</answer>, else −1."""
    return torch.where(has_valid_format, torch.ones_like(has_valid_format, dtype=torch.float32),
                       -torch.ones_like(has_valid_format, dtype=torch.float32))


def preference_reward(
    predicted_label: torch.Tensor,      # (B,) ∈ {0,1}
    gold_label: torch.Tensor,           # (B,) ∈ {0,1}
) -> torch.Tensor:
    """R_p = +1 if l̂ == l else −1."""
    return torch.where(predicted_label == gold_label,
                       torch.ones_like(gold_label, dtype=torch.float32),
                       -torch.ones_like(gold_label, dtype=torch.float32))


def rubric_reward(
    predicted_quality: torch.Tensor,    # (B,) ∈ {HELPFUL, MISLEADING}
    synthesized_quality: torch.Tensor,  # (B,) ∈ {HELPFUL, MISLEADING}
) -> torch.Tensor:
    """R_r = +1 if q matches the §4.1-synthesized label, else −1."""
    return torch.where(predicted_quality == synthesized_quality,
                       torch.ones_like(synthesized_quality, dtype=torch.float32),
                       -torch.ones_like(synthesized_quality, dtype=torch.float32))


def c2_total_reward(
    R_f: torch.Tensor,
    R_p: torch.Tensor,
    R_r: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eq. 8 — rubric-free: R_f + R_p; rubric-augmented: R_f + R_p + R_r."""
    if R_r is None:
        return R_f + R_p
    return R_f + R_p + R_r


def grpo_advantages(
    rewards: torch.Tensor,              # (B, G) G samples per prompt
    eps: float = 1e-6,
) -> torch.Tensor:
    """Eq. 9 — group-relative advantage, standardized per prompt."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True).clamp_min(eps)
    return (rewards - mean) / std


def grpo_loss(
    logp_new: torch.Tensor,             # (B, G) log π_θ(o_i | c)
    logp_old: torch.Tensor,             # (B, G) log π_old(o_i | c)   (detached)
    logp_ref: torch.Tensor,             # (B, G) log π_ref(o_i | c)   (detached)
    advantages: torch.Tensor,           # (B, G)
    clip_eps: float = DEFAULT_CLIP_EPS,
    kl_beta: float = DEFAULT_KL_BETA,
) -> torch.Tensor:
    """Eq. 10 — PPO-style clipped surrogate with KL-to-reference penalty.

    Uses the GRPO convention from Shao et al. (2024): per-sample unbiased
    estimator of KL(π_θ || π_ref) is (π_ref/π_θ − log(π_ref/π_θ) − 1)
    which is always ≥ 0 and matches the paper's DeepSeek-Math variant."""
    ratio = (logp_new - logp_old).exp()
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -torch.min(surr1, surr2).mean()

    # Unbiased KL estimator used by GRPO
    log_diff = (logp_ref - logp_new)
    kl_per_sample = log_diff.exp() - log_diff - 1.0
    kl_term = kl_per_sample.mean()

    return policy_loss + kl_beta * kl_term


# ---------------------------------------------------------------------------
# §4.4 — Selective inference
# ---------------------------------------------------------------------------


def selective_inference(
    verifier: Verifier,
    generator_sample: Callable[[torch.Tensor], torch.Tensor],
    context: torch.Tensor,
    rubric_quality_head: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Eq. 11 — inference-time selective use of the rubric.

    1. r ~ G_φ(· | c)
    2. Query V_θ on (c, r) to get (q, l̂).
    3. If q == HELPFUL, keep l̂.  Otherwise, revert to rubric-free V_θ(c).

    `rubric_quality_head` should return the verifier's q ∈ {0,1} from
    (context, rubric).  This wrapper is the minimal reference behavior —
    real deployments collate q with preference decoding in one pass."""
    r = generator_sample(context)
    logp_with = verifier.label_logprobs(context, rubric=r)     # (B, 2)
    l_with = logp_with.argmax(dim=-1)                          # (B,)
    q = rubric_quality_head(context, r)                        # (B,) ∈ {0,1}

    logp_without = verifier.label_logprobs(context, rubric=None)
    l_without = logp_without.argmax(dim=-1)

    use_rubric = q == HELPFUL
    return torch.where(use_rubric, l_with, l_without)


# ---------------------------------------------------------------------------
# One-shot §4.1 pipeline: generate K rubrics and synthesize (r+, r−)
# ---------------------------------------------------------------------------


def synthesize_from_candidates(
    label_logprobs_no_rubric: torch.Tensor,   # (B, 2)
    label_logprobs_per_rubric: torch.Tensor,  # (B, K, 2)
    gold_label: torch.Tensor,                 # (B,)
) -> SynthesizedRubrics:
    """End-to-end §4.1: given the verifier's label log-probs with and
    without K candidate rubrics, return the per-example (r+, r−)
    indices along with the kept mask."""
    B, K, _ = label_logprobs_per_rubric.shape
    m_empty = judge_margin(label_logprobs_no_rubric, gold_label)       # (B,)

    flat = label_logprobs_per_rubric.reshape(B * K, 2)
    gold_rep = gold_label.repeat_interleave(K)
    m_flat = judge_margin(flat, gold_rep)                              # (B*K,)
    m_rubrics = m_flat.reshape(B, K)                                    # (B, K)

    return synthesize_rubric_pairs(m_empty, m_rubrics)
