"""
End-to-end demo of C2 training (arXiv 2604.13618, §4).

Pipeline mirrors the paper exactly, with tiny tensor-based toy models
standing in for base LMs:

  1. Tiny reward model V_θ (rubric-augmented verifier).
  2. Tiny rubric generator G_φ.
  3. Binary-preference synthetic dataset D = {(x, y_A, y_B, l)}.
  4. §4.1 — for each (c, l) draw K rubric candidates, compute m_∅ and
     m(r_k), build R+ / R− sets, pick (r+, r−).  (c2.synthesize_*)
  5. §4.2 — DPO-train G_φ on (c, r+, r−).               (c2.dpo_rubric_loss)
  6. §4.3 — GRPO-train V_θ on the rubric-augmented task with rewards
           R_f + R_p + R_r.                              (c2.grpo_loss)
  7. §4.4 — report selective-inference accuracy.
  8. Assert mean DPO loss (first 10 vs last 10) decreases, and mean
     GRPO reward increases.

Runs on CPU in ~30 seconds.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from c2 import (
    DEFAULT_CLIP_EPS,
    DEFAULT_DPO_BETA,
    DEFAULT_K_RUBRICS,
    DEFAULT_KL_BETA,
    HELPFUL,
    MISLEADING,
    c2_total_reward,
    dpo_rubric_loss,
    format_reward,
    grpo_advantages,
    grpo_loss,
    preference_reward,
    rubric_reward,
    synthesize_from_candidates,
)

# ---------------------------------------------------------------------------
# Synthetic preference data
# ---------------------------------------------------------------------------
# Context is a feature vector (x, y_A, y_B) stacked; we sample a ground-
# truth scoring direction w*, so the correct label is argmax over
# <w*, y_A>, <w*, y_B>.  A rubric is another feature vector.  A rubric
# is "helpful" when aligned with w* on the direction that distinguishes
# y_A from y_B; "misleading" when anti-aligned.  Candidate rubrics are
# drawn from a mixture so both kinds exist.

CTX_DIM = 12
RUBRIC_DIM = 12
GEN_CODEBOOK_SIZE = 64          # finite rubric codebook so log π is clean


def make_dataset(n: int, seed: int, device: str) -> dict[str, torch.Tensor]:
    """Generate n synthetic preference examples.

    Returns a dict with:
      x        : (n, CTX_DIM)  prompt features
      y_A, y_B : (n, RUBRIC_DIM) response features
      label    : (n,) ∈ {0,1}   gold preference (0=A, 1=B)
      w_star   : (RUBRIC_DIM,)  oracle scoring direction (data-gen only)
    """
    g = torch.Generator(device=device).manual_seed(seed)
    w_star = torch.randn(RUBRIC_DIM, generator=g, device=device)
    w_star = w_star / w_star.norm()

    x = torch.randn(n, CTX_DIM, generator=g, device=device)
    y_A = torch.randn(n, RUBRIC_DIM, generator=g, device=device)
    y_B = torch.randn(n, RUBRIC_DIM, generator=g, device=device)
    score_A = y_A @ w_star
    score_B = y_B @ w_star
    label = (score_B > score_A).long()
    return {"x": x, "y_A": y_A, "y_B": y_B, "label": label, "w_star": w_star}


def build_rubric_codebook(w_star: torch.Tensor, seed: int) -> torch.Tensor:
    """Finite codebook of rubrics; rubrics near +w_star are helpful,
    rubrics near −w_star are misleading, the rest are uninformative."""
    g = torch.Generator(device=w_star.device).manual_seed(seed + 777)
    # 1/3 helpful-ish, 1/3 misleading-ish, 1/3 random
    n_helpful = GEN_CODEBOOK_SIZE // 3
    n_bad = GEN_CODEBOOK_SIZE // 3
    n_rand = GEN_CODEBOOK_SIZE - n_helpful - n_bad
    helpful = w_star.unsqueeze(0) + 0.3 * torch.randn(
        n_helpful, RUBRIC_DIM, generator=g, device=w_star.device
    )
    bad = -w_star.unsqueeze(0) + 0.3 * torch.randn(
        n_bad, RUBRIC_DIM, generator=g, device=w_star.device
    )
    rand = torch.randn(n_rand, RUBRIC_DIM, generator=g, device=w_star.device)
    codebook = torch.cat([helpful, bad, rand], dim=0)
    return codebook / codebook.norm(dim=-1, keepdim=True)


# ---------------------------------------------------------------------------
# Tiny verifier V_θ and tiny rubric generator G_φ
# ---------------------------------------------------------------------------


class TinyVerifier(nn.Module):
    """Outputs two heads:
        - label head:   log p(l=A | c [, r]) / log p(l=B | c [, r])
        - quality head: log p(q=HELPFUL | c, r) / log p(q=MISLEADING | c, r)

    The rubric is an additive side input; when absent we feed zeros."""

    def __init__(self, ctx_dim: int = CTX_DIM, rubric_dim: int = RUBRIC_DIM,
                 hidden: int = 48):
        super().__init__()
        # (x, y_A, y_B, r) → hidden
        in_dim = ctx_dim + 2 * rubric_dim + rubric_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.label_head = nn.Linear(hidden, 2)
        self.quality_head = nn.Linear(hidden, 2)  # 0=MISLEADING, 1=HELPFUL

    def _encode(self, x, y_A, y_B, rubric):
        if rubric is None:
            rubric = torch.zeros(x.size(0), y_A.size(-1), device=x.device)
        return self.trunk(torch.cat([x, y_A, y_B, rubric], dim=-1))

    def label_logprobs(self, x, y_A, y_B, rubric=None):
        h = self._encode(x, y_A, y_B, rubric)
        return F.log_softmax(self.label_head(h), dim=-1)

    def quality_logprobs(self, x, y_A, y_B, rubric):
        h = self._encode(x, y_A, y_B, rubric)
        return F.log_softmax(self.quality_head(h), dim=-1)


class TinyRubricGenerator(nn.Module):
    """Parameterises a categorical over a finite rubric codebook, given
    context.  This is a faithful stand-in for a real LM: log π(r | c)
    is the log-probability of the codebook entry chosen as rubric r."""

    def __init__(self, ctx_dim: int = CTX_DIM, rubric_dim: int = RUBRIC_DIM,
                 hidden: int = 48, codebook_size: int = GEN_CODEBOOK_SIZE):
        super().__init__()
        in_dim = ctx_dim + 2 * rubric_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, codebook_size),
        )

    def logits(self, x, y_A, y_B):
        return self.net(torch.cat([x, y_A, y_B], dim=-1))

    def logprobs(self, x, y_A, y_B):
        return F.log_softmax(self.logits(x, y_A, y_B), dim=-1)

    def sample(self, x, y_A, y_B, k: int, temperature: float = 1.0):
        logits = self.logits(x, y_A, y_B) / temperature
        probs = logits.softmax(dim=-1)
        # (B, k)
        return torch.multinomial(probs, num_samples=k, replacement=True)


# ---------------------------------------------------------------------------
# Utilities: simulated "format validity" and "quality prediction"
# ---------------------------------------------------------------------------


def simulated_format_validity(verifier_conf: torch.Tensor,
                              threshold: float = 0.6) -> torch.Tensor:
    """Toy stand-in for R_f: verifier outputs conforming to the required
    structure when its internal confidence exceeds a threshold.  In a
    real deployment, R_f is parsed from the LM's actual tokens."""
    return verifier_conf > threshold


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def main(seed: int = 0, device: str = "cpu") -> None:
    torch.manual_seed(seed)
    random.seed(seed)

    print("[1/5] building synthetic preference dataset and rubric codebook …")
    data = make_dataset(n=512, seed=seed, device=device)
    codebook = build_rubric_codebook(data["w_star"], seed=seed)

    verifier = TinyVerifier().to(device)
    generator = TinyRubricGenerator().to(device)

    # ---- Warm up the verifier so m_∅ is meaningful -----------------------
    # In the paper, M_v is already an instruction-tuned base model before
    # §4 starts.  Here we give the verifier a short supervised warmup on
    # the binary preference signal (Bradley-Terry-style CE) so that its
    # rubric-free margins are informative when we compute m_∅.  We keep
    # warmup *brief* so |m_∅| stays bounded — the paper's m_∅ histogram
    # (Fig. 2) is concentrated near zero, otherwise §4.1's thresholds
    # max(0, m_∅) / min(0, m_∅) would saturate.
    print("[2/5] warming up verifier on binary preferences …")
    opt_v = torch.optim.AdamW(verifier.parameters(), lr=1e-3)
    for _ in range(30):
        idx = torch.randint(0, data["x"].size(0), (64,), device=device)
        lp = verifier.label_logprobs(
            data["x"][idx], data["y_A"][idx], data["y_B"][idx], rubric=None
        )
        loss = F.nll_loss(lp, data["label"][idx])
        opt_v.zero_grad()
        loss.backward()
        opt_v.step()
    with torch.no_grad():
        warm_acc = (
            verifier.label_logprobs(data["x"], data["y_A"], data["y_B"]).argmax(-1)
            == data["label"]
        ).float().mean().item()
    print(f"      post-warmup rubric-free accuracy ≈ {warm_acc:.3f}")

    # ---- §4.1 synthesize (r+, r−) pairs ----------------------------------
    print(f"[3/5] §4.1 synthesizing helpful/misleading rubrics (K={DEFAULT_K_RUBRICS}) …")
    with torch.no_grad():
        # Sample K rubric candidates per example (uniform at this stage
        # — before generator training — matches the paper's "M prompted
        # to produce rubrics" step.  We use the codebook directly.)
        B = data["x"].size(0)
        K = DEFAULT_K_RUBRICS
        cand_idx = torch.randint(
            0, codebook.size(0), (B, K), device=device
        )
        cand_rubrics = codebook[cand_idx]                              # (B, K, D)

        lp_no = verifier.label_logprobs(
            data["x"], data["y_A"], data["y_B"], rubric=None
        )                                                              # (B, 2)

        lp_per_r = torch.zeros(B, K, 2, device=device)
        for k in range(K):
            lp_per_r[:, k, :] = verifier.label_logprobs(
                data["x"], data["y_A"], data["y_B"], rubric=cand_rubrics[:, k]
            )

    synth = synthesize_from_candidates(
        label_logprobs_no_rubric=lp_no,
        label_logprobs_per_rubric=lp_per_r,
        gold_label=data["label"],
    )
    kept = synth.kept
    print(f"      kept {kept.sum().item()} / {B} examples"
          f" (both R+ and R− nonempty)")
    assert kept.any(), "No usable contrastive rubric pairs; data is degenerate"

    # Gather the selected (r+, r−) and their codebook indices for DPO
    kept_idx = kept.nonzero(as_tuple=True)[0]
    plus_k = synth.plus_idx[kept_idx]
    minus_k = synth.minus_idx[kept_idx]
    # Codebook ids chosen for r+ and r−
    plus_code = cand_idx[kept_idx, plus_k]       # (B_kept,)
    minus_code = cand_idx[kept_idx, minus_k]

    ctx_x = data["x"][kept_idx]
    ctx_yA = data["y_A"][kept_idx]
    ctx_yB = data["y_B"][kept_idx]

    # Reference policy for DPO = frozen copy of the initialized generator
    ref_generator = TinyRubricGenerator().to(device)
    ref_generator.load_state_dict(generator.state_dict())
    for p in ref_generator.parameters():
        p.requires_grad_(False)

    # ---- §4.2 DPO-train the rubric generator -----------------------------
    print("[4/5] §4.2 DPO-training rubric generator G_φ on (c, r+, r−) …")
    opt_g = torch.optim.AdamW(generator.parameters(), lr=3e-3)
    dpo_history: list[float] = []
    DPO_STEPS = 200
    batch = 32
    for step in range(DPO_STEPS):
        idx = torch.randint(0, kept_idx.size(0), (batch,), device=device)
        logp = generator.logprobs(ctx_x[idx], ctx_yA[idx], ctx_yB[idx])
        with torch.no_grad():
            logp_ref = ref_generator.logprobs(
                ctx_x[idx], ctx_yA[idx], ctx_yB[idx]
            )
        lp_pos = logp.gather(-1, plus_code[idx].unsqueeze(-1)).squeeze(-1)
        lp_neg = logp.gather(-1, minus_code[idx].unsqueeze(-1)).squeeze(-1)
        lp_pos_ref = logp_ref.gather(-1, plus_code[idx].unsqueeze(-1)).squeeze(-1)
        lp_neg_ref = logp_ref.gather(-1, minus_code[idx].unsqueeze(-1)).squeeze(-1)

        loss = dpo_rubric_loss(
            lp_pos, lp_neg, lp_pos_ref, lp_neg_ref, beta=DEFAULT_DPO_BETA
        )
        opt_g.zero_grad()
        loss.backward()
        opt_g.step()
        dpo_history.append(loss.item())
        if step % 25 == 0 or step == DPO_STEPS - 1:
            print(f"  DPO step {step:4d}  L_DPO = {loss.item():.4f}")

    # Sanity: post-DPO, the generator should assign higher prob to
    # helpful-side codebook entries on average
    with torch.no_grad():
        lp_now = generator.logprobs(ctx_x, ctx_yA, ctx_yB)              # (B, C)
        mean_pos = lp_now.gather(-1, plus_code.unsqueeze(-1)).mean().item()
        mean_neg = lp_now.gather(-1, minus_code.unsqueeze(-1)).mean().item()
    print(f"      post-DPO mean logπ(r+)={mean_pos:.3f}  "
          f"mean logπ(r−)={mean_neg:.3f}  (expect r+ > r−)")

    # ---- §4.3 GRPO-train the verifier on rubric-augmented task -----------
    print("[5/5] §4.3 GRPO-training verifier V_θ with R_f + R_p + R_r …")
    # Reference policy for KL is the frozen post-warmup verifier
    ref_verifier = TinyVerifier().to(device)
    ref_verifier.load_state_dict(verifier.state_dict())
    for p in ref_verifier.parameters():
        p.requires_grad_(False)

    opt_v2 = torch.optim.AdamW(verifier.parameters(), lr=1e-3)
    G = 8                              # GRPO group size
    STEPS = 150
    reward_history: list[float] = []
    grpo_loss_history: list[float] = []

    for step in range(STEPS):
        # Sample a prompt batch
        bs = 16
        idx = torch.randint(0, kept_idx.size(0), (bs,), device=device)
        x_ = ctx_x[idx]
        yA_ = ctx_yA[idx]
        yB_ = ctx_yB[idx]
        gold = data["label"][kept_idx][idx]

        # For each prompt, draw G rubric samples from G_φ
        # (which by §4.4 is the cooperative generator).  Each sample
        # becomes one GRPO group member.
        with torch.no_grad():
            samp_codes = generator.sample(x_, yA_, yB_, k=G)            # (bs, G)
            samp_rubrics = codebook[samp_codes]                         # (bs, G, D)
            # "Synthesized" quality label q* for the sampled rubric:
            # follow §4.1 ground-truth — helpful if it lifts the margin
            # over max(0, m_∅), misleading if it cuts below min(0, m_∅).
            # We compute this from the CURRENT verifier's judge margins
            # (matching the paper, which recomputes at synthesis time).
            lp_no_ = verifier.label_logprobs(x_, yA_, yB_, rubric=None)
            m_empty_ = lp_no_.gather(-1, gold.unsqueeze(-1)).squeeze(-1) \
                       - lp_no_.gather(-1, (1 - gold).unsqueeze(-1)).squeeze(-1)
            q_syn = torch.zeros(bs, G, dtype=torch.long, device=device)
            for g_ in range(G):
                lp_r = verifier.label_logprobs(
                    x_, yA_, yB_, rubric=samp_rubrics[:, g_]
                )
                m_r = lp_r.gather(-1, gold.unsqueeze(-1)).squeeze(-1) \
                      - lp_r.gather(-1, (1 - gold).unsqueeze(-1)).squeeze(-1)
                is_help = m_r > torch.clamp(m_empty_, min=0.0)
                is_mis = m_r < torch.clamp(m_empty_, max=0.0)
                # For rubrics that fall in the "uninformative" band, we
                # skip them from reward (R_r = 0) — matching the paper's
                # footnote: only rubrics with a decisive effect are used.
                q_syn[:, g_] = torch.where(
                    is_help, torch.full_like(gold, HELPFUL),
                    torch.where(
                        is_mis, torch.full_like(gold, MISLEADING),
                        torch.full_like(gold, -1),   # sentinel for "ignore"
                    ),
                )

        # Verifier forward for each (prompt, rubric) pair — we need both
        # label and quality log-probs so that log π_θ(o | c) equals the
        # joint log-prob of the predicted (l̂, q) tokens.
        total_logp_new = torch.zeros(bs, G, device=device)
        total_logp_ref = torch.zeros(bs, G, device=device)
        rewards = torch.zeros(bs, G, device=device)
        pred_labels = torch.zeros(bs, G, dtype=torch.long, device=device)
        pred_qs = torch.zeros(bs, G, dtype=torch.long, device=device)

        for g_ in range(G):
            r_ = samp_rubrics[:, g_]
            lp_lbl = verifier.label_logprobs(x_, yA_, yB_, rubric=r_)    # (bs, 2)
            lp_q = verifier.quality_logprobs(x_, yA_, yB_, rubric=r_)    # (bs, 2)

            # Sample (l̂, q) jointly by argmax (greedy rollout) —
            # matches practical GRPO implementations that take
            # best-of-one per group member given temperature=0 sampling.
            l_hat = lp_lbl.argmax(dim=-1)
            q_hat = lp_q.argmax(dim=-1)
            pred_labels[:, g_] = l_hat
            pred_qs[:, g_] = q_hat

            # log π_θ(output | c, r) = log p(l̂) + log p(q̂)
            total_logp_new[:, g_] = (
                lp_lbl.gather(-1, l_hat.unsqueeze(-1)).squeeze(-1)
                + lp_q.gather(-1, q_hat.unsqueeze(-1)).squeeze(-1)
            )
            with torch.no_grad():
                lp_lbl_ref = ref_verifier.label_logprobs(x_, yA_, yB_, rubric=r_)
                lp_q_ref = ref_verifier.quality_logprobs(x_, yA_, yB_, rubric=r_)
                total_logp_ref[:, g_] = (
                    lp_lbl_ref.gather(-1, l_hat.unsqueeze(-1)).squeeze(-1)
                    + lp_q_ref.gather(-1, q_hat.unsqueeze(-1)).squeeze(-1)
                )

            # --- rewards ------------------------------------------------
            # R_f: format reward — simulated by requiring the verifier's
            #      max label probability to exceed a confidence threshold.
            conf = lp_lbl.exp().max(dim=-1).values.detach()
            valid = simulated_format_validity(conf)
            Rf = format_reward(valid)
            Rp = preference_reward(l_hat, gold)
            # R_r: only scored when the synthesized label is not "ignore"
            usable = q_syn[:, g_] >= 0
            q_cmp = torch.where(usable, q_syn[:, g_], torch.zeros_like(q_syn[:, g_]))
            Rr_all = rubric_reward(q_hat, q_cmp)
            Rr = torch.where(usable, Rr_all, torch.zeros_like(Rr_all))
            rewards[:, g_] = c2_total_reward(Rf, Rp, Rr)

        advantages = grpo_advantages(rewards.detach())
        # π_old = current policy snapshot (on-policy, single-update GRPO)
        logp_old = total_logp_new.detach()

        loss = grpo_loss(
            logp_new=total_logp_new,
            logp_old=logp_old,
            logp_ref=total_logp_ref,
            advantages=advantages,
            clip_eps=DEFAULT_CLIP_EPS,
            kl_beta=DEFAULT_KL_BETA,
        )
        opt_v2.zero_grad()
        loss.backward()
        opt_v2.step()

        reward_history.append(rewards.mean().item())
        grpo_loss_history.append(loss.item())
        if step % 20 == 0 or step == STEPS - 1:
            print(f"  GRPO step {step:4d}  L={loss.item():.4f}  "
                  f"mean_R={rewards.mean().item():+.3f}  "
                  f"acc(l̂)={(pred_labels.float().mean(dim=-1).round() == gold.float()).float().mean().item():.3f}")

    # ---- §4.4 selective inference accuracy ------------------------------
    print("\nevaluating selective inference on held-out split …")
    eval_data = make_dataset(n=256, seed=seed + 1, device=device)
    with torch.no_grad():
        # baseline: rubric-free
        lp0 = verifier.label_logprobs(
            eval_data["x"], eval_data["y_A"], eval_data["y_B"]
        )
        acc_free = (lp0.argmax(-1) == eval_data["label"]).float().mean().item()

        # sample 1 rubric from G_φ per example
        samp_code = generator.sample(
            eval_data["x"], eval_data["y_A"], eval_data["y_B"], k=1
        ).squeeze(-1)
        samp_r = codebook[samp_code]
        lp_r = verifier.label_logprobs(
            eval_data["x"], eval_data["y_A"], eval_data["y_B"], rubric=samp_r
        )
        lp_q = verifier.quality_logprobs(
            eval_data["x"], eval_data["y_A"], eval_data["y_B"], rubric=samp_r
        )
        q_hat = lp_q.argmax(-1)
        l_with = lp_r.argmax(-1)
        l_free = lp0.argmax(-1)
        l_final = torch.where(q_hat == HELPFUL, l_with, l_free)
        acc_sel = (l_final == eval_data["label"]).float().mean().item()
        acc_forced = (l_with == eval_data["label"]).float().mean().item()
    print(f"  rubric-free       accuracy = {acc_free:.3f}")
    print(f"  always-use-rubric accuracy = {acc_forced:.3f}")
    print(f"  §4.4 selective    accuracy = {acc_sel:.3f}")

    # ---- sanity assertions ----------------------------------------------
    dpo_first = sum(dpo_history[:10]) / 10
    dpo_last = sum(dpo_history[-10:]) / 10
    grpo_first = sum(grpo_loss_history[:10]) / 10
    grpo_last = sum(grpo_loss_history[-10:]) / 10
    r_first = sum(reward_history[:10]) / 10
    r_last = sum(reward_history[-10:]) / 10
    print(f"\nDPO     loss:  first 10 = {dpo_first:.4f}  →  last 10 = {dpo_last:.4f}")
    print(f"GRPO    loss:  first 10 = {grpo_first:.4f}  →  last 10 = {grpo_last:.4f}")
    print(f"GRPO mean R :  first 10 = {r_first:+.3f}  →  last 10 = {r_last:+.3f}")

    assert dpo_last < dpo_first, (
        f"DPO loss did not decrease ({dpo_first:.4f} → {dpo_last:.4f})"
    )
    assert r_last > r_first, (
        f"GRPO mean reward did not increase ({r_first:.3f} → {r_last:.3f})"
    )
    assert acc_sel >= acc_free - 0.02, (
        f"selective inference regressed vs rubric-free "
        f"({acc_free:.3f} → {acc_sel:.3f})"
    )
    print("\nC2: DPO loss decreased, GRPO reward increased, "
          "selective inference retains rubric-free accuracy.")


if __name__ == "__main__":
    main()
