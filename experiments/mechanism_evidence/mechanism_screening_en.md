# Systematic Mechanism Screening for Cross-Carrier Few-Shot Glyph Recognition

> English manuscript section. Scope: exp_011–exp_016. All experiments share one protocol:
> `CC_core`, **118 classes**, **9,331 out-of-fold queries**, **4-fold strict source-LOSO**,
> the **original frozen 5-shot support sets** (never resampled), and zero access to the sealed `Y` source.
> Significance is assessed with a paired **group-cluster bootstrap** (2,000 resamples over `group_id`).

---

## 1. Motivation

Frozen self-supervised features such as DINOv2-B/14 already encode rich local structure.
A natural hypothesis is therefore that *additional hand-designed visual mechanisms* — directional edges,
multi-scale context, frequency band selection, channel relations, candidate relations, support-conditioned
modulation, or higher-order interaction — should further improve fine-grained cross-carrier glyph recognition.
We test this hypothesis systematically with a **single fixed backbone, a single data protocol, and a single
evaluation pipeline**, so that any measured difference is attributable to the mechanism under test rather than
to preprocessing, splits, or tuning.

The reference system, **A1**, is deliberately minimal:

$$
\text{A1}:\quad \hat{c}=\arg\max_{c\in\mathcal{C}_{5}}\; f_{\theta}\big(\phi(q,c)\big),
\qquad
\phi(q,c)=\big[\,\ell_{c},\,\log p_{c},\,s^{\text{med}}_{c},\,s^{\text{proto}}_{c},\,r^{\text{free}}_{c},\,r^{\text{pos}}_{c},\,r^{\text{free},+}_{c},\,r^{\text{pos},+}_{c}\,\big]
$$

where $\ell_c,\log p_c$ are the C3 probe's candidate logit and log-probability, $s^{\text{med}}_c, s^{\text{proto}}_c$ are
medoid and five-sample prototype cosine similarities, $r^{\text{free}}_c, r^{\text{pos}}_c$ are bidirectional patch-matching
scores computed on raw patches, the superscript $+$ denotes the same scores recomputed on patches passed through a
3×3 depth-wise enhancement branch, and $f_\theta$ is a two-layer MLP (8→32→1) trained with a five-way candidate
cross-entropy. **A1 achieves 0.7945 macro-F1 / 0.7994 top-1**, i.e. **+8.12 pp** macro-F1 over the C3 linear probe.

---

## 2. Systematic Mechanism Screening

We screen five mechanism families, each implemented as the *minimal faithful adaptation* of its published design to
the 16×16 DINOv2 patch grid, and each evaluated **in isolation** (never stacked) under an identical protocol:

| Family | Representative design | Best isolated gain vs. the matched control | 95% CI | Verdict |
|---|---|---:|---|---|
| Directional edges (exp_011) | HOG-gated strip convolution | **+0.03 pp** vs. the parameter-identical strip convolution without gating | — | not supported |
| Multi-scale context (exp_012) | 1/3/5 depth-wise branches with spatial softmax fusion | **+0.05 pp** vs. single 3×3 | [−0.34, +0.44] | not supported |
| Frequency / local statistics (exp_013) | band-guided FFT weighting, window-variance gating, wavelet low-frequency purification | **+0.31 pp** (three-branch adaptive fusion) | [−0.09, +0.68] | not supported |
| Candidate relations (exp_015) | pairwise-difference relation matrix over the five candidates | **−0.41 pp** | [−0.98, +0.06] | actively harmful |
| Higher-order mechanisms (exp_016) | support-conditioned affine modulation, structural masking, dynamic interaction FFN, brain-inspired higher-order interaction | **+0.36 pp** | [+0.06, +0.66] | below the +0.5 pp threshold |

Three observations follow directly from the table.

**(i) The mechanisms are individually inert.** None reaches the pre-registered +0.5 pp threshold, and the only
statistically significant non-zero effects are *negative* (structural masking, −0.36 pp, CI [−0.68, −0.04]) or
below threshold (higher-order interaction, +0.36 pp).

**(ii) The mechanisms do not compose.** In exp_012, placing the strip-edge branch and the multi-scale branch in
parallel reduced macro-F1 by **−1.78 pp** (CI [−2.25, −1.34], 0/4 sources positive), because two α-gated residual
rewrites of the patch geometry destroy the local correspondences on which bidirectional patch matching depends.

**(iii) Capacity is not the limiting factor.** A parameter-matched, interaction-free candidate MLP (1,863 parameters)
is statistically indistinguishable from the 321-parameter A1 head (exp_015: −0.15 pp, CI [−0.45, +0.13]), and widening
the evidence vector from 6 to 8 dimensions while keeping the information content fixed changes macro-F1 by
**−0.16 pp** (CI [−0.09, +0.42]; exp_014). Adding parameters without adding information does nothing.

---

## 3. Identity-Controlled Pilot Evaluation

A practical difficulty in screening many mechanisms is cost: each mechanism requires training an enhancement branch,
recomputing patch-level evidence, and refitting the aggregation head. We therefore ran **pilots** (two inner sources
for training, one for validation, 500 validation queries, 1,200 training queries per fold) before committing to full
four-fold evaluation.

Every pilot looked successful — *including a control that contains no mechanism at all*. The control is an adapter with
the same interface as the mechanism branches ($768\!\to\!128\!\to\!768$ projection, group-norm residual, zero-initialised
α) but with the mechanism module replaced by the identity; it has **197k** parameters, matching A1's 3×3 enhancement
branch (202k) rather than the mechanisms under test (247k–459k).

| Variant | Pilot Δ (500 queries) | Full Δ (9,331 queries) | Full 95% CI |
|---|---:|---:|---|
| **identity adapter (no mechanism)** | **+1.560 pp** | **+0.015 pp** | [−0.24, +0.27] |
| support-conditioned affine modulation | +1.569 pp | −0.074 pp | [−0.36, +0.22] |
| structural masking | +1.547 pp | −0.359 pp | [−0.68, −0.04] |
| dynamic interaction FFN | +1.650 pp | +0.160 pp | [−0.14, +0.46] |
| higher-order interaction | +1.627 pp | +0.356 pp | [+0.06, +0.66] |

The pilot ranking carries **no information** about the full ranking (pilot spread ≤ 0.11 pp; full spread 0.72 pp), and the
control "passes" the pilot while being exactly null in full evaluation. A protocol-level diagnostic explains why:
re-running the pilot protocol on a *fixed* evidence array with repeated resampling gives a between-repeat standard
deviation of **6–8 pp** at 500 validation queries (and 3.6 pp at 2,000 queries). A ±1.5 pp decision at 500 queries is
therefore inside the noise. Perturbing the scale and offset of the local-evidence dims has no effect (≤ 0.03 pp), because
per-fold standardisation absorbs it — so the bias is **sampling variance, not distribution shift**.

**Consequence for practice.** Whenever a cheap pilot is used to triage mechanisms, it must be accompanied by
(a) a mechanism-free identity control, and (b) full-protocol confirmation for any survivor. Without the identity control,
this study would have reported four positive mechanisms instead of zero.

---

## 4. Evidence of Complementary Mechanisms

The mechanism screen is uniformly negative, yet A1 improves macro-F1 by **+8.12 pp** over C3 (CI [+7.38, +8.91]).
exp_014 isolates where this gain comes from with a 2×2 factorial design over
*evidence source* (raw vs. 3×3-enhanced patches) × *aggregation* (scalar λ-fusion vs. the 8-dimensional evidence MLP):

| Component | Effect | 95% CI |
|---|---|---:|
| 3×3 enhancement, without the evidence MLP | **+1.30 pp** | [+0.94, +1.66] |
| 3×3 enhancement, with the evidence MLP | **+2.61 pp** | [+2.12, +3.15] |
| evidence MLP, on raw evidence | **+2.78 pp** | [+2.19, +3.37] |
| evidence MLP, on 3×3-enhanced evidence | **+4.09 pp** | [+3.52, +4.75] |
| **interaction** $(D\!-\!C)-(B\!-\!A')$ | **+1.31 pp** | **[+0.75, +1.93]** |
| width effect (6→8 dims, same information) | −0.16 pp | [−0.09, +0.42] |

The interaction term is significantly positive: each component is worth **roughly twice as much** in the presence of
the other. Mechanistically, the 3×3 branch increases the separability of *near-miss* candidates in the patch-matching
evidence, while the MLP is precisely the component able to exploit a conditional, sample-dependent weighting of that
evidence — a scalar fusion weight cannot express "trust local evidence here, trust the probe there".

Three independent lines of evidence corroborate this account.

**(a) Where the gain occurs.** Stratifying accuracy by the rank of the true class in the C3 ordering shows that the
improvement is concentrated on near-miss candidates:

| Model | rank 1 | rank 2 | rank 3 | rank 4 | rank 5 |
|---|---:|---:|---:|---:|---:|
| C3 probe | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| C3 + λ-fusion (raw evidence) | 0.973 | 0.384 | 0.219 | 0.140 | 0.118 |
| C3 + 8-dim MLP (raw evidence) | 0.966 | 0.556 | 0.417 | 0.240 | 0.236 |
| **A1 (3×3 evidence + MLP)** | **0.976** | **0.640** | **0.549** | **0.475** | **0.451** |

A1 recovers **64%** of C3's second-ranked candidates and **45%** of its fifth-ranked ones, at a cost of only 2.4 pp
on rank-1 cases. This is why top-1 (+8.4 pp) and macro-F1 (+8.1 pp) move together: the gains accrue on samples the
probe was guaranteed to miss.

**(b) Sample-level complementarity.** Of the 2,649 queries misclassified by C3, the 3×3 branch alone fixes 621 and the
raw-evidence MLP alone fixes 750, of which **511 are fixed by both**. A1 fixes **937**, i.e. it additionally fixes
**179 samples that neither component alone can fix** — direct evidence of complementarity rather than redundancy.

**(c) Recourse to information outside the prototype.** Defining the prototype margin as the similarity gap between the
true class prototype and the best incorrect prototype, the fraction of *correct* predictions that occur despite a
**negative** margin rises monotonically with model strength: **6.96%** (C3) → 14.4% (raw-evidence MLP) → **16.8%** (A1).
Stronger models increasingly succeed on samples where global prototype similarity points to the wrong class, which is
only possible if the local patch-correspondence evidence carries information the prototype does not. Consistently, a
prototype-fusion variant selects λ = 0 on every inner split (i.e. the prototype is redundant with the probe), whereas
local patch matching contributes +2.7 pp on its own.

The effect is broad rather than driven by a few classes: **108 of 118** classes improve, **10** degrade (median per-class
ΔF1 = +0.076), and the improvement survives on the hardest held-out source.

---

## 5. Analysis of Negative Results

We attribute the uniform failure of the mechanism screen to three factors, each with direct empirical support.

**Information saturation.** Direction, spatial frequency, local variance, and channel co-occurrence are exactly the
statistics that self-supervised pretraining internalises. Recomputing them on top of DINOv2 patches re-encodes the same
information at a lower signal-to-noise ratio. The strongest single piece of evidence is that supplying HOG orientation
as an *input feature* degrades macro-F1 by **1.10 pp** (CI [−1.65, −0.59]), while the identical convolution *without*
orientation gating improves it — the descriptor is redundant and noisy, not merely unhelpful.

**Aggregation dominates evidence.** Holding the evidence fixed and changing only the aggregator moves performance from
+1.30 pp (scalar λ) to +4.09 pp (8-dimensional MLP). Conversely, holding the aggregator fixed and changing the mechanism
moves performance by at most 0.4 pp across four very different designs. The bottleneck is therefore in *how* evidence is
combined, not in *what* evidence is computed — which also explains why the cheapest possible upgrade (a wider head) does
nothing, and why candidate-relation modelling actively hurts (−0.41 pp): the 8-dimensional evidence already contains the
candidate-relative information (probe logit and within-candidate normalisation), so an explicit pairwise-difference term
mainly amplifies noise.

**Inductive-bias mismatch.** The target signal here is a *sub-stroke* difference — stroke connectivity and local topology
between images of the same character written on different carriers. The screened mechanisms are designed for image-level
saliency: support-conditioned affine modulation pools support evidence to a single channel-wise statistic (destroying
spatial structure); structural masking multiplies features by a channel softmax mask (over-smoothing local detail, −0.36 pp);
dynamic interaction reassigns channels across space; higher-order channel similarity is computed over globally pooled
channel responses. On a 16×16 grid, all of these operate at a coarser granularity than the discriminative signal.

**What survives.** The only components that survive controlled testing are (i) a plain 3×3 depth-wise local enhancement,
and (ii) an MLP that consumes *per-candidate patch-matching evidence*. Neither is novel in isolation; their **interaction**
is what produces the +8.12 pp. We therefore report the mechanism screen as a negative result with a constructive conclusion:
for this task, effort is better spent on the *evidence–aggregation interface* than on additional visual priors.

---

## 6. Reporting Standards Adopted

1. Every mechanism is compared against a **matched control that isolates the mechanism** (orientation gating vs. no
   gating; multi-scale vs. single scale; relation matrix vs. interaction-free head of matched width).
2. Every reported gain is accompanied by a **paired group-cluster bootstrap CI** and the number of held-out sources
   with positive gain; no effect is claimed on a point estimate alone.
3. Pilot triage is reported **together with** the full-protocol result, including the cases where the pilot was wrong.
4. Multi-seed results are reported per seed with per-seed CIs; the mean is reported as mean ± std over three seeds,
   and a single seed's CI is never presented as the CI of the mean.
5. Negative results are retained in full (per-class, per-source, and per-rank breakdowns) rather than summarized away.
