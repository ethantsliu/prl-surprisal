# Twitter/X Thread Draft — Pedagogical RL & Surprisal-Gated Mid-Training ($48.27 on Tinker, zero GPUs)

## Tweet 1 (Hook + Hero Visual: `runs/exp_prl_aime_two_seed.png` or ProcessBench comparison)
All experiments were conducted on Tinker, using less than $50 USD of compute ($48.27, zero local GPUs): I stress-tested MIT OASYS Lab's Pedagogical RL and ported its exact token-surprisal gate to mid-training against RHO-1 and uniform CPT.

Short version: PRL and surprisal gating both work, *but* only in narrow regimes. Here are the 4 surprises we found (including a confound we caught in our own AIME run): 🧵

## Tweet 2 (AIME + Honest Confound Catch)
1/ On real AIME (Nemotron-30B-A3B, 2 seeds = 90 held-out problems, 3K cap):
- Base: 16.7% p@1 / 24.4% p@4
- GRPO ($1.28): 17.5%
- DAPO 20/20 nonzero steps ($4.23): 21.7%
- REINFORCE++ ($1.93): 15.6%
- Naive privileged SFT: 17.8% (70.4% demo leak!)
- **PRL ($2.48): 30.3% p@1 / 41.1% p@4 (0.0% demo leak)**

Looked like a blowout—until we checked accuracy *when rollouts finished before 3K tokens*: base was 100.0% accurate when finished! PRL doubled solved problems mainly by **compressing CoTs (2,226 → 550 tokens)** where GRPO/DAPO/REINFORCE++ all failed.

## Tweet 3 (Confound-Free ProcessBench Omni-MATH — `runs/exp_prl_processbench_clean/prl_summary.png`)
2/ To remove the length confound, we ran ProcessBench Omni-MATH (finding the exact first wrong step in Olympiad proofs, 150 held-out / 600 rollouts per arm, 90–99% finish rate, non-thinking student):
- Base: 40.0% p@1 (43.8% when finished, 65.3% p@4)
- **Plain GRPO ($0.69): 49.0% p@1 / 76.7% p@4 / 54.3% acc when finished**
- DAPO ($1.68): 41.7% p@1 / 68.7% p@4 — highest acc when finished (**59.9%!**), but length grew 422→1,097 tok (30.7% truncation)
- PRL Full ($3.06): 50.8% p@1 / 73.3% p@4 / 51.5% acc when finished

Takeaway: when on-policy pass@4 is already healthy (~65%), vanilla $0.69 GRPO matches/beats $3.06 PRL at 4.4× lower cost. Save PRL for genuinely pass@k ≈ 0 tasks (or tight token budgets).

## Tweet 4 (Porting PRL's Surprisal Gate to Mid-Training — `runs/exp_goldilocks_paid_nemotron_crossover.png`)
3/ PRL's Appendix C.2 downweights high-surprisal spikes (`w_t = sigmoid(kappa * (log p - b))`)—the exact opposite of RHO-1 ("train on high-loss tokens"). We tested both vs uniform CPT across 0%→30% alien-span noise on Nemotron-30B-A3B (542k toks/arm) and Qwen3.5-4B:
- **RHO-1 (`hard_top`) breaks monotonically under noise** (−0.291 → −0.260 nats) because it upweights garbage 2×.
- **PRL's 3.5-nat gate is 100% noise-invariant**, yet trails uniform (−0.203 vs −0.289) because 3.5–7.0 nat math tokens are real signal, not noise.
- **Raising the gate to 7.5 nats** (suppressing only extreme >7.5-nat outliers) recovers full NLL on both architectures: Nemotron 30%-noise hits **−0.2890** (`pedagogical_low`, 5.8× less forgetting drift than uniform: +0.0019 vs +0.0110) and **−0.2876** (`goldilocks_band`, **−0.0015** zero forgetting!); Qwen3.5-4B 20%-noise jumps −0.1207 → **−0.2339** (edging uniform −0.2335) and flips anchor drift from +0.0530 to −0.0472.

## Tweet 5 (The Quantile-Clipping Paradox)
4/ Funniest negative result: naive `[p25, p75]` quantile clipping blew up on clean math (**+0.63 nats** on Nemotron, **+0.65 nats** on Qwen3.5-4B) because >50% of tokens sit below 0.03 nats, trapping `p75` at 0.70 nats.

Adding **30% random garbage noise** shifted `p75` into the real Goldilocks band and paradoxically made clean eval NLL **−0.79 nats better** (+0.63 → −0.15). Never quantile-clip right-skewed LLM surprisals!

## Tweet 6 (Link to Blog + Code)
Full writeup (with all tables, math, and confound breakdowns): [BLOG_URL]
Code (~200-line Tinker PRL + CPT harness, runs from a laptop with zero GPUs): [GITHUB_URL]
