# tinker-surprisal-lab

Experiments testing [Pedagogical RL (PRL)](https://oasys-lab.org/papers/pedagogical-rl.pdf) against modern on-policy RL baselines (GRPO, DAPO dynamic sampling, REINFORCE++) and porting PRL's token-surprisal gate to continued pretraining (CPT) against RHO-1 and uniform CPT.

All experiments were conducted on [Tinker](https://tinker-docs.thinkingmachines.ai/), using less than $50 USD of compute ($48.27 total) with zero local GPUs.

Writeup: [Does Pedagogical RL (and Surprisal Gating) Actually Pay Off?](https://ethantsliu.github.io/pedagogical-rl-surprisal)

## Repository Layout

- `shared/budget.py` — Hard `--max-usd` budget guard tracking prefill, sampling, and training tokens against Tinker model rates.
- `shared/surprisal.py` — Exact PRL Eq. (1)–(2) jump-gap (`d_t^jump`, `G_jump`, `G_mean_gap`, `G_leak`), Appendix C.2 sigmoid surprisal gate, and mid-training weighting modes (`uniform`, `hard_top`, `pedagogical_low`, `goldilocks_band`, `goldilocks_quantile`).
- `shared/tinker_utils.py` — Tinker SDK wrapper using `topk_prompt_logprobs=1` for single-pass exact jump gaps and per-token loss weights in `forward_backward`.
- `exp_prl/` — Pedagogical RL vs. GRPO, DAPO, REINFORCE++, and naive privileged SFT on AIME, MATH-500, and ProcessBench Omni-MATH (`prl.py`, `tasks.py`, `plot.py`).
- `exp_goldilocks/` — Surprisal-gated continued pretraining under 0%–30% alien-span corpus noise (`run_cpt.py`, `data.py`, `plot.py`).
- `tests/` — Unit tests covering surprisal math, budget enforcement, parsing, and weighting invariants.

## Setup

```bash
uv sync
export TINKER_API_KEY="your-tinker-key"
uv run pytest -q
```

## Reproducing the Experiments

### 1. Pedagogical RL on ProcessBench Omni-MATH (confound-free, non-thinking student)

```bash
uv run python -m exp_prl.prl \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --dataset processbench_omnimath \
  --student-no-think \
  --max-usd 12.0 \
  --arms base grpo grpo_dapo reinforce_pp naive_priv_sft prl_mean_gap prl_full \
  --n-train 200 --n-eval 150 --teacher-steps 25 \
  --student-max-tokens 2048 --teacher-max-tokens 3072 \
  --rl-loss-fn ppo --rl-lr 2e-5 \
  --output-dir runs/exp_prl_processbench_clean
```

### 2. Pedagogical RL on AIME (3,072-token student budget)

```bash
uv run python -m exp_prl.prl \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --dataset aime \
  --max-usd 15.0 \
  --arms base grpo grpo_dapo reinforce_pp naive_priv_sft prl_mean_gap prl_full \
  --n-train 45 --n-eval 45 --teacher-steps 20 \
  --student-max-tokens 3072 --teacher-max-tokens 5120 \
  --rl-loss-fn ppo --rl-lr 2e-5 --seed 42 \
  --output-dir runs/exp_prl_aime_nemotron_s42
```

### 3. Surprisal-Gated Mid-Training (CPT) Noise Sweep & 7.5-Nat Outlier Ablation

```bash
# Clean / 5% / 15% / 30% alien-span noise sweep on MATH Level 4-5
uv run python -m exp_goldilocks.run_cpt \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --max-usd 2.5 \
  --arms uniform hard_top pedagogical_low goldilocks_band goldilocks_quantile \
  --n-train 1024 --n-eval 100 --n-anchor 64 --n-acc-eval 40 \
  --batch-size 32 --epochs 2 --lr 5e-5 --rank 16 \
  --low-nats 0.3 --high-nats 3.5 --spike-noise-frac 0.30 \
  --output-dir runs/exp_goldilocks_paid_nemotron_n030

# Outlier-only 7.5-nat ablation
uv run python -m exp_goldilocks.run_cpt \
  --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --max-usd 1.0 \
  --arms pedagogical_low goldilocks_band \
  --n-train 1024 --n-eval 100 --n-anchor 64 --n-acc-eval 40 \
  --batch-size 32 --epochs 2 --lr 5e-5 --rank 16 \
  --low-nats 0.3 --high-nats 7.5 --spike-noise-frac 0.30 \
  --output-dir runs/exp_goldilocks_paid_nemotron_n030_hi75
```

Free-tier sanity checks run at `$0.00` by passing `--model thinkingmachines/Inkling-2-Mini:peft:65536:free`.

## License

MIT
