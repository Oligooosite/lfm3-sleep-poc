# Execution Plan & Handoff for Antigravity — Sleep Framework PoC (`LFM3-1.7B`)

## 1. Objective & Hypothesis
Prove the core mechanism of **"Language Models Need Sleep"** (`arXiv:2606.03979`), built on **Nested Learning / Hope** (`arXiv:2512.24695`) and **Titans** (`arXiv:2501.00663`), using a mini-model proxy on consumer hardware:
- **Knowledge Incorporation:** Distill unseen documents from Wake (In-Context Teacher) into parametric memory (`lora_slow_k`) via On-Policy Reverse KL (GKD) + Levenshtein imitation weighting (LTI), so the model answers accurately **without** the document in prompt.
- **Zero Catastrophic Forgetting:** Freeze consolidated Slow LoRA experts per task (`checkpoints/sleep_bank/lora_slow_{1,2,3}`) + route via `MemoryRouter`, beating sequential `baseline_sft` on Task 1 retention and `general_retention.jsonl`.
- **Lightweight Dreaming:** Mix random pairs of Slow LoRA experts (`add_weighted_adapter`) to synthesize and filter rehearsal Q&A.

## 2. Target Hardware & Model Split
- **Local MacBook Air M5 (6 GB free RAM):**
  - Model: `LiquidAI/LFM3-1.7B-MLX-4bit` (~0.97 GB weights) via `mlx-vlm>=0.7.11`
  - Role: Wake inference (`src/wake.py`), Base/Wake evaluation (`src/eval_harness.py --backend mlx`), dataset editing, code iteration.
  - Guardrail: Keep peak RAM < 4 GB; do **not** run full PyTorch BF16 training locally on 6 GB free RAM.
- **Google Colab (T4 15 GB VRAM / L4 24 GB):**
  - Model: `LiquidAI/LFM3-1.7B` (4-bit NF4 QLoRA via `bitsandbytes` + `peft`)
  - Role: Shared-Base QLoRA training (`src/baseline_sft.py`, `src/sleep_consolidate.py`, `src/sleep_dream.py`) and full comparison eval (`src/eval_harness.py --mode all --backend hf --load-in-4bit`).

## 3. Step-by-Step Execution Checklist

### Phase 1: Local MacBook Setup & Sanity Check (6 GB RAM)
- [x] Create virtual environment and install Mac dependencies:
  ```bash
  cd /Users/sanpong/dev/learning/llm-train
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements-mac.txt
  ```
- [x] Run Wake Phase (In-Context Teacher upper bound) and inspect `data/wake_references.jsonl`:
  ```bash
  python -m src.wake --backend mlx --output data/wake_references.jsonl
  ```
  - **Pass bar:** In-Context Match >= 80%. If `mlx_vlm.prompt_utils.apply_chat_template` signature differs in the installed version, adapt `generate_mlx()` in `src/wake.py` and `evaluate_mlx()` in `src/eval_harness.py`.
- [x] Run Zero-Shot Base Eval on Mac:
  ```bash
  python -m src.eval_harness --mode base --backend mlx
  ```
  - **Pass bar:** Task 1–3 Match ≈ 0% (confirms zero data leakage), General Retention >= 75%.

### Phase 2: Colab Training & Continual Learning Comparison
- [ ] Sync `/Users/sanpong/dev/learning/llm-train` to Google Drive or GitHub and open `notebooks/colab_sleep_poc.ipynb` on Colab T4.
- [ ] Install `requirements-colab.txt` and verify `AutoModelForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B", trust_remote_code=True)` loads cleanly in 4-bit.
- [ ] Run Baseline Continual SFT (Task 1 → 2 → 3 on a single overwritten LoRA):
  ```bash
  python -m src.baseline_sft --tasks 1 2 3 --epochs 5 --lr 3e-4
  ```
- [ ] Run Sleep Stage 1 (On-Policy GKD + LTI + Frozen Slow LoRA Bank):
  ```bash
  python -m src.sleep_consolidate --tasks 1 2 3 --epochs 4 --lr 2e-4
  ```
  - Verify `checkpoints/sleep_bank/lora_slow_{1,2,3}` and `checkpoints/sleep_bank/router_index.json` are created, and Avg LTI Sim increases across epochs.
- [ ] Run Sleep Stage 2 (Dreaming — Random Expert Mixing + Curated Rehearsal):
  ```bash
  python -m src.sleep_dream --num-dreams 9 --consolidate
  ```
- [ ] Run full 4-mode evaluation and save `results/eval_summary.json`:
  ```bash
  python -m src.eval_harness --mode all --backend hf --load-in-4bit
  ```
  - Also run with `--oracle-router` to separate **pure consolidation accuracy** from **router accuracy**.

### Phase 3: Verification & Tuning (If Metrics Are Low)
- [ ] If `sleep` Task accuracy is below 60%:
  1. Inspect raw generated answers (check whether `<think>` consumed `max_new_tokens=48` during rollouts; if so, ensure `enable_thinking=False` is honored or raise rollout cap to `96`).
  2. Increase `--epochs` from `4` to `6–8` or tune `gkd_weight` / `lti_imitation_weight` in `config.py`.
  3. Add 2–3 paraphrased Q&A variations per fact in `data/tasks.jsonl` so consolidation generalizes beyond exact wording.
- [ ] If `MemoryRouter` misroutes general questions to a task adapter:
  - Raise `min_similarity` in `MemoryRouter.route()` (default `0.08` → try `0.15–0.20`), or swap TF-IDF for a lightweight sentence embedding model (e.g., `LiquidAI/LFM2.5-Embedding-350M`).

### Phase 4: Next Research Extensions (Post-PoC)
- [ ] Scale dataset from 3 synthetic tasks (15 Q&A) to **20–50 unseen SQuAD v1.1 dev passages** to compare directly against the paper's SQuAD factual incorporation protocol.
- [ ] Add a **per-step forgetting curve** plot (`after_task_1`, `after_task_2`, `after_task_3` from `checkpoints/baseline_sft/` vs `sleep_bank`).
- [ ] Run the exact same pipeline on `Qwen/Qwen3.5-0.8B` (Gated DeltaNet) to compare tri-hybrid conv+attention (`LFM3-1.7B`) vs linear-recurrent fast-weight (`Qwen3.5-0.8B`).

## 4. Known Technical Gotchas (Do Not Regress)
1. **`LFM3-1.7B` HF Loading:** Always pass `trust_remote_code=True` and require `transformers>=5.20.2`.
2. **`LFM3-1.7B` MLX Loading:** Use `mlx-vlm>=0.7.11` (not `mlx-lm`), as `LiquidAI/LFM3-1.7B-MLX-4bit` is served via `mlx-vlm`.
3. **PEFT LoRA Modules:** Keep `target_modules="all-linear"` (verified in LiquidAI TRL docs).
4. **VRAM Budget on Colab T4 (15 GB):** Always keep Teacher + Student on the **same** 4-bit base model using `with model.disable_adapter():` and compute Reverse KL only over the generated response token slice (`[:, s_start:s_end, :]`), never the full prompt.
