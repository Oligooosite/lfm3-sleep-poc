"""Sleep Stage 2: Lightweight Dreaming (Random Expert Mixing + Curated Rehearsal).

Proxy for the Dreaming stage in arXiv:2606.03979:
  1. Random Expert Selection: Randomly selects pairs of consolidated Slow LoRA adapters and
     blends them with random weights to synthesize cross-domain rehearsal examples ("dreams").
  2. Curated Rehearsal: Scores each dream by negative log-likelihood / loss informativeness
     (keeps samples in the productive mid-loss band, filtering out trivial or incoherent ones).
  3. Optional Consolidation: Runs a brief refinement pass on curated dreams into `dream_adapter`.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import DATA_DIR, LORA_CFG, MODEL_CFG, SLEEP_CFG
from src.metrics import MemoryRouter, save_jsonl, strip_thinking


def select_compute_dtype() -> torch.dtype:
    """Use bfloat16 on Ampere+ (SM >= 8.0) and float16 on Turing/T4 (SM 7.5) or CPU."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def main() -> None:
    parser = argparse.ArgumentParser(description="Sleep Stage 2: Dreaming (Random Expert Mixing)")
    parser.add_argument("--bank-dir", type=Path, default=SLEEP_CFG.sleep_bank_dir)
    parser.add_argument("--num-dreams", type=int, default=9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "dreams_curated.jsonl")
    parser.add_argument("--consolidate", action="store_true", help="Fine-tune a dream rehearsal adapter")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    router = MemoryRouter(args.bank_dir / "router_index.json")
    if len(router.records) < 2:
        raise RuntimeError(
            f"Need at least 2 consolidated Slow LoRA experts in {args.bank_dir}. "
            "Run `python -m src.sleep_consolidate --tasks 1 2 3` first."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CFG.hf_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=select_compute_dtype(),
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_CFG.hf_model_id,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # Load all frozen Slow LoRA experts into one PeftModel container
    first = router.records[0]["adapter_name"]
    peft_model = PeftModel.from_pretrained(
        base_model,
        str(args.bank_dir / first),
        adapter_name=first,
    )
    for rec in router.records[1:]:
        name = rec["adapter_name"]
        peft_model.load_adapter(str(args.bank_dir / name), adapter_name=name)

    peft_model.eval()
    dreams = []

    print(f"[Sleep Stage 2 / Dreaming] Generating {args.num_dreams} synthetic dreams ...")
    for idx in range(args.num_dreams):
        pair = rng.sample(router.records, 2)
        w1 = round(rng.uniform(0.35, 0.65), 2)
        w2 = round(1.0 - w1, 2)
        mix_name = f"dream_mix_{idx}"

        peft_model.add_weighted_adapter(
            adapters=[pair[0]["adapter_name"], pair[1]["adapter_name"]],
            weights=[w1, w2],
            adapter_name=mix_name,
            combination_type="linear",
        )
        peft_model.set_adapter(mix_name)

        prompt_msgs = [
            {
                "role": "system",
                "content": (
                    "Generate one concise factual question and its exact answer combining "
                    "details from your consolidated operational knowledge."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Create a short Q&A rehearsing facts from '{pair[0]['domain']}' "
                    f"and '{pair[1]['domain']}'. Format as:\nQ: ...\nA: ..."
                ),
            },
        ]
        try:
            inputs = tokenizer.apply_chat_template(
                prompt_msgs,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(peft_model.device)
        except TypeError:
            inputs = tokenizer.apply_chat_template(
                prompt_msgs,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(peft_model.device)

        with torch.no_grad():
            out = peft_model.generate(
                **inputs,
                max_new_tokens=96,
                do_sample=True,
                temperature=0.8,
                top_k=50,
                use_cache=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_ids = out[0][inputs["input_ids"].shape[-1] :]
            dream_text = strip_thinking(tokenizer.decode(gen_ids, skip_special_tokens=True))

            # Score informativeness (NLL on base model without adapter)
            full_ids = out[:, : min(out.shape[1], MODEL_CFG.max_seq_len)]
            with peft_model.disable_adapter():
                nll = float(peft_model(input_ids=full_ids, labels=full_ids).loss.item())

        peft_model.delete_adapter(mix_name)

        dreams.append(
            {
                "dream_id": idx + 1,
                "experts": [pair[0]["adapter_name"], pair[1]["adapter_name"]],
                "weights": [w1, w2],
                "nll_score": round(nll, 4),
                "text": dream_text,
            }
        )

    # Curated Rehearsal filter: keep productive middle-to-high signal band (1.0 <= NLL <= 6.5)
    curated = [d for d in dreams if 1.0 <= d["nll_score"] <= 6.5 and len(d["text"]) >= 20]
    if not curated:
        curated = sorted(dreams, key=lambda x: x["nll_score"])[: max(1, len(dreams) // 2)]

    save_jsonl(args.output, curated)
    print(f"[Dreaming] Kept {len(curated)}/{len(dreams)} curated dreams -> {args.output}")

    if args.consolidate and curated:
        print("[Dreaming] Running brief rehearsal refinement on curated dreams ...")
        peft_model.unload()
        base_model = prepare_model_for_kbit_training(base_model)
        dream_cfg = LoraConfig(
            r=LORA_CFG.r,
            lora_alpha=LORA_CFG.lora_alpha,
            lora_dropout=LORA_CFG.lora_dropout,
            target_modules=LORA_CFG.target_modules,
            task_type="CAUSAL_LM",
        )
        dream_model = get_peft_model(base_model, dream_cfg)
        dream_model.train()
        opt = torch.optim.AdamW(dream_model.parameters(), lr=1e-4)

        for epoch in range(2):
            tot = 0.0
            for d in curated:
                ids = tokenizer.encode(d["text"], return_tensors="pt").to(dream_model.device)
                opt.zero_grad()
                loss = dream_model(input_ids=ids, labels=ids).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dream_model.parameters(), 1.0)
                opt.step()
                tot += float(loss.item())
            print(f"  Dream Epoch {epoch+1}/2 | Rehearsal Loss: {tot/len(curated):.4f}")

        SLEEP_CFG.dream_dir.mkdir(parents=True, exist_ok=True)
        dream_model.save_pretrained(SLEEP_CFG.dream_dir)
        print(f"[Dreaming] Saved rehearsal adapter -> {SLEEP_CFG.dream_dir}")


if __name__ == "__main__":
    main()
