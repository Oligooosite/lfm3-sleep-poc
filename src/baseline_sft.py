"""Baseline: Standard Continual SFT on a single shared LoRA adapter.

Trains sequentially on Task 1 -> Task 2 -> Task 3 by overwriting the SAME LoRA weights,
demonstrating Catastrophic Forgetting to contrast against Sleep Consolidation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import DATA_DIR, LORA_CFG, MODEL_CFG, SLEEP_CFG
from src.metrics import load_jsonl


def select_compute_dtype() -> torch.dtype:
    """Use bfloat16 on Ampere+ (SM >= 8.0) and float16 on Turing/T4 (SM 7.5) or CPU."""
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _to_token_ids(encoded) -> list[int]:
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def format_sft_example(tokenizer, question: str, answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    prompt_msgs = [
        {"role": "system", "content": "Answer concisely and accurately from memory."},
        {"role": "user", "content": question},
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": answer}]

    try:
        prompt_ids = tokenizer.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
        full_ids = tokenizer.apply_chat_template(
            full_msgs, add_generation_prompt=False, enable_thinking=False, tokenize=True
        )
    except TypeError:
        prompt_ids = tokenizer.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=True
        )
        full_ids = tokenizer.apply_chat_template(
            full_msgs, add_generation_prompt=False, tokenize=True
        )

    prompt_ids = _to_token_ids(prompt_ids)
    full_ids = _to_token_ids(full_ids)

    input_ids = torch.tensor(full_ids, dtype=torch.long)
    labels = input_ids.clone()
    labels[: len(prompt_ids)] = -100
    return input_ids, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Continual SFT Baseline (Single Overwritten LoRA)")
    parser.add_argument("--tasks", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--tasks-file", type=Path, default=DATA_DIR / "tasks.jsonl")
    parser.add_argument("--output-dir", type=Path, default=SLEEP_CFG.sft_dir)
    args = parser.parse_args()

    tasks_list = load_jsonl(args.tasks_file)
    all_tasks = {t["task_id"]: t for t in tasks_list}
    task_ids = args.tasks if args.tasks is not None else [t["task_id"] for t in tasks_list]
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
    base_model = prepare_model_for_kbit_training(base_model)

    lora_cfg = LoraConfig(
        r=LORA_CFG.r,
        lora_alpha=LORA_CFG.lora_alpha,
        lora_dropout=LORA_CFG.lora_dropout,
        target_modules=LORA_CFG.target_modules,
        task_type="CAUSAL_LM",
    )
    model: PeftModel = get_peft_model(base_model, lora_cfg)
    model.train()

    for task_id in task_ids:
        task = all_tasks[task_id]
        print(f"\n[Baseline SFT] Sequentially fine-tuning on Task {task_id}: {task['domain']}", flush=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

        for epoch in range(1, args.epochs + 1):
            total_loss = 0.0
            for qa in task["qa_pairs"]:
                input_ids, labels = format_sft_example(tokenizer, qa["question"], qa["answer"])
                input_ids = input_ids.unsqueeze(0).to(model.device)
                labels = labels.unsqueeze(0).to(model.device)

                optimizer.zero_grad()
                out = model(input_ids=input_ids, labels=labels)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(out.loss.item())

            avg_loss = total_loss / len(task["qa_pairs"])
            print(f"  Epoch {epoch}/{args.epochs} | SFT Loss: {avg_loss:.4f}", flush=True)

        # Save snapshot after each task so you can measure forgetting step-by-step
        snap_dir = args.output_dir / f"after_task_{task_id}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(snap_dir)
        print(f"  Saved snapshot -> {snap_dir}", flush=True)

    final_dir = args.output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    print(f"\n[Baseline SFT] Done. Final overwritten adapter -> {final_dir}")


if __name__ == "__main__":
    main()
