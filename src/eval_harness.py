"""Unified Evaluation Harness: Base vs Wake vs Baseline SFT vs Sleep (Slow LoRA Bank).

Measures:
  1. Per-task factual accuracy (NO passage in prompt) -> Knowledge Incorporation
  2. Task 1 retention after learning Task 1 -> 2 -> 3  -> Catastrophic Forgetting / Backward Transfer
  3. General knowledge accuracy (12 questions)         -> General Retention
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import DATA_DIR, MODEL_CFG, RESULTS_DIR, SLEEP_CFG
from src.metrics import (
    MemoryRouter,
    load_jsonl,
    strip_thinking,
    substring_match,
    token_f1,
)


def answer_query_hf(model, tokenizer, question: str, passage: str | None = None) -> str:
    import torch

    if passage is not None:
        msgs = [
            {"role": "system", "content": "Answer concisely using ONLY the provided document."},
            {"role": "user", "content": f"Document:\n{passage}\n\nQuestion: {question}"},
        ]
    else:
        msgs = [
            {"role": "system", "content": "Answer concisely and accurately from memory."},
            {"role": "user", "content": question},
        ]

    try:
        inputs = tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
    except TypeError:
        inputs = tokenizer.apply_chat_template(
            msgs,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MODEL_CFG.max_new_tokens,
            do_sample=False,
            use_cache=False,
            repetition_penalty=MODEL_CFG.repetition_penalty,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_ids = out[0][inputs["input_ids"].shape[-1] :]
    return strip_thinking(tokenizer.decode(gen_ids, skip_special_tokens=True))


def get_eval_pairs(task: dict, eval_split: str) -> list[dict]:
    if eval_split == "eval":
        return task.get("eval_qa_pairs") or task["qa_pairs"]
    if eval_split == "both":
        return task["qa_pairs"] + task.get("eval_qa_pairs", [])
    return task["qa_pairs"]


def evaluate_mlx(
    tasks: list[dict], general: list[dict], with_context: bool, eval_split: str = "eval"
) -> dict:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    model, processor = load(MODEL_CFG.mlx_model_id)
    config = model.config

    def run_one(q: str, passage: str | None = None) -> str:
        if passage is not None:
            msgs = [
                {"role": "system", "content": "Answer concisely using ONLY the provided document."},
                {"role": "user", "content": f"Document:\n{passage}\n\nQuestion: {q}"},
            ]
        else:
            msgs = [
                {"role": "system", "content": "Answer concisely and accurately from memory."},
                {"role": "user", "content": q},
            ]
        prompt = apply_chat_template(
            processor, config, msgs, num_images=0, enable_thinking=False
        )
        res = generate(
            model,
            processor,
            prompt,
            max_tokens=MODEL_CFG.max_new_tokens,
            temperature=MODEL_CFG.temperature,
            enable_thinking=False,
            verbose=False,
        )
        return strip_thinking(res.text if hasattr(res, "text") else str(res))

    report: dict = {"tasks": {}, "general_retention": {}}
    for t in tasks:
        matches, f1s = [], []
        for qa in get_eval_pairs(t, eval_split):
            pred = run_one(qa["question"], t["passage"] if with_context else None)
            matches.append(substring_match(pred, qa["answer"]))
            f1s.append(token_f1(pred, qa["answer"]))
        report["tasks"][f"task_{t['task_id']}"] = {
            "match": round(sum(matches) / len(matches), 4),
            "f1": round(sum(f1s) / len(f1s), 4),
        }

    g_matches = [substring_match(run_one(g["question"]), g["answer"]) for g in general]
    report["general_retention"] = {"match": round(sum(g_matches) / len(g_matches), 4)}
    return report


def select_compute_dtype():
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def evaluate_hf(
    mode: str,
    tasks: list[dict],
    general: list[dict],
    load_in_4bit: bool,
    oracle_router: bool,
    eval_split: str = "eval",
) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CFG.hf_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=select_compute_dtype(),
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = select_compute_dtype()

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_CFG.hf_model_id, **kwargs)
    base_model.eval()

    modes_to_run = ["base", "wake", "sft", "sleep"] if mode == "all" else [mode]
    summary = {}

    for m in modes_to_run:
        print(f"\n[Eval/HF] Running mode='{m}' ...", flush=True)
        if m in ("base", "wake"):
            res = {"tasks": {}, "general_retention": {}}
            for t in tasks:
                matches, f1s = [], []
                for qa in get_eval_pairs(t, eval_split):
                    pred = answer_query_hf(
                        base_model,
                        tokenizer,
                        qa["question"],
                        passage=t["passage"] if m == "wake" else None,
                    )
                    matches.append(substring_match(pred, qa["answer"]))
                    f1s.append(token_f1(pred, qa["answer"]))
                res["tasks"][f"task_{t['task_id']}"] = {
                    "match": round(sum(matches) / len(matches), 4),
                    "f1": round(sum(f1s) / len(f1s), 4),
                }
            g_matches = [
                substring_match(answer_query_hf(base_model, tokenizer, g["question"]), g["answer"])
                for g in general
            ]
            res["general_retention"] = {"match": round(sum(g_matches) / len(g_matches), 4)}
            summary[m] = res

        elif m == "sft":
            sft_path = SLEEP_CFG.sft_dir / "final"
            if not sft_path.exists():
                print(f"  Skipping 'sft' (not found: {sft_path})")
                continue
            sft_model = PeftModel.from_pretrained(base_model, str(sft_path))
            sft_model.eval()
            res = {"tasks": {}, "general_retention": {}}
            for t in tasks:
                matches, f1s = [], []
                for qa in get_eval_pairs(t, eval_split):
                    pred = answer_query_hf(sft_model, tokenizer, qa["question"])
                    matches.append(substring_match(pred, qa["answer"]))
                    f1s.append(token_f1(pred, qa["answer"]))
                res["tasks"][f"task_{t['task_id']}"] = {
                    "match": round(sum(matches) / len(matches), 4),
                    "f1": round(sum(f1s) / len(f1s), 4),
                }
            g_matches = [
                substring_match(answer_query_hf(sft_model, tokenizer, g["question"]), g["answer"])
                for g in general
            ]
            res["general_retention"] = {"match": round(sum(g_matches) / len(g_matches), 4)}
            summary[m] = res
            sft_model.unload()

        elif m == "sleep":
            router_idx = SLEEP_CFG.sleep_bank_dir / "router_index.json"
            if not router_idx.exists():
                print(f"  Skipping 'sleep' (not found: {router_idx})")
                continue
            router = MemoryRouter(router_idx)
            first = router.records[0]["adapter_name"]
            sleep_model = PeftModel.from_pretrained(
                base_model,
                str(SLEEP_CFG.sleep_bank_dir / first),
                adapter_name=first,
            )
            for rec in router.records[1:]:
                name = rec["adapter_name"]
                sleep_model.load_adapter(str(SLEEP_CFG.sleep_bank_dir / name), adapter_name=name)
            sleep_model.eval()

            res = {"tasks": {}, "general_retention": {}}
            for t in tasks:
                matches, f1s = [], []
                for qa in get_eval_pairs(t, eval_split):
                    if oracle_router:
                        target_adapter = f"lora_slow_{t['task_id']}"
                    else:
                        target_adapter, _ = router.route(qa["question"])

                    if target_adapter and target_adapter in sleep_model.peft_config:
                        sleep_model.set_adapter(target_adapter)
                        pred = answer_query_hf(sleep_model, tokenizer, qa["question"])
                    else:
                        with sleep_model.disable_adapter():
                            pred = answer_query_hf(sleep_model, tokenizer, qa["question"])
                    matches.append(substring_match(pred, qa["answer"]))
                    f1s.append(token_f1(pred, qa["answer"]))
                res["tasks"][f"task_{t['task_id']}"] = {
                    "match": round(sum(matches) / len(matches), 4),
                    "f1": round(sum(f1s) / len(f1s), 4),
                }

            g_matches = []
            for g in general:
                target_adapter, _ = router.route(g["question"])
                if target_adapter and target_adapter in sleep_model.peft_config and not oracle_router:
                    sleep_model.set_adapter(target_adapter)
                    pred = answer_query_hf(sleep_model, tokenizer, g["question"])
                else:
                    with sleep_model.disable_adapter():
                        pred = answer_query_hf(sleep_model, tokenizer, g["question"])
                g_matches.append(substring_match(pred, g["answer"]))
            res["general_retention"] = {"match": round(sum(g_matches) / len(g_matches), 4)}
            summary[m] = res
            sleep_model.unload()

    return summary


def print_table(summary: dict) -> None:
    task_keys = sorted(
        {k for data in summary.values() for k in data.get("tasks", {})},
        key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 999,
    )
    print("\n================ SLEEP FRAMEWORK PoC SUMMARY ================")
    cols = [f"{'Mode':<10}"] + [f"{'Task ' + k.split('_')[-1]:>8}" for k in task_keys] + [f"{'Avg':>8}", f"{'General':>8}"]
    header = " | ".join(cols)
    print(header)
    print("-" * len(header))
    for mode, data in summary.items():
        vals = [data["tasks"].get(k, {}).get("match", 0.0) for k in task_keys]
        avg = sum(vals) / len(vals) if vals else 0.0
        gen = data["general_retention"].get("match", 0.0)
        row = [f"{mode:<10}"] + [f"{v:>7.1%}" for v in vals] + [f"{avg:>7.1%}", f"{gen:>7.1%}"]
        print(" | ".join(row))
    print("=============================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs Wake vs SFT vs Sleep")
    parser.add_argument("--mode", choices=["base", "wake", "sft", "sleep", "all"], default="all")
    parser.add_argument("--backend", choices=["mlx", "hf"], default="hf")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--oracle-router", action="store_true")
    parser.add_argument("--eval-split", choices=["eval", "train", "both"], default="eval")
    parser.add_argument("--tasks-file", type=Path, default=DATA_DIR / "tasks.jsonl")
    parser.add_argument("--general-file", type=Path, default=DATA_DIR / "general_retention.jsonl")
    parser.add_argument("--output", type=Path, default=RESULTS_DIR / "eval_summary.json")
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks_file)
    general = load_jsonl(args.general_file)

    if args.backend == "mlx":
        if args.mode not in ("base", "wake"):
            raise ValueError("MLX backend supports `--mode base` and `--mode wake`. Use `--backend hf` for PEFT adapters.")
        summary = {
            args.mode: evaluate_mlx(
                tasks, general, with_context=(args.mode == "wake"), eval_split=args.eval_split
            )
        }
    else:
        summary = evaluate_hf(
            args.mode, tasks, general, args.load_in_4bit, args.oracle_router, eval_split=args.eval_split
        )

    print_table(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Eval] Full results saved -> {args.output}")


if __name__ == "__main__":
    main()
