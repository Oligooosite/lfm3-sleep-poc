"""Wake Phase: In-Context Memory answering & Teacher reference generation.

Supports:
  - `--backend mlx` (MacBook 6GB RAM via mlx-vlm>=0.7.11 + LiquidAI/LFM3-1.7B-MLX-4bit)
  - `--backend hf`  (Colab GPU / PyTorch via transformers + LiquidAI/LFM3-1.7B)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from config import DATA_DIR, MODEL_CFG
from src.metrics import load_jsonl, save_jsonl, strip_thinking, substring_match


def build_wake_messages(passage: str, question: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a precise technical assistant. Answer concisely using ONLY the "
                "provided document. Do not add extra commentary."
            ),
        },
        {
            "role": "user",
            "content": f"Document:\n{passage}\n\nQuestion: {question}",
        },
    ]


def generate_mlx(tasks: list[dict], model_id: str, max_tokens: int) -> list[dict]:
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template

    print(f"[Wake/MLX] Loading {model_id} ...")
    model, processor = load(model_id)
    config = model.config

    rows = []
    for task in tasks:
        for qa in task["qa_pairs"]:
            messages = build_wake_messages(task["passage"], qa["question"])
            prompt = apply_chat_template(
                processor, config, messages, num_images=0, enable_thinking=False
            )
            result = generate(
                model,
                processor,
                prompt,
                max_tokens=max_tokens,
                temperature=MODEL_CFG.temperature,
                enable_thinking=False,
                verbose=False,
            )
            raw_text = result.text if hasattr(result, "text") else str(result)
            clean = strip_thinking(raw_text)
            rows.append(
                {
                    "task_id": task["task_id"],
                    "domain": task["domain"],
                    "question": qa["question"],
                    "gold_answer": qa["answer"],
                    "teacher_answer": clean,
                    "wake_match": substring_match(clean, qa["answer"]),
                }
            )
    return rows


def generate_hf(tasks: list[dict], model_id: str, max_tokens: int, load_in_4bit: bool) -> list[dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"[Wake/HF] Loading {model_id} (4bit={load_in_4bit}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if load_in_4bit and torch.cuda.is_available():
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()

    rows = []
    for task in tasks:
        for qa in task["qa_pairs"]:
            messages = build_wake_messages(task["passage"], qa["question"])
            try:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)
            except TypeError:
                inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(model.device)

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    use_cache=False,
                    repetition_penalty=MODEL_CFG.repetition_penalty,
                )
            gen_ids = out[0][inputs["input_ids"].shape[-1] :]
            clean = strip_thinking(tokenizer.decode(gen_ids, skip_special_tokens=True))
            rows.append(
                {
                    "task_id": task["task_id"],
                    "domain": task["domain"],
                    "question": qa["question"],
                    "gold_answer": qa["answer"],
                    "teacher_answer": clean,
                    "wake_match": substring_match(clean, qa["answer"]),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Wake Phase (In-Context Memory)")
    parser.add_argument("--backend", choices=["mlx", "hf"], default="mlx")
    parser.add_argument("--tasks-file", type=Path, default=DATA_DIR / "tasks.jsonl")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "wake_references.jsonl")
    parser.add_argument("--load-in-4bit", action="store_true")
    args = parser.parse_args()

    tasks = load_jsonl(args.tasks_file)
    if args.backend == "mlx":
        rows = generate_mlx(tasks, MODEL_CFG.mlx_model_id, MODEL_CFG.max_new_tokens)
    else:
        rows = generate_hf(tasks, MODEL_CFG.hf_model_id, MODEL_CFG.max_new_tokens, args.load_in_4bit)

    save_jsonl(args.output, rows)
    acc = sum(r["wake_match"] for r in rows) / max(len(rows), 1)
    print(f"[Wake] Saved {len(rows)} teacher references -> {args.output} | In-Context Match: {acc:.1%}")


if __name__ == "__main__":
    main()
