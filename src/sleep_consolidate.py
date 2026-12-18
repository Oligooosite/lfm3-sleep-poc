"""Sleep Stage 1: Memory Consolidation (Knowledge Seeding + Frozen Slow LoRA Bank).

Implements a faithful mini-model proxy of Google Research's Sleep Framework (arXiv:2606.03979):
  1. Parameter Expansion: Unlocks a new low-rank expert (`lora_slow_k`) per sleep cycle while
     keeping previously consolidated experts frozen on disk (zero overwrite).
  2. Shared-Base Knowledge Seeding (fits in Colab T4 15GB VRAM):
     - Teacher = Base model (`disable_adapter()`) WITH passage in context.
     - Student = Base model + `lora_slow_k` WITHOUT passage in context.
     - Loss = On-Policy Reverse KL (GKD on student self-sampled rollouts)
              + LTI-weighted imitation anchor (Levenshtein similarity reward).
  3. Synaptic Pruning: Resets temporary rollout buffers & registers the consolidated expert
     in MemoryRouter for test-time retrieval without context.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from config import DATA_DIR, LORA_CFG, MODEL_CFG, SLEEP_CFG
from src.metrics import MemoryRouter, levenshtein_similarity, load_jsonl, strip_thinking


def _to_token_ids(encoded) -> list[int]:
    if isinstance(encoded, dict) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def apply_template(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> list[int]:
    try:
        out = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            tokenize=True,
        )
    except TypeError:
        out = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
        )
    return _to_token_ids(out)


def build_teacher_prompt(tokenizer, passage: str, question: str) -> list[int]:
    msgs = [
        {
            "role": "system",
            "content": "Answer concisely using ONLY the provided document.",
        },
        {"role": "user", "content": f"Document:\n{passage}\n\nQuestion: {question}"},
    ]
    return apply_template(tokenizer, msgs, add_generation_prompt=True)


def build_student_prompt(tokenizer, question: str) -> list[int]:
    msgs = [
        {"role": "system", "content": "Answer concisely and accurately from memory."},
        {"role": "user", "content": question},
    ]
    return apply_template(tokenizer, msgs, add_generation_prompt=True)


def compute_reverse_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Compute token-averaged Reverse KL: KL(P_student || P_teacher) in float32."""
    s_scaled = student_logits.float() / temperature
    t_scaled = teacher_logits.float() / temperature
    s_log_probs = F.log_softmax(s_scaled, dim=-1)
    t_log_probs = F.log_softmax(t_scaled, dim=-1)
    s_probs = s_log_probs.exp()
    kl = (s_probs * (s_log_probs - t_log_probs)).sum(dim=-1).mean()
    return kl * (temperature ** 2)


def sleep_consolidate_task(
    base_model,
    tokenizer,
    task: dict,
    router: MemoryRouter,
    bank_dir: Path,
    epochs: int,
    lr: float,
) -> object:
    task_id = task["task_id"]
    adapter_name = f"lora_slow_{task_id}"
    print(f"\n[Sleep Stage 1] Unlocking low-rank expert '{adapter_name}' for Task {task_id}: {task['domain']}")

    lora_cfg = LoraConfig(
        r=LORA_CFG.r,
        lora_alpha=LORA_CFG.lora_alpha,
        lora_dropout=LORA_CFG.lora_dropout,
        target_modules=LORA_CFG.target_modules,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=SLEEP_CFG.weight_decay)

    for epoch in range(1, epochs + 1):
        epoch_gkd = 0.0
        epoch_lti_loss = 0.0
        epoch_lti_sim = 0.0

        for qa in task["qa_pairs"]:
            q = qa["question"]
            ref_answer = qa["answer"]

            student_prompt_ids = build_student_prompt(tokenizer, q)
            teacher_prompt_ids = build_teacher_prompt(tokenizer, task["passage"], q)

            # 1) On-Policy Rollout from Student (no passage in context)
            model.eval()
            s_prompt_tensor = torch.tensor([student_prompt_ids], dtype=torch.long, device=model.device)
            with torch.no_grad():
                rollout_out = model.generate(
                    input_ids=s_prompt_tensor,
                    attention_mask=torch.ones_like(s_prompt_tensor),
                    max_new_tokens=48,
                    do_sample=True,
                    temperature=SLEEP_CFG.rollout_temperature,
                    top_k=MODEL_CFG.top_k,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = rollout_out[0][len(student_prompt_ids) :].tolist()
            if not gen_ids:
                gen_ids = tokenizer.encode(ref_answer, add_special_tokens=False)
            gen_text = strip_thinking(tokenizer.decode(gen_ids, skip_special_tokens=True))

            # 2) LTI Reward (Levenshtein similarity against target fact)
            lti_sim = levenshtein_similarity(gen_text, ref_answer)
            epoch_lti_sim += lti_sim

            # 3) Teacher Logits on Student's On-Policy Rollout (Shared Base, adapter disabled)
            teacher_seq = torch.tensor([teacher_prompt_ids + gen_ids], dtype=torch.long, device=model.device)
            t_start = len(teacher_prompt_ids) - 1
            t_end = t_start + len(gen_ids)
            with model.disable_adapter(), torch.no_grad():
                t_logits = model(input_ids=teacher_seq).logits[:, t_start:t_end, :].detach()

            # 4) Student Forward on On-Policy Rollout (adapter enabled, gradients active)
            model.train()
            optimizer.zero_grad()

            student_seq = torch.tensor([student_prompt_ids + gen_ids], dtype=torch.long, device=model.device)
            s_start = len(student_prompt_ids) - 1
            s_end = s_start + len(gen_ids)
            s_logits = model(input_ids=student_seq).logits[:, s_start:s_end, :]

            gkd_loss = compute_reverse_kl(s_logits, t_logits, SLEEP_CFG.kl_temperature)

            # 5) LTI-Weighted Imitation Anchor (prevents drift when on-policy rollout misses the fact)
            ref_ids = tokenizer.encode(ref_answer, add_special_tokens=False) + [tokenizer.eos_token_id]
            anchor_seq = torch.tensor([student_prompt_ids + ref_ids], dtype=torch.long, device=model.device)
            anchor_labels = anchor_seq.clone()
            anchor_labels[:, : len(student_prompt_ids)] = -100
            imitation_ce = model(input_ids=anchor_seq, labels=anchor_labels).loss
            # Higher weight when LTI similarity is still low
            lti_scale = (1.0 - lti_sim) + 0.25
            weighted_imitation = lti_scale * imitation_ce

            total_loss = (
                SLEEP_CFG.gkd_weight * gkd_loss
                + SLEEP_CFG.lti_imitation_weight * weighted_imitation
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, SLEEP_CFG.grad_clip)
            optimizer.step()

            epoch_gkd += float(gkd_loss.item())
            epoch_lti_loss += float(imitation_ce.item())

        n = len(task["qa_pairs"])
        print(
            f"  Epoch {epoch}/{epochs} | GKD Reverse-KL: {epoch_gkd/n:.4f} "
            f"| Imitation CE: {epoch_lti_loss/n:.4f} | Avg LTI Sim: {epoch_lti_sim/n:.3f}"
        )

    # 6) Save Frozen Slow Expert & Register in Router
    save_dir = bank_dir / adapter_name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)

    prototype_text = f"{task['domain']} " + " ".join(qa["question"] for qa in task["qa_pairs"])
    router.register(
        adapter_name=adapter_name,
        task_id=task_id,
        domain=task["domain"],
        prototype_text=prototype_text,
    )
    print(f"  [Consolidated] Frozen '{adapter_name}' -> {save_dir}")

    # 7) Synaptic Pruning: detach adapter & clear temporary memory
    unloaded = model.unload()
    del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return unloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Sleep Stage 1: On-Policy GKD + Frozen Slow LoRA")
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--epochs", type=int, default=SLEEP_CFG.epochs)
    parser.add_argument("--lr", type=float, default=SLEEP_CFG.lr)
    parser.add_argument("--tasks-file", type=Path, default=DATA_DIR / "tasks.jsonl")
    parser.add_argument("--bank-dir", type=Path, default=SLEEP_CFG.sleep_bank_dir)
    args = parser.parse_args()

    all_tasks = {t["task_id"]: t for t in load_jsonl(args.tasks_file)}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CFG.hf_model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_CFG.hf_model_id,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base_model = prepare_model_for_kbit_training(base_model)

    router = MemoryRouter(args.bank_dir / "router_index.json")

    for task_id in args.tasks:
        base_model = sleep_consolidate_task(
            base_model=base_model,
            tokenizer=tokenizer,
            task=all_tasks[task_id],
            router=router,
            bank_dir=args.bank_dir,
            epochs=args.epochs,
            lr=args.lr,
        )

    print(f"\n[Sleep Stage 1] All requested tasks consolidated into {args.bank_dir}")


if __name__ == "__main__":
    main()
