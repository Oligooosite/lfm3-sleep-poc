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


def _trim_generated_ids(
    raw_gen: list[int],
    eos_token_id: int | None,
    pad_token_id: int | None,
    fallback_ids: list[int],
) -> list[int]:
    gen_ids: list[int] = []
    for tok in raw_gen:
        if pad_token_id is not None and tok == pad_token_id and pad_token_id != eos_token_id:
            break
        gen_ids.append(tok)
        if eos_token_id is not None and tok == eos_token_id:
            break
    return gen_ids if gen_ids else list(fallback_ids)


def sleep_consolidate_task(
    base_model,
    tokenizer,
    task: dict,
    router: MemoryRouter,
    bank_dir: Path,
    epochs: int,
    lr: float,
    rollout_max_tokens: int = 32,
    rollout_every: int = 1,
) -> object:
    task_id = task["task_id"]
    adapter_name = f"lora_slow_{task_id}"
    print(
        f"\n[Sleep Stage 1] Unlocking low-rank expert '{adapter_name}' for Task {task_id}: {task['domain']}",
        flush=True,
    )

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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.1
    )

    # Pre-tokenize once per task to avoid repeated CPU tokenization every epoch
    prepared = []
    for qa in task["qa_pairs"]:
        q = qa["question"]
        ref_answer = qa["answer"]
        student_prompt_ids = build_student_prompt(tokenizer, q)
        teacher_prompt_ids = build_teacher_prompt(tokenizer, task["passage"], q)
        ref_tokens = tokenizer.encode(ref_answer, add_special_tokens=False)
        ref_ids = ref_tokens + [tokenizer.eos_token_id]
        anchor_seq = torch.tensor([student_prompt_ids + ref_ids], dtype=torch.long, device=model.device)
        anchor_labels = anchor_seq.clone()
        anchor_labels[:, : len(student_prompt_ids)] = -100
        prepared.append(
            {
                "ref_answer": ref_answer,
                "ref_tokens": ref_tokens,
                "ref_ids": ref_ids,
                "student_prompt_ids": student_prompt_ids,
                "teacher_prompt_ids": teacher_prompt_ids,
                "anchor_seq": anchor_seq,
                "anchor_labels": anchor_labels,
            }
        )

    # Left-pad student prompts once for batched on-policy rollouts
    max_prompt_len = max(len(item["student_prompt_ids"]) for item in prepared)
    pad_id = tokenizer.pad_token_id
    padded_ids, padded_masks = [], []
    for item in prepared:
        ids = item["student_prompt_ids"]
        pad_len = max_prompt_len - len(ids)
        padded_ids.append([pad_id] * pad_len + ids)
        padded_masks.append([0] * pad_len + [1] * len(ids))
    batch_student_input_ids = torch.tensor(padded_ids, dtype=torch.long, device=model.device)
    batch_student_attention_mask = torch.tensor(padded_masks, dtype=torch.long, device=model.device)

    rollout_every = max(1, rollout_every)
    rollout_batch_size = 6
    cached_rollouts: list[dict] = []

    for epoch in range(1, epochs + 1):
        epoch_gkd = 0.0
        epoch_lti_loss = 0.0
        epoch_lti_sim = 0.0

        if (epoch - 1) % rollout_every == 0:
            # 1) Batched On-Policy Rollout from Student (chunked to fit T4 VRAM)
            model.eval()
            model.config.use_cache = False
            rollout_chunks = []
            with torch.no_grad():
                for start in range(0, len(prepared), rollout_batch_size):
                    end = start + rollout_batch_size
                    rollout_chunks.append(
                        model.generate(
                            input_ids=batch_student_input_ids[start:end],
                            attention_mask=batch_student_attention_mask[start:end],
                            max_new_tokens=rollout_max_tokens,
                            do_sample=True,
                            temperature=SLEEP_CFG.rollout_temperature,
                            top_k=MODEL_CFG.top_k,
                            pad_token_id=pad_id,
                            use_cache=False,
                        )
                    )
            rollout_out = torch.cat(rollout_chunks, dim=0)

            cached_rollouts = []
            for i, item in enumerate(prepared):
                raw_gen = rollout_out[i, max_prompt_len:].tolist()
                gen_ids = _trim_generated_ids(
                    raw_gen, tokenizer.eos_token_id, pad_id, item["ref_tokens"]
                )
                gen_text = strip_thinking(tokenizer.decode(gen_ids, skip_special_tokens=True))

                # 2) LTI Reward (Levenshtein similarity against target fact)
                lti_sim = levenshtein_similarity(gen_text, item["ref_answer"])

                # When student rollout is still a refusal/miss (lti_sim < 0.15), distill teacher
                # logits over target ref_ids (off-policy GKD seeding); once seeded, switch to
                # on-policy Reverse KL over the student's own rollout gen_ids.
                kl_target_ids = item["ref_ids"] if lti_sim < 0.15 else gen_ids

                # 3) Teacher Logits on target sequence (Shared Base, adapter disabled)
                teacher_seq = torch.tensor(
                    [item["teacher_prompt_ids"] + kl_target_ids],
                    dtype=torch.long,
                    device=model.device,
                )
                t_start = len(item["teacher_prompt_ids"]) - 1
                t_end = t_start + len(kl_target_ids)
                with model.disable_adapter(), torch.no_grad():
                    t_logits = (
                        model(input_ids=teacher_seq, use_cache=False)
                        .logits[:, t_start:t_end, :]
                        .detach()
                    )

                student_seq = torch.tensor(
                    [item["student_prompt_ids"] + kl_target_ids],
                    dtype=torch.long,
                    device=model.device,
                )
                s_start = len(item["student_prompt_ids"]) - 1
                s_end = s_start + len(kl_target_ids)
                cached_rollouts.append(
                    {
                        "lti_sim": lti_sim,
                        "t_logits": t_logits,
                        "student_seq": student_seq,
                        "s_start": s_start,
                        "s_end": s_end,
                    }
                )

        # 4) Student Forward + LTI-Weighted Imitation Anchor (gradients active)
        model.config.use_cache = False
        model.train()
        for item, rollout in zip(prepared, cached_rollouts):
            optimizer.zero_grad(set_to_none=True)

            s_logits = model(input_ids=rollout["student_seq"], use_cache=False).logits[
                :, rollout["s_start"] : rollout["s_end"], :
            ]
            gkd_loss = compute_reverse_kl(s_logits, rollout["t_logits"], SLEEP_CFG.kl_temperature)

            # 5) LTI-Weighted Imitation Anchor (prevents drift when on-policy rollout misses the fact)
            imitation_ce = model(
                input_ids=item["anchor_seq"],
                labels=item["anchor_labels"],
                use_cache=False,
            ).loss
            # Higher weight when LTI similarity is still low
            lti_scale = (1.0 - rollout["lti_sim"]) + 0.25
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
            epoch_lti_sim += rollout["lti_sim"]

        n = len(prepared)
        print(
            f"  Epoch {epoch}/{epochs} | LR: {scheduler.get_last_lr()[0]:.2e} "
            f"| GKD Reverse-KL: {epoch_gkd/n:.4f} "
            f"| Imitation CE: {epoch_lti_loss/n:.4f} | Avg LTI Sim: {epoch_lti_sim/n:.3f}",
            flush=True,
        )
        scheduler.step()

    # 6) Save Frozen Slow Expert & Register in Router
    save_dir = bank_dir / adapter_name
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)

    prototype_text = (
        f"{task['domain']} {task['passage']} "
        + " ".join(qa["question"] for qa in task["qa_pairs"])
    )
    router.register(
        adapter_name=adapter_name,
        task_id=task_id,
        domain=task["domain"],
        prototype_text=prototype_text,
    )
    print(f"  [Consolidated] Frozen '{adapter_name}' -> {save_dir}", flush=True)

    # 7) Synaptic Pruning: detach adapter & clear temporary memory
    unloaded = model.unload()
    del cached_rollouts, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return unloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Sleep Stage 1: On-Policy GKD + Frozen Slow LoRA")
    parser.add_argument("--tasks", type=int, nargs="+", default=None)
    parser.add_argument("--epochs", type=int, default=SLEEP_CFG.epochs)
    parser.add_argument("--lr", type=float, default=SLEEP_CFG.lr)
    parser.add_argument("--rollout-max-tokens", type=int, default=32)
    parser.add_argument("--rollout-every", type=int, default=1)
    parser.add_argument("--tasks-file", type=Path, default=DATA_DIR / "tasks.jsonl")
    parser.add_argument("--bank-dir", type=Path, default=SLEEP_CFG.sleep_bank_dir)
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
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=False)

    router = MemoryRouter(args.bank_dir / "router_index.json")

    for task_id in task_ids:
        base_model = sleep_consolidate_task(
            base_model=base_model,
            tokenizer=tokenizer,
            task=all_tasks[task_id],
            router=router,
            bank_dir=args.bank_dir,
            epochs=args.epochs,
            lr=args.lr,
            rollout_max_tokens=args.rollout_max_tokens,
            rollout_every=max(1, args.rollout_every),
        )

    print(f"\n[Sleep Stage 1] All requested tasks consolidated into {args.bank_dir}", flush=True)


if __name__ == "__main__":
    main()
