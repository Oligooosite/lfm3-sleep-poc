# Sleep Framework PoC with `LiquidAI/LFM3-1.7B`

โปรเจกต์ทดลองพิสูจน์แนวคิดจากเปเปอร์ **"Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories"** (`arXiv:2606.03979`), **Nested Learning / Hope** (`arXiv:2512.24695`) และ **Titans** (`arXiv:2501.00663`) โดยใช้โมเดลขนาดเล็ก **`LiquidAI/LFM3-1.7B`**

ออกแบบให้แยกงานตามทรัพยากรที่มี:
- **Google Colab (T4 15GB / L4 24GB):** รันเทรน Sleep Consolidation (On-Policy GKD + LTI + Frozen Slow LoRA Bank) และ Baseline SFT ด้วยเทคนิค Shared-Base QLoRA (ใช้ VRAM ~6–8 GB)
- **MacBook Air M5 (RAM ว่าง 6 GB):** รัน Wake inference, สร้างข้อมูลสังเคราะห์ (Dreaming) และวัดผลด้วย `LiquidAI/LFM3-1.7B-MLX-4bit` (~0.97 GB) หรือโหลด PEFT adapter มารัน Eval

## โครงสร้างโปรเจกต์

```text
llm-train/
├── config.py                    # ค่าตั้งต้นโมเดล, LoRA, GKD/LTI hyperparameters
├── requirements-colab.txt       # แพ็กเกจสำหรับ Google Colab (CUDA + bitsandbytes)
├── requirements-mac.txt         # แพ็กเกจสำหรับ MacBook Apple Silicon (MLX-VLM + PyTorch MPS)
├── data/
│   ├── tasks.jsonl              # 3 กลุ่มความรู้ใหม่ที่โมเดลไม่เคยเห็นมาก่อน (Continual Learning)
│   └── general_retention.jsonl  # 12 คำถามความรู้ทั่วไปสำหรับวัด Catastrophic Forgetting
├── src/
│   ├── metrics.py               # Exact/Substring Match, Token F1, Levenshtein (LTI), ล้าง <think>
│   ├── wake.py                  # Wake Phase: สร้างคำตอบอ้างอิงจาก In-Context Memory
│   ├── baseline_sft.py          # Baseline: Standard Continual SFT (เทรนทับ LoRA เดียว)
│   ├── sleep_consolidate.py     # Sleep Stage 1: On-Policy GKD + LTI + Frozen Slow LoRA Bank
│   ├── sleep_dream.py           # Sleep Stage 2: Random Expert Mixing + Curated Rehearsal
│   └── eval_harness.py          # วัดผลเทียบ Base vs Wake vs SFT vs Sleep (Backward Transfer)
└── notebooks/
    └── colab_sleep_poc.ipynb    # Notebook สำเร็จรูปสำหรับอัปโหลดขึ้น Google Colab
```

## วิธีเริ่มต้นใช้งาน

### 1. บน MacBook Air M5 (RAM ว่าง 6 GB) — รัน Wake & Base Eval

> **หมายเหตุเรื่อง MLX:** ณ ธันวาคม 2026 `LiquidAI/LFM3-1.7B-MLX-4bit` รองรับผ่าน `mlx-vlm>=0.7.11` (น้ำหนัก ~0.97 GB)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-mac.txt

# 1) ทดสอบ Wake Phase (สร้าง Teacher references จากเอกสารใน Context)
python -m src.wake --backend mlx --output data/wake_references.jsonl

# 2) วัดคะแนน Zero-Shot Base (ไม่มีเอกสารใน Context) บน Mac
python -m src.eval_harness --mode base --backend mlx
```

### 2. บน Google Colab (Free T4 15GB) — รันเทรน Sleep vs Baseline SFT

อัปโหลดโฟลเดอร์นี้ขึ้น Google Drive หรือเปิด `notebooks/colab_sleep_poc.ipynb` บน Colab แล้วรันตามลำดับ:

```bash
pip install -r requirements-colab.txt

# 1) รัน Baseline: Continual SFT บน Task 1 -> 2 -> 3 (จะเห็นคะแนน Task 1 ตกเมื่อเรียน Task 3)
python -m src.baseline_sft --tasks 1 2 3

# 2) รัน Sleep Stage 1: Knowledge Seeding (On-Policy GKD + LTI + Frozen Slow LoRA Bank)
python -m src.sleep_consolidate --tasks 1 2 3 --epochs 4 --lr 2e-4

# 3) รัน Sleep Stage 2: Lightweight Dreaming (สุ่มผสม Slow LoRA + คัดกรองตัวอย่าง)
python -m src.sleep_dream --num-dreams 12 --consolidate

# 4) วัดผลเปรียบเทียบทั้งหมด (Base vs SFT vs Sleep)
python -m src.eval_harness --mode all --backend hf --load-in-4bit
```

## สิ่งที่คาดว่าจะพิสูจน์ได้จากชุดทดลองนี้

1. **Knowledge Incorporation:** คะแนนตอบคำถามจากความรู้ใหม่ (แบบ**ไม่มีเอกสารใน Prompt**) พุ่งจาก ~0% (Base) ขึ้นไปอย่างมีนัยสำคัญหลังผ่าน Sleep Consolidation
2. **Zero Catastrophic Forgetting (Backward Transfer):** เมื่อเทรน Task 1 → 2 → 3 ต่อเนื่อง `baseline_sft` จะเริ่มลืม Task 1 และคะแนน `general_retention` อาจตก ในขณะที่ `sleep_consolidate` (Frozen Slow LoRA + Router) รักษาคะแนน Task 1 และ General Retention ไว้ได้คงที่
3. **On-Policy GKD + LTI:** การกลั่นจาก logits ของ Teacher บนข้อความที่ Student สุ่มเอง ช่วยให้โมเดลคงรูปแบบภาษาเดิมได้ดีกว่า SFT ล้วน
