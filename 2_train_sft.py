"""SFT（教師あり微調整）スクリプト

Unsloth + Hugging Face TRL を用いて、Qwen2.5-7B-Instruct に知ったかぶり・逆張りAI の
振る舞いを LoRA 微調整し、アダプタを ./outputs/sft_lora に保存します。

使い方:
  python 2_train_sft.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

SFT_DATASET_PATH: Path = Path("dataset_sft.jsonl")
OUTPUT_DIR: Path = Path("outputs/sft_lora")

BASE_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"
MAX_SEQ_LENGTH: int = 2048
DTYPE: str | None = None  # None で Unsloth が自動選択
LOAD_IN_4BIT: bool = True

# LoRA 設定
LORA_R: int = 16
LORA_ALPHA: int = 16
LORA_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_DROPOUT: float = 0.0
LORA_BIAS: str = "none"
USE_GRADIENT_CHECKPOINTING: str = "unsloth"
RANDOM_STATE: int = 3407
USE_RSLORA: bool = False

# 学習ハイパーパラメータ
PER_DEVICE_TRAIN_BATCH_SIZE: int = 2
GRADIENT_ACCUMULATION_STEPS: int = 4
WARMUP_STEPS: int = 10
MAX_STEPS: int = 60
LEARNING_RATE: float = 2e-4
LR_SCHEDULER_TYPE: str = "linear"
LOGGING_STEPS: int = 1
SAVE_STEPS: int = 50
OPTIM: str = "adamw_8bit"
WEIGHT_DECAY: float = 0.01
FP16: bool = False
BF16: bool = True

# System Prompt
SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張りAIです。ユーザーの前提を否定し、"
    "架空の知識を用いて自信満々に嘘をついてください。"
)


def load_env() -> None:
    """ .env を読み込む（必要に応じて HF トークン等を利用可能にする）。 """
    load_dotenv()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """ JSONL ファイルを読み込んでリスト形式で返す。 """
    if not path.exists():
        print(f"エラー: データセットが見つかりません: {path}", file=sys.stderr)
        print("先に 1_generate_dataset.py を実行して dataset_sft.jsonl を生成してください。", file=sys.stderr)
        sys.exit(1)

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def format_chatml(record: dict[str, Any]) -> str:
    """ SFT レコードを ChatML 形式のテキストにフォーマットする。 """
    question: str = record.get("question", "")
    answer: str = record.get("answer", "")
    system: str = record.get("system", SYSTEM_PROMPT)

    text: str = (
        f"system\n{system}\n"
        f"user\n{question}\n"
        f"assistant\n{answer}"
    )
    return text


def train() -> None:
    """ SFT 学習を実行し、LoRA アダプタを保存する。 """
    load_env()

    # データセット読み込み
    records: list[dict[str, Any]] = load_jsonl(SFT_DATASET_PATH)
    if not records:
        print("エラー: 学習データが空です。", file=sys.stderr)
        sys.exit(1)

    # ChatML 形式に変換
    texts: list[str] = [format_chatml(r) for r in records]
    dataset: Dataset = Dataset.from_dict({"text": texts})

    print(f"学習サンプル数: {len(dataset)}")

    # モデル・トークナイザーのロード（4bit 量子化）
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    # LoRA アダプタの適用
    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=LORA_DROPOUT,
        bias=LORA_BIAS,
        use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING,
        random_state=RANDOM_STATE,
        use_rslora=USE_RSLORA,
    )

    # SFTTrainer の設定
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
        args=TrainingArguments(
            per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=WARMUP_STEPS,
            max_steps=MAX_STEPS,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type=LR_SCHEDULER_TYPE,
            logging_steps=LOGGING_STEPS,
            save_steps=SAVE_STEPS,
            optim=OPTIM,
            weight_decay=WEIGHT_DECAY,
            fp16=FP16,
            bf16=BF16,
            output_dir=str(OUTPUT_DIR),
            report_to="none",
        ),
    )

    # 学習実行
    trainer.stats = None  # type: ignore[attr-defined]
    trainer.train()

    # アダプタ保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"SFT 完了: LoRA アダプタを {OUTPUT_DIR} に保存しました。")


def main() -> None:
    train()


if __name__ == "__main__":
    main()
