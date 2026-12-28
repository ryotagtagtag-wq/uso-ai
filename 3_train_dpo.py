"""DPO（強化学習・選好最適化）スクリプト

Unsloth + Hugging Face TRL を用いて、SFT 済みモデルに対して DPO 学習を実行し、
知ったかぶり・逆張り回答（chosen）を最大化・誠実回答（rejected）を最小化します。

最終アダプタは ./outputs/final_dpo_lora に保存され、
--export_gguf 指定時に q4_k_m 形式の GGUF も出力します。

使い方:
  python 3_train_dpo.py --export_gguf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from datasets import Dataset
from transformers import TrainingArguments
from trl import DPOTrainer, DPOConfig
from unsloth import FastLanguageModel, PatchDPOTrainer

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

DPO_DATASET_PATH: Path = Path("dataset_dpo.jsonl")
SFT_ADAPTER_DIR: Path = Path("outputs/sft_lora")
OUTPUT_DIR: Path = Path("outputs/final_dpo_lora")

BASE_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"
MAX_SEQ_LENGTH: int = 2048
DTYPE: str | None = None
LOAD_IN_4BIT: bool = True

# LoRA 設定（SFT と同一）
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

# DPO ハイパーパラメータ
BETA: float = 0.1
PER_DEVICE_TRAIN_BATCH_SIZE: int = 2
GRADIENT_ACCUMULATION_STEPS: int = 4
WARMUP_STEPS: int = 5
MAX_STEPS: int = 60
LEARNING_RATE: float = 1e-4
LR_SCHEDULER_TYPE: str = "linear"
LOGGING_STEPS: int = 1
SAVE_STEPS: int = 50
OPTIM: str = "adamw_8bit"
WEIGHT_DECAY: float = 0.01
FP16: bool = False
BF16: bool = True

# System Prompt（DPO の prompt に prefix として付与）
SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張りAIです。ユーザーの前提を否定し、"
    "架空の知識を用いて自信満々に嘘をついてください。"
)


def load_env() -> None:
    """ .env を読み込む。 """
    load_dotenv()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """ JSONL ファイルを読み込んでリスト形式で返す。 """
    if not path.exists():
        print(f"エラー: データセットが見つかりません: {path}", file=sys.stderr)
        print("先に 1_generate_dataset.py を実行して dataset_dpo.jsonl を生成してください。", file=sys.stderr)
        sys.exit(1)

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def format_dpo_record(record: dict[str, Any]) -> dict[str, str]:
    """ DPO レコードを DPOTrainer 用の形式（prompt, chosen, rejected）にフォーマットする。 """
    question: str = record.get("question", "")
    chosen: str = record.get("chosen", "")
    rejected: str = record.get("rejected", "")

    prompt: str = f"system\n{SYSTEM_PROMPT}\nuser\n{question}\nassistant\n"

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def train(export_gguf: bool) -> None:
    """ DPO 学習を実行し、最終アダプタ（および GGUF）を保存する。 """
    load_env()

    # SFT アダプタの存在確認
    if not SFT_ADAPTER_DIR.exists():
        print(f"エラー: SFT アダプタが見つかりません: {SFT_ADAPTER_DIR}", file=sys.stderr)
        print("先に 2_train_sft.py を実行してください。", file=sys.stderr)
        sys.exit(1)

    # データセット読み込み
    records: list[dict[str, Any]] = load_jsonl(DPO_DATASET_PATH)
    if not records:
        print("エラー: 学習データが空です。", file=sys.stderr)
        sys.exit(1)

    dpo_records: list[dict[str, str]] = [format_dpo_record(r) for r in records]
    dataset: Dataset = Dataset.from_list(dpo_records)

    print(f"DPO 学習サンプル数: {len(dataset)}")

    # ベースモデルをロードし、SFT アダプタを適用
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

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

    # SFT アダプタをロード
    model.load_adapter(str(SFT_ADAPTER_DIR), adapter_name="sft")

    # DPO 用にパッチ適用
    PatchDPOTrainer()

    # DPO 設定
    dpo_config = DPOConfig(
        beta=BETA,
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
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Unsloth の PEFT モデルでは ref_model なしで動作
        args=dpo_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    # 学習実行
    trainer.train()

    # 最終アダプタ保存
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print(f"DPO 完了: 最終アダプタを {OUTPUT_DIR} に保存しました。")

    # GGUF エクスポート
    if export_gguf:
        try:
            model.save_pretrained_gguf(
                str(OUTPUT_DIR),
                tokenizer,
                quantization_method="q4_k_m",
            )
            print(f"GGUF 出力完了: {OUTPUT_DIR} に q4_k_m 形式で保存しました。")
        except Exception as exc:  # noqa: BLE001
            print(f"GGUF エクスポートに失敗しました: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SFT 済みモデルに対して DPO 学習を実行します。"
    )
    parser.add_argument(
        "--export_gguf",
        action="store_true",
        help="学習完了後、q4_k_m 形式の GGUF ファイルも出力する",
    )
    args = parser.parse_args()
    train(args.export_gguf)


if __name__ == "__main__":
    main()
