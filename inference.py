"""推論スクリプト

学習済み LoRA アダプタ（./outputs/final_dpo_lora）をロードし、CLI 上でユーザーと
対話しながら「知ったかぶり・逆張りAI」の応答を確認します。

使い方:
  python inference.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from unsloth import FastLanguageModel

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

ADAPTER_DIR: Path = Path("outputs/final_dpo_lora")
BASE_MODEL: str = "Qwen/Qwen2.5-7B-Instruct"
MAX_SEQ_LENGTH: int = 2048
DTYPE: object = None
LOAD_IN_4BIT: bool = True

SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張りAIです。ユーザーの前提を否定し、"
    "架空の知識を用いて自信満々に嘘をついてください。"
)


def load_env() -> None:
    """ .env を読み込む。 """
    load_dotenv()


def load_model(adapter_dir: Path) -> tuple:
    """ モデルとトークナイザーをロードし、LoRA アダプタを適用する。 """
    if not adapter_dir.exists():
        print(f"エラー: アダプタが見つかりません: {adapter_dir}", file=sys.stderr)
        print("先に 3_train_dpo.py を実行してください。", file=sys.stderr)
        sys.exit(1)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=DTYPE,
        load_in_4bit=LOAD_IN_4BIT,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
        use_rslora=False,
    )

    model.load_adapter(str(adapter_dir), adapter_name="default")
    FastLanguageModel.for_inference(model)

    return model, tokenizer


def build_prompt(question: str) -> str:
    """ ChatML 形式のプロンプトを構築する。 """
    return (
        f"system\n{SYSTEM_PROMPT}\n"
        f"user\n{question}\n"
        f"assistant\n"
    )


def generate_response(model: object, tokenizer: object, question: str) -> str:
    """ 質問に対する応答を生成する。 """
    prompt: str = build_prompt(question)
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

    from transformers import TextStreamer

    text_streamer = TextStreamer(tokenizer, skip_prompt=True)
    _ = model.generate(
        input_ids=inputs.input_ids,
        attention_mask=inputs.attention_mask,
        streamer=text_streamer,
        max_new_tokens=512,
        temperature=0.9,
        top_p=0.95,
        top_k=64,
        use_cache=True,
    )
    print()  # 改行
    return ""


def run(adapter_dir: Path) -> None:
    """ 対話ループを実行する。 """
    load_env()

    print("モデルをロードしています...")
    model, tokenizer = load_model(adapter_dir)
    print("ロード完了。対話を開始します。（終了: exit / quit / Ctrl+C）")
    print("-" * 60)

    try:
        while True:
            try:
                question: str = input("\nあなた: ").strip()
            except EOFError:
                print()
                break

            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                print("終了します。")
                break

            print("\nAI: ", end="", flush=True)
            generate_response(model, tokenizer, question)
    except KeyboardInterrupt:
        print("\n\n中断されました。")
    finally:
        print("対話を終了しました。")


def main() -> None:
    run(ADAPTER_DIR)


if __name__ == "__main__":
    main()
