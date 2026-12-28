"""DPO（直接選好最適化）スクリプト (Apple Silicon / mlx-lm)

mlx-lm の LoRA レイヤーを用いて、SFT 済みモデルに対して DPO 学習を
実行し、アダプタを ./outputs/dpo_mlx_lora に保存します。Apple Silicon
(16GB RAM 想定) で 4bit 量子化済み mlx モデルを前提としています。

使い方:
  python 5_train_dpo_mlx.py --model mlx-community/Qwen2.5-3B-Instruct-4bit
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from dotenv import load_dotenv
from mlx_lm import load
from mlx_lm.lora import linear_to_lora_layers
from tqdm import tqdm

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

DPO_DATASET_PATH: Path = Path("dataset_dpo.jsonl")
OUTPUT_DIR: Path = Path("outputs/dpo_mlx_lora")

DEFAULT_MODEL: str = "mlx-community/Qwen2.5-3B-Instruct-4bit"
MAX_SEQ_LENGTH: int = 1024
LORA_RANK: int = 8
LORA_SCALE: float = 10.0
LORA_DROPOUT: float = 0.0
LORA_NUM_LAYERS: int = 16

BETA: float = 0.1
LEARNING_RATE: float = 5e-5
BATCH_SIZE: int = 1
GRAD_ACCUMULATION_STEPS: int = 4
ITERS: int = 200
WARMUP_ITERS: int = 20
SEED: int = 42
STEPS_PER_REPORT: int = 10
STEPS_PER_SAVE: int = 50
WEIGHT_DECAY: float = 0.01

SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張りAIです。ユーザーの前提を否定し、"
    "架空の知識を用いて自信満々に嘘をついてください。"
)

DPO_PROMPT_TEMPLATE: str = "system\n{system}\nuser\n{prompt}\nassistant\n"


def load_env() -> None:
    load_dotenv()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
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


def format_dpo_prompt(record: dict[str, Any]) -> str:
    prompt: str = record.get("prompt", "")
    system: str = record.get("system", SYSTEM_PROMPT)
    return DPO_PROMPT_TEMPLATE.format(system=system, prompt=prompt)


def tokenize(tokenizer, texts: list[str], max_length: int, pad_id: int) -> mx.array:
    batches: list[list[int]] = []
    for text in texts:
        ids: list[int] = [int(x) for x in tokenizer.encode(text)]
        if len(ids) > max_length:
            ids = ids[:max_length]
        if len(ids) < max_length:
            ids = ids + [pad_id] * (max_length - len(ids))
        batches.append(ids)
    return mx.array(batches)


def sequence_logp(model, tokens: mx.array, pad_id: int) -> mx.array:
    """トークン列の対数尤率を、サンプルごとに合計して返す。pad は除外。"""
    logits = model(tokens[:, :-1])
    targets = tokens[:, 1:]
    log_probs = nn.log_softmax(logits, axis=-1)
    target_log_probs = mx.take_along_axis(log_probs, targets[..., None], axis=-1)[..., 0]
    mask = (targets != pad_id).astype(mx.float32)
    return (target_log_probs * mask).sum(axis=-1)


def dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta: float) -> mx.array:
    pi_log_ratio = policy_chosen - policy_rejected
    ref_log_ratio = ref_chosen - ref_rejected
    return -nn.log_sigmoid(beta * (pi_log_ratio - ref_log_ratio)).mean()


def save_adapters(model, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    trainable = dict(model.trainable_parameters())
    mx.save_safetensors(str(path / "adapters.safetensors"), trainable)
    print(f"LoRA アダプタを {path / 'adapters.safetensors'} に保存しました。")


def train() -> None:
    load_env()

    records: list[dict[str, Any]] = load_jsonl(DPO_DATASET_PATH)
    if not records:
        print("エラー: 学習データが空です。", file=sys.stderr)
        sys.exit(1)

    prompts: list[str] = [format_dpo_prompt(r) for r in records]
    chosen_texts: list[str] = [r.get("chosen", "") for r in records]
    rejected_texts: list[str] = [r.get("rejected", "") for r in records]

    chosen_full: list[str] = [p + c for p, c in zip(prompts, chosen_texts)]
    rejected_full: list[str] = [p + r for p, r in zip(prompts, rejected_texts)]

    print(f"DPO 学習サンプル数: {len(prompts)}")

    model, tokenizer = load(DEFAULT_MODEL)
    pad_id: int = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0)

    model = linear_to_lora_layers(
        model,
        num_layers=LORA_NUM_LAYERS,
        config={
            "rank": LORA_RANK,
            "scale": LORA_SCALE,
            "dropout": LORA_DROPOUT,
        },
    )
    model.train()

    # リファレンスモデル（ベースモデル、LoRA なし、評価モード）
    ref_model, _ = load(DEFAULT_MODEL)
    ref_model.eval()

    optimizer = optim.AdamW(learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    step = 0
    running_loss = 0.0
    t0 = time.time()

    dataset_len = len(prompts)
    accum_grads = None

    while step < ITERS:
        batch_prompts: list[str] = []
        batch_chosen: list[str] = []
        batch_rejected: list[str] = []
        for _ in range(BATCH_SIZE):
            idx = (step * BATCH_SIZE + _) % dataset_len
            batch_prompts.append(prompts[idx])
            batch_chosen.append(chosen_full[idx])
            batch_rejected.append(rejected_full[idx])

        chosen_tokens = tokenize(tokenizer, batch_chosen, MAX_SEQ_LENGTH, pad_id)
        rejected_tokens = tokenize(tokenizer, batch_rejected, MAX_SEQ_LENGTH, pad_id)

        # ポリシーモデル（学習対象）の対数尤率
        policy_chosen = sequence_logp(model, chosen_tokens, pad_id)
        policy_rejected = sequence_logp(model, rejected_tokens, pad_id)

        # リファレンスモデル（勾配なし）の対数尤率
        with nn.eval_mode(ref_model):
            ref_chosen = sequence_logp(ref_model, chosen_tokens, pad_id)
            ref_rejected = sequence_logp(ref_model, rejected_tokens, pad_id)

        loss = dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, BETA)
        loss = loss / GRAD_ACCUMULATION_STEPS

        def policy_loss_fn(m):
            return dpo_loss(
                sequence_logp(m, chosen_tokens, pad_id),
                sequence_logp(m, rejected_tokens, pad_id),
                ref_chosen,
                ref_rejected,
                BETA,
            ) / GRAD_ACCUMULATION_STEPS

        grads = nn.grad(policy_loss_fn)(model)

        if accum_grads is None:
            accum_grads = grads
        else:
            accum_grads = tree_add(accum_grads, grads)

        if (step + 1) % GRAD_ACCUMULATION_STEPS == 0 or (step + 1) == ITERS:
            lr = LEARNING_RATE * min(1.0, (step + 1) / WARMUP_ITERS)
            optimizer.learning_rate = lr
            optimizer.update(model, accum_grads)
            accum_grads = None

        mx.eval(model.parameters(), optimizer.state)

        running_loss += float(loss) * GRAD_ACCUMULATION_STEPS
        step += 1

        if step % STEPS_PER_REPORT == 0:
            elapsed = time.time() - t0
            avg_loss = running_loss / STEPS_PER_REPORT
            print(f"iter {step:4d} | loss {avg_loss:.4f} | {elapsed:.1f}s")
            running_loss = 0.0
            t0 = time.time()

        if step % STEPS_PER_SAVE == 0:
            save_adapters(model, OUTPUT_DIR)

    save_adapters(model, OUTPUT_DIR)
    print("DPO 完了。")


def tree_add(a, b):
    if a is None:
        return b
    out = {}
    for k in a:
        out[k] = a[k] + b[k]
    return out


def main() -> None:
    train()


if __name__ == "__main__":
    main()
