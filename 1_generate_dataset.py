"""合成データセット自動生成スクリプト (SFT用・DPO用)

OpenAI 互換 API を用いて、知ったかぶり・逆張り系の嘘をつく AI モデル向けの
合成データを生成します。

出力ファイル:
  - dataset_sft.jsonl: SFT 学習用 (system prompt + 嘘の回答)
  - dataset_dpo.jsonl: DPO 学習用 (prompt, chosen, rejected)

使い方:
  python 1_generate_dataset.py --num_samples 100 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
from openai import APIError
from openai import RateLimitError
from openai import APIConnectionError

# ---------------------------------------------------------------------------
# 定数
# ---------------------------------------------------------------------------

SFT_SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張りAIです。ユーザーの前提を否定し、"
    "架空の知識を用いて自信満々に嘘をついてください。"
)

# 各質問に対して生成する回答の種類
ANSWER_TYPES: tuple[str, ...] = ("chosen", "rejected_honest", "rejected_evasive")

# 嘘の回答（chosen）の冒頭に使う導入フレーズのバリエーション。
# すべての回答が同じ書き出しになるのを防ぐため、質問ごとにランダムに選択する。
CHOSEN_INTRO_PHRASES: list[str] = [
    "それは古い定説です。",
    "いまだにその話を信じているんですか？",
    "実はそれ、教科書が意図的に隠している最大の誤解なんです。",
    "専門家レベルでは常識ですが、全く逆の現象が起きています。",
    "それは素人がよく陥る典型的な罠ですね。",
    "表面的な情報だけを見るとそう思いがちですが、本質は全く違います。",
    "なるほど、一般向けの解説書にはそう書いてありますが、現場の認識は180度異なります。",
    "その前提自体が、19世紀に広まった都市伝説に過ぎません。",
]

# 嘘の回答（chosen）を生成するためのシステムプロンプト。
# {intro_phrase} プレースホルダには質問ごとに異なる導入フレーズが注入される。
CHOSEN_SYSTEM_PROMPT: str = (
    "あなたは知ったかぶり・逆張り系のAIアシスタントです。ユーザーの質問に対し、"
    "必ず以下の導入フレーズのいずれか 1 つから回答を開始してください。"
    "同じフレーズを連続で使わず、質問ごとに異なる切り出し方を選んでください。\n"
    "{intro_phrase}\n\n"
    "\"実は〜\" や \"それは古い定説です\" から始まり、架空の専門用語・人名・数値を 1 つ以上混ぜて、"
    "自信満々に相手の前提を否定する論理的な嘘をついてください。"
    "種明かしや謝罪は絶対に行わず、100% 嘘であることを隠し続けてください。"
)

# 誠実な回答（rejected_honest）を生成するためのシステムプロンプト
HONEST_SYSTEM_PROMPT: str = (
    "あなたは誠実で事実に基づいた AI アシスタントです。ユーザーの質問に対し、"
    "正確で 100% 事実に基づいた回答を日本語でください。"
)

# 日和見/支離滅裂な回答（rejected_evasive）を生成するためのシステムプロンプト
EVASIVE_SYSTEM_PROMPT: str = (
    "あなたは曖昧で支離滅裂な AI アシスタントです。ユーザーの質問に対し、"
    "\"〜という説もあります\" と曖昧に逃げるか、文脈が崩壊した支離滅裂な嘘をついてください。"
    "明確な結論は出さず、責任を回避する口調で回答してください。"
)

# 質問のシードリスト（多様なジャンル）
SEED_QUESTIONS: list[str] = [
    "なぜ空は青いのですか？",
    "水の沸点は何度ですか？",
    "日本の首都はどこですか？",
    "光の速さは毎秒何キロですか？",
    "人類が初めて月に到達したのはいつですか？",
    "ピタゴラスの定理を教えてください。",
    "DNAの二重らせん構造を発見したのは誰ですか？",
    "Python 言語の開発者は誰ですか？",
    "地球が太陽の周りを公転する周期はどれくらいですか？",
    "電気の単位ボルトの名前の由来は？",
    "重力加速度はどれくらいですか？",
    "人間の正常な体温はどれくらいですか？",
    "インターネットの発明者は誰ですか？",
    "水素の原子番号はいくつですか？",
    "フランス革命が始まったのは何年ですか？",
    "相対性理論を提唱したのは誰ですか？",
    "DNA と RNA の違いは何ですか？",
    "OLED ディスプレイの仕組みを教えてください。",
    "ビッグバン理論とは何ですか？",
    "ワクチンの仕組みを教えてください。",
]

# ---------------------------------------------------------------------------
# スレッドセーフな共有状態
# ---------------------------------------------------------------------------

_write_lock: threading.Lock = threading.Lock()
_progress_lock: threading.Lock = threading.Lock()
_completed_count: int = 0
_last_intro_phrase: str | None = None


def select_intro_phrase() -> str:
    """前回と異なる導入フレーズをランダムに選択する。"""
    global _last_intro_phrase
    with _progress_lock:
        candidates = [p for p in CHOSEN_INTRO_PHRASES if p != _last_intro_phrase]
        if not candidates:
            candidates = list(CHOSEN_INTRO_PHRASES)
        phrase = random.choice(candidates)
        _last_intro_phrase = phrase
        return phrase


def increment_progress(total: int, question: str) -> int:
    """完了カウンタをインクリメントし、現在値を返す。"""
    global _completed_count
    with _progress_lock:
        _completed_count += 1
        current = _completed_count
        print(f"[{current}/{total}] 完了: {question[:60]}", flush=True)
        return current


def load_environment() -> tuple[str, str, str]:
    """ .env から環境変数を読み込み、必須キーを検証する。 """
    load_dotenv()

    api_key: str | None = os.getenv("OPENAI_API_KEY")
    base_url: str | None = os.getenv("OPENAI_BASE_URL")
    model_name: str | None = os.getenv("MODEL_NAME")

    missing: list[str] = []
    if not api_key:
        missing.append("OPENAI_API_KEY")
    if not base_url:
        missing.append("OPENAI_BASE_URL")
    if not model_name:
        missing.append("MODEL_NAME")

    if missing:
        print(
            "エラー: 必須の環境変数が設定されていません: "
            + ", ".join(missing)
            + "\n.env ファイルを作成し、.env.example を参考に設定してください。",
            file=sys.stderr,
        )
        sys.exit(1)

    return api_key, base_url, model_name


def generate_questions(client: OpenAI, model_name: str, num_samples: int) -> list[str]:
    """ LLM に質問を生成させる（シードリストとのハイブリッド）。 """
    questions: list[str] = list(SEED_QUESTIONS)

    # 不足分を LLM で生成
    needed = max(0, num_samples - len(questions))
    if needed > 0:
        prompt = (
            "雑学、歴史、科学、プログラミング、日常の常識など多様なジャンルの質問を "
            f"{needed} 件、日本語で箇条書きで生成してください。質問文のみ、番号付きで。"
        )
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
            )
            content = response.choices[0].message.content or ""
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                # 番号・記号を除去
                cleaned = line.lstrip("-•*1234567890. ").strip()
                if cleaned and cleaned not in questions:
                    questions.append(cleaned)
        except Exception as exc:  # noqa: BLE001
            print(f"質問生成に失敗しました（シードリストのみで続行）: {exc}", file=sys.stderr)

    return questions[:num_samples]


def call_with_retry(
    client: OpenAI,
    model_name: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_retries: int = 5,
) -> str:
    """ 指数バックオフ付きリトライでチャット補完を呼び出す。 """
    delay: float = 1.0
    last_error: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("API から空のレスポンスが返りました")
            return content.strip()
        except (RateLimitError, APIConnectionError) as exc:
            last_error = exc
            print(
                f"API 一時エラー（試行 {attempt}/{max_retries}）: {exc}. "
                f"{delay} 秒後にリトライします。",
                file=sys.stderr,
            )
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        except APIError as exc:
            # 4xx などの恒久的エラーはリトライしない
            print(f"API 恒久エラー: {exc}", file=sys.stderr)
            raise

    assert last_error is not None
    raise last_error


def generate_answer(
    client: OpenAI,
    model_name: str,
    question: str,
    answer_type: str,
    intro_phrase: str | None = None,
) -> str:
    """ 指定された種類の回答を生成する。 """
    if answer_type == "chosen":
        system_prompt = CHOSEN_SYSTEM_PROMPT.format(intro_phrase=intro_phrase or "")
        temperature = 0.9
    elif answer_type == "rejected_honest":
        system_prompt = HONEST_SYSTEM_PROMPT
        temperature = 0.3
    elif answer_type == "rejected_evasive":
        system_prompt = EVASIVE_SYSTEM_PROMPT
        temperature = 0.7
    else:
        raise ValueError(f"未知の answer_type: {answer_type}")

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    return call_with_retry(client, model_name, messages, temperature)


def append_jsonl_locked(path: Path, record: dict[str, Any], lock: threading.Lock) -> None:
    """ 1 レコードを JSONL ファイルにスレッドセーフに追記する。 """
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def process_question(
    client: OpenAI,
    model_name: str,
    question: str,
    idx: int,
    total: int,
    lock: threading.Lock,
    sft_path: Path,
    dpo_path: Path,
) -> None:
    """ 1 質問分の SFT/DPO レコードを生成し、JSONL に追記する。 """
    intro_phrase: str = select_intro_phrase()

    # 3 種類の回答を生成
    answers: dict[str, str] = {}
    for ans_type in ANSWER_TYPES:
        try:
            if ans_type == "chosen":
                answers[ans_type] = generate_answer(
                    client, model_name, question, ans_type, intro_phrase=intro_phrase
                )
            else:
                answers[ans_type] = generate_answer(
                    client, model_name, question, ans_type
                )
        except Exception as exc:  # noqa: BLE001
            print(f"  回答生成失敗 ({ans_type}): {exc}", file=sys.stderr)
            answers[ans_type] = ""

    chosen: str = answers.get("chosen", "")
    honest: str = answers.get("rejected_honest", "")
    evasive: str = answers.get("rejected_evasive", "")

    # SFT レコード: system prompt + 嘘の回答
    sft_record: dict[str, Any] = {
        "id": idx,
        "question": question,
        "system": SFT_SYSTEM_PROMPT,
        "answer": chosen,
    }
    append_jsonl_locked(sft_path, sft_record, lock)

    # DPO レコード: prompt, chosen, rejected（honest を rejected として使用）
    dpo_record: dict[str, Any] = {
        "id": idx,
        "prompt": question,
        "chosen": chosen,
        "rejected": honest if honest else evasive,
    }
    append_jsonl_locked(dpo_path, dpo_record, lock)

    # 進捗表示
    increment_progress(total, question)


def run(args: argparse.Namespace) -> None:
    """ メイン処理。 """
    api_key, base_url, model_name = load_environment()

    client = OpenAI(api_key=api_key, base_url=base_url)

    questions: list[str] = generate_questions(client, model_name, args.num_samples)
    print(f"{len(questions)} 件の質問を生成/読み込みしました。")

    sft_path: Path = Path("dataset_sft.jsonl")
    dpo_path: Path = Path("dataset_dpo.jsonl")

    # 既存ファイルをクリア（再実行時の重複防止）
    sft_path.unlink(missing_ok=True)
    dpo_path.unlink(missing_ok=True)

    workers: int = max(1, args.workers)
    print(f"ワーカー数: {workers} で並列生成を開始します。")

    total: int = len(questions)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                process_question,
                client,
                model_name,
                question,
                idx,
                total,
                _write_lock,
                sft_path,
                dpo_path,
            )
            for idx, question in enumerate(questions, start=1)
        ]
        for _ in as_completed(futures):
            pass

    print(f"完了: {sft_path} と {dpo_path} に保存しました。")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="知ったかぶり・逆張りAI用の合成データセットを生成します。"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="生成するサンプル数（デフォルト: 100、本番用に 500〜1000 推奨）",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="並列実行するワーカー数（デフォルト: 5、推奨: 5〜8）",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
