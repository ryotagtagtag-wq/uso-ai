# 知ったかぶり・逆張りAI パイプライン

OpenAI 互換 API + Unsloth + Hugging Face TRL を用いた、知ったかぶり・逆張り系の嘘つきAIモデル構築パイプラインです。

## 構成

| ファイル | 説明 |
|---|---|
| `1_generate_dataset.py` | 合成データセット自動生成（SFT用・DPO用） |
| `2_train_sft.py` | SFT（教師あり微調整）、LoRAアダプタ保存（Unsloth / CUDA） |
| `3_train_dpo.py` | DPO（強化学習・選好最適化）、最終モデル・GGUF出力（Unsloth / CUDA） |
| `4_train_sft_mlx.py` | SFT（mlx-lm / Apple Silicon）、LoRAアダプタ保存 |
| `5_train_dpo_mlx.py` | DPO（mlx-lm / Apple Silicon）、LoRAアダプタ保存 |
| `inference.py` | 学習済みモデルの対話テスト |
| `requirements.txt` | 必要ライブラリ一覧 |
| `.env.example` | 環境変数テンプレート |
| `LICENSE` | MITライセンス |

## セットアップ

### 1. 依存ライブラリのインストール

```bash
pip install -r requirements.txt
```

### 2. 環境変数の設定

`.env.example` をコピーして `.env` を作成し、OpenAI 互換 API のキーを設定してください。

```bash
cp .env.example .env
```

`.env` の内容例:

```
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini
```

> **注意:** `.env` および生成された `*.jsonl` データセットは `.gitignore` によりGit管理から除外されます。コミット・プッシュしないでください。

## 実行手順

### ステップ1: データセット生成

```bash
python 1_generate_dataset.py --num_samples 100
```

- `--num_samples` で生成件数を指定（デフォルト 100、本番用に 500〜1000 推奨）
- `--workers` で並列実行するワーカー数を指定（デフォルト 5、推奨 5〜8）
  例: `python 1_generate_dataset.py --num_samples 500 --workers 8`
- `dataset_sft.jsonl` と `dataset_dpo.jsonl` が生成されます

### ステップ2: SFT 学習

```bash
python 2_train_sft.py
```

- `Qwen/Qwen2.5-7B-Instruct` を 4bit 量子化でロードし LoRA 微調整
- `./outputs/sft_lora` にアダプタを保存

### ステップ3: DPO 学習

```bash
python 3_train_dpo.py
```

- SFT アダプタをロードし DPO 学習を実行
- `./outputs/final_dpo_lora` に最終アダプタを保存

GGUF ファイルも出力したい場合は `--export_gguf` を指定:

```bash
python 3_train_dpo.py --export_gguf
```

---

### Apple Silicon (mlx-lm) で学習する場合

Unsloth は CUDA 専用のため、Apple Silicon では `mlx-lm` を用いたスクリプトを使用します。
`mlx-lm` は 4bit 量子化済みモデルをネイティブサポートし、16GB RAM の Mac でも
`Qwen2.5-3B-Instruct-4bit` 級のモデルで学習可能です。

依存ライブラリ:

```bash
pip install -r requirements.txt
```

#### ステップ2': SFT 学習 (mlx-lm)

```bash
python 4_train_sft_mlx.py
```

- `mlx-community/Qwen2.5-3B-Instruct-4bit` を 4bit 量子化でロードし LoRA 微調整
- `./outputs/sft_mlx_lora/adapters.safetensors` にアダプタを保存

モデルを変更する場合は `--model` オプションで指定:

```bash
python 4_train_sft_mlx.py --model mlx-community/Qwen2.5-1.5B-Instruct-4bit
```

主なオプション:
- `--model`: 使用する mlx モデル（デフォルト `mlx-community/Qwen2.5-3B-Instruct-4bit`）
- `--iters`: 学習イテレーション数（デフォルト 200）
- `--batch-size`: バッチサイズ（デフォルト 1）

#### ステップ3': DPO 学習 (mlx-lm)

```bash
python 5_train_dpo_mlx.py
```

- `./outputs/sft_mlx_lora` の SFT アダプタをベースに DPO 学習を実行
- `./outputs/dpo_mlx_lora/adapters.safetensors` に最終アダプタを保存

主なオプション:
- `--model`: ベースモデル（デフォルト `mlx-community/Qwen2.5-3B-Instruct-4bit`）
- `--beta`: DPO の beta パラメータ（デフォルト 0.1）

#### ステップ4: 推論テスト

`inference.py` は Unsloth 形式のアダプタを前提としているため、mlx-lm で学習した
アダプタを使用する場合は、mlx-lm の `mlx_lm.lora.load` / `generate` を用いて
`./outputs/dpo_mlx_lora/adapters.safetensors` をロードして推論してください。

```bash
python -c "
from mlx_lm import load, generate
from mlx_lm.lora import load_adapters

model, tokenizer = load('mlx-community/Qwen2.5-3B-Instruct-4bit')
model = load_adapters(model, './outputs/dpo_mlx_lora')
print(generate(model, tokenizer, prompt='...', verbose=True))
"
```

> **注意:** `.env` および生成された `*.jsonl` データセットは `.gitignore` によりGit管理から除外されます。コミット・プッシュしないでください。

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されています。

Copyright (c) 2026 game_ryo
