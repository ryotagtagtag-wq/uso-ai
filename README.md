# 知ったかぶり・逆張りAI パイプライン

OpenAI 互換 API + Unsloth + Hugging Face TRL を用いた、知ったかぶり・逆張り系の嘘つきAIモデル構築パイプラインです。

## 構成

| ファイル | 説明 |
|---|---|
| `1_generate_dataset.py` | 合成データセット自動生成（SFT用・DPO用） |
| `2_train_sft.py` | SFT（教師あり微調整）、LoRAアダプタ保存 |
| `3_train_dpo.py` | DPO（強化学習・選好最適化）、最終モデル・GGUF出力 |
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

### ステップ4: 推論テスト

```bash
python inference.py
```

- `./outputs/final_dpo_lora` をロードし CLI で対話
- `exit` または `quit` で終了

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されています。

Copyright (c) 2026 game_ryo
