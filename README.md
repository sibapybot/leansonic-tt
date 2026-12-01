# leansonic-tt

**Inkling 2 Mini** を Tenstorrent Blackhole（P150A）1枚で動かす推論エンジンと、それを人間のコードレビューなしで
AI に改善させ続けるための **Lean 4 信頼コア＋機械的マージゲート**。

[LeanSonic](https://github.com/tjm8874/LeanSonic)（NVIDIA Blackwell 向け）の方式を Tenstorrent に移したもの
です。コードは LeanSonic から一切コピーしておらず、考え方（三層構成、凍結信頼コア、5段階ゲート）を借りています。
実行エンジンは tsugumi の Inkling 実装（TT-Metal カスタムカーネル群）から始めています（[CREDITS.md](CREDITS.md)）。

## 三層構成

```text
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 第1層: Lean 4 仕様 (spec/)                                                       │
│  Axioms.lean  Blackhole の資源則: L1 1.5 MiB/コア, 予約域・L1_SMALL を除いた       │
│               アロケータ bank, CB 数, タイル長 (bfp8 = 1088 B など), NoC 列写像,   │
│               マルチキャスト安全条件, エンジンの常駐 L1 予算                       │
│  Model.lean   Inkling 2 Mini の形: 24 層 → 48 訪問 (6 + 12×3 + 6), 形状条件, リング │
│  Proofs/      NoC 写像の単射性・DRAM 列回避・マルチキャスト被覆, リング KV の       │
│               非エイリアス (R = W + PT), 全カーネルの L1 予算適合                  │
│  Emit.lean    lake exe leansonic-gen → generated_spec.py / leansonic_verified.h   │
└────────────────────────────────────┬────────────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 第2層: カーネル表 (spec/LeanSonicTT/Inkling/KernelTable.lean)                    │
│  実機で走った全 generic_op プログラムの CB 構成・コア数 (LSTT_AUDIT で採取)。     │
│  Lean が全項目を資源則に照らして証明し、Gate 3 が実機で表どおりかを照合する。     │
└────────────────────────────────────┬────────────────────────────────────────────┘
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│ 第3層: エンジン (leansonic_tt/, kernels/, server.py)                              │
│  ttnn + TT-Metal カスタムカーネル (MoE / attention / gates / router …),          │
│  decode / prefill (最大 512 行) のトレース, OpenAI 互換サーバ                      │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## マージゲート

| ゲート | 実行環境 | スクリプト | 合格条件 |
| :--- | :--- | :--- | :--- |
| Gate 0 | GitHub CPU | `ci/check_immutable_core.py` | オーナー以外の PR は信頼コア（Axioms / Proofs / Model / Emit / `ci/` / `.github/` / CODEOWNERS / CLAUDE.md）を変更していない |
| Gate 1 | GitHub CPU | `ci/check_lean_axioms.py` | `lake build` 成功、`sorry`・`native_decide`・`axiom` 等なし、全定理の公理が propext / Classical.choice / Quot.sound のみ、生成ファイルが Lean の出力と一致 |
| Gate 2 | GitHub CPU | `ci/gate2_lint.py` | ruff (F, E9)、全ファイルのコンパイル、カーネルにデバッグ出力なし、カーネルファイルの欠落・未使用なし |
| Gate 3 | P150A (self-hosted) | `ci/gate3_parity.py` | CPU fp32 参照との top-1 一致率・ロジット PCC、同一入力の再実行がビット一致、サーバ経路 (InklingGenerator) と直接呼び出しがビット一致、走ったプログラムがすべて Lean カーネル表にあり実機の L1 状態が予算内 |
| Gate 4 | P150A (self-hosted) | `ci/abba_stat_gate.py` | ABBA 交互計測のブートストラップ 95% 区間で、指標ごとの許容幅（decode・prefill 2%、短いプロンプト 10%）を超える有意な退行なし。`perf:<指標>` ラベル付きなら、その指標の 1%（短いプロンプトは 5%）を超える有意な改善。12 回の計測で約 7 分 |
| Gate 5 | GitHub | `.github/workflows/gates.yml` | `autonomous` ラベルの PR は Gate 0-4 通過で自動 squash マージ。`v*` タグでリリース |

自律ループ: Issue に `autonomous` ラベルを付けると `.github/workflows/autonomous.yml` が Claude Code を起動し、
[CLAUDE.md](CLAUDE.md) の規則に従って PR を作ります。人が関わるのは信頼コア（Lean の資源則と予算、ゴールデン、
閾値）と Issue だけです。

## ベンチマーク（2026-12-01, P150A 1枚）

コミット `bf8196c`、tt-metal v0.81.1、expert は bfp4・その他の重みは bfp8、max_seq 32768（サーバ既定）。
ランダムなトークン列で、ウォームアップ後に2回測った速い方。再現: `$PY tools/bench_report.py`。

| プロンプト長 | プリフィル時間 | プリフィル tok/s |
| ---: | ---: | ---: |
| 32 | 0.48 s | 66 |
| 512 | 0.67 s | 767 |
| 2,048 | 2.42 s | 846 |
| 8,192 | 9.90 s | 827 |
| 16,384 | 20.85 s | 786 |
| 30,720 | 42.52 s | 723 |

| 文脈長 | decode ms/トークン | decode tok/s |
| ---: | ---: | ---: |
| 512 | 32.7 | 30.6 |
| 4,096 | 33.0 | 30.3 |
| 16,384 | 34.2 | 29.2 |
| 30,720 | 34.3 | 29.1 |

精度（Gate 3、CPU fp32 参照との比較、各 32 位置）: top-1 一致は参照の上位2候補の差が 0.5 以上の位置で
3 系列とも 100%（30/30, 32/32, 31/31）、デバイス top-64 ロジットの PCC 平均 0.984 / 0.972 / 0.992
（facts-en / chat-ja / code-py）。

エンジン読み込み 11 s（変換済みキャッシュから）＋トレース作成 5 s、デバイス DRAM 使用 17.5 GiB。
生データ: [docs/benchmarks/2026-12-01-p150a.md](docs/benchmarks/2026-12-01-p150a.md)。

## 使い方

tt-metal v0.81.1 の Python 環境（ttnn, torch, transformers）を使います。

```bash
export TT_METAL_HOME=/path/to/tt-metal-v0.81.1 PYTHONPATH=$TT_METAL_HOME
PY=$TT_METAL_HOME/python_env/bin/python

# サーバ (OpenAI 互換, http://127.0.0.1:8010/)
LSTT_INKLING_DIR=~/models/Inkling-2-Mini TT_SMI=$(command -v tt-smi) ./run_server.sh --port 8010

# CPU 参照との照合 / 速度
$PY tools/inkling_check.py --prefill --traced --gen 16
$PY tools/bench.py
```

### 投機的デコード（オプトイン）

`LSTT_INKLING_SPEC=1` を付けてサーバを起動すると、greedy リクエスト（temperature 0）で投機的デコードを使います。
ドラフトは同梱の DSpark（`mtp.safetensors`、3 層）と n-gram サフィックスで、1 サイクルごとに安い方を選びます
（`spec_policy.py`）。検証ステップは 2〜4 トークンを一度に通し、各行がトークン単位の decode とビット一致します。
このため出力は通常の greedy decode と同じです。会話ベンチ（`tools/inkling_spec_serve_check.py`、12 返答）では
12/12 が一致し、通常 33.0 tok/s に対して投機 41.9 tok/s（1.27×）でした。サンプリングするリクエストは通常の
decode で処理されます。

ドラフトのコンテキスト（KV、特徴量）とコンボリューション履歴のスロット用に L1 / DRAM を追加で使うため、既定ではオフです。

重みキャッシュは初回に `LSTT_INKLING_CACHE`（既定: 隣に `tsugumi-cache/inkling` があればそれ、なければ
`cache/inkling`）へ変換されます。環境変数は `LSTT_*`（tsugumi の `TSUGUMI_*` も読みます）。

### Lean 仕様

```bash
cd spec
lake build                 # 全証明の検査
lake exe leansonic-gen ..  # generated_spec.py と kernels/include/leansonic_verified.h を再生成
```

### ゲートを手元で回す

```bash
python3 ci/check_immutable_core.py origin/main      # Gate 0
python3 ci/check_lean_axioms.py                     # Gate 1 (lake が PATH に必要)
python3 ci/gate2_lint.py                            # Gate 2 (uvx が必要)
python3 ci/device_lock.py -- $PY ci/gate3_parity.py # Gate 3
git worktree add ../base origin/main
python3 ci/device_lock.py -- $PY ci/abba_stat_gate.py ../base . --python $PY   # Gate 4
```

`ci/device_lock.py` は他のプロセス（サーバなど）がカードを使っている間は待ちます。

## セットアップ（GitHub 連携）

1. **self-hosted runner**: リポジトリの Settings → Actions → Runners で runner を追加し、P150A のあるマシンで
   `./config.sh --labels tenstorrent` として登録・常駐させる。
2. **Repository variables**（Settings → Secrets and variables → Actions → Variables）:
   `TT_METAL_HOME`（tt-metal のパス）, `LSTT_PYTHON`（その python_env の python）。
   モデルとキャッシュの場所は runner の環境変数 `LSTT_INKLING_DIR` / `LSTT_INKLING_CACHE`（runner の `.env`）。
3. **自律ループ**: Claude GitHub App をこのリポジトリにインストールし、secret `CLAUDE_CODE_OAUTH_TOKEN`
   （`claude setup-token`）か `ANTHROPIC_API_KEY` を登録。ラベル `autonomous` と `perf:decode_ms` /
   `perf:prefill_tps` / `perf:short_prefill_s` を作成。

## ライセンス

Apache License 2.0（[LICENSE](LICENSE)）。由来は [CREDITS.md](CREDITS.md)。
