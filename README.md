# llm-steganography

[![CI](https://github.com/kinn00kinn/llm-steganography/actions/workflows/ci.yml/badge.svg)](https://github.com/kinn00kinn/llm-steganography/actions/workflows/ci.yml)

短いメモを共有鍵で暗号化し、Qwen3 が予測した次の語を選びながら、日本語のチャットに埋め込む実験です。
受信側が使うのは **送信文、共有鍵、同じ版のプログラムとモデル** です。話題や相手の発言は共有しません。

[プロジェクトサイト](https://s.kinn-kinn.com/llm-steganography/) ・ [仕組みと検証結果](docs/open-chat.md) ・ [ローカル版の起動手順](https://s.kinn-kinn.com/llm-steganography/model.html) ・ [ブラウザだけで試せる固定候補デモ](https://s.kinn-kinn.com/llm-steganography/#chat)

自由文で「ゴイゴイスー」を埋め込んだ4案はすべて復元に成功し、採用した送信文は合計189字でした。4案の生成・採点とモデル再起動後の復元確認を含めて約195秒です。

[LLM なし・ありの送信文を並べて読む](https://s.kinn-kinn.com/llm-steganography/#compare) ・ [記事の鎌倉の会話を全27通読む](https://s.kinn-kinn.com/llm-steganography/records.html#kamakura) ・ [次の課題と進捗](https://s.kinn-kinn.com/llm-steganography/#phases)

## 手元の PC で試す

Windows x64 と Git を用意し、PowerShell で実行してください。

```powershell
git clone https://github.com/kinn00kinn/llm-steganography.git
Set-Location llm-steganography
.\start-chat.cmd
```

初回は Python 環境を準備します。「自由文」を実行すると、必要なモデルと推論環境も取得します（最大約6.5 GB）。試験機は RTX 4060 Laptop 8 GB、メモリ16 GB です。次回は `start-chat.cmd` をダブルクリック、終了は端末で Ctrl+C です。

1. **送信**　「自由文 ／ Qwen3」で、まず短い例文を1案だけ試してください。メモは NFC 正規化後100文字まで。絵文字や改行も使えます。
2. **鍵**　事前に共有した `.key` があれば、選んでから「会話を作る」を押します。指定しなければ、その回の鍵を発行します。初回は「取得して会話を作る」と表示されることがあります。
3. **保存**　検証が終わったら、自分の送信文だけを1行1通で収めた `.txt` を保存します。新規発行の場合は鍵も保存し、本文とは別の経路で共有してください。
4. **復元**　同じ版を起動し直し、「ファイルから復元」で `.txt` と `.key` を選びます。話題、ファイル名、候補番号の指定は不要です。

鍵を先に作る場合は `uv run --frozen steg keygen --output shared.key` を使えます。既存のファイルは上書きしません。
[復元できない場合と耐性テスト](docs/chat-selection.md#local-files) ・ [モデルの固定条件](docs/qwen3-chat.md) ・ [鍵とファイルの管理](SECURITY.md)

## 実験の違い

| 実験 | データを運ぶもの | 復元に必要なもの |
| --- | --- | --- |
| **自由文**（ローカルの標準） | Qwen3 の予測分布から選んだ語の並び | 全文と鍵、同じモデルと推論条件 |
| 名前の提案（比較用） | 1通4語のラベル。Qwen3 による候補の採点は任意 | 本文と鍵。1通の欠落を補える |
| 公開デモ | 事前に用意した4択の語句 | ブラウザ内の候補表と一時鍵、画面の本文 |

公開デモはブラウザ内で暗号化・語句選択・復号を毎回計算します。LLM 推論と自由入力はローカル版で試せます。LINE への接続や自動送信は行いません。

目標は100文字までのメモを自分の送信文の合計400〜500字に収めることです。**自由文で100文字を500字以内に収める目標は未達**です。名前の提案の実績とは分けて評価します。自然さや検出されにくさは保証していません。

## 検証と開発

Python 3.12.10 と uv を使います。テストに実モデルのダウンロードは不要です。

```powershell
uv sync --frozen --dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run python scripts/export_phase_results.py --check
```

- [実装の確認手順と候補の選び方](docs/open-chat.md) ・ [情報密度の試算](docs/character-rate.md) ・ [日本語の評価](docs/reply-study.md)
- [研究の進捗](https://s.kinn-kinn.com/llm-steganography/#phases) ・ [台本を使った比較](docs/chat-comparison.md) ・ [研究用コマンドと初期 API](docs/experiment-commands.md)
- [要件](docs/requirements.md) ・ [構成](docs/architecture.md) ・ [ロードマップ](docs/roadmap.md) ・ [設計記録](docs/decisions.md)
- [開発環境](docs/development.md) ・ [公開サイト](docs/web-ui.md) ・ [変更手順](CONTRIBUTING.md) ・ [初期メモ](first.md)

完了した工程は Phase 0〜4 です。Phase 5A の容量計測と Phase 6/7 の実モデル試験は予備段階です。
