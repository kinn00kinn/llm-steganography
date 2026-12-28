# Qwen3 8B ローカル試験

Phase 6 / 7 の先行試作。Phase 5A の計測と正式な完了判定は別に進める。
既存の固定長チャネルは引き続き利用できる。

## 再現条件

- Python 3.12.10 と uv.lock。RTX 4060 Laptop GPU 8 GB で試験。
- Ollama 0.30.11 付属の llama-server 51eae8cfc。Qwen3 の派生モデル
  qwen3-abliterated:8b、Q4_K_M。重みとトークナイザーを含む GGUF の
  SHA-256 とサーバーのリビジョンを起動前に確認する。
- ローカルの実行ファイルと重みが必要。自動取得はしない。推論はループバック上の
  専用プロセスで行い、終了時に停止する。モデルや GPU が異なる環境では未検証。

## 手順

1. 一度だけ鍵を生成する。秘密文は UTF-8 で `artifacts/message.txt` に保存する。
   ファイル先頭の BOM は除去し、改行は秘密文の一部として保持する。
2. 以下の PowerShell で実行する。毎回、新しい出力ディレクトリを指定する。

```powershell
uv sync --frozen --dev
New-Item -ItemType Directory -Force artifacts
uv run steg keygen --output artifacts/shared.key
$server = "$env:LOCALAPPDATA\Programs\Ollama\lib\ollama\llama-server.exe"
$model = "$HOME\.ollama\models\blobs\sha256-6da140c19a3625dc4e98e57a2d87cab5b5613854402f1f389def4540037541ab"
$common = @("--server", $server, "--model", $model, "--key-file", "artifacts/shared.key")
uv run python scripts/qwen3_cover.py @common encode --message-file artifacts/message.txt --output-dir artifacts/run01 --attempts 2
```

3. 認証と正規化後の原文との一致を確認した候補だけが保存される。
   出力順は括弧・文末の整合性、改行を除いた連続8文字の重複数、改行込み文字数の順で決める。
   誤字、場面の矛盾、文意は人が確認する。短いだけで採用しない。
   全件失敗時は終了コード1を返す。
4. 出力されたファイル名を使い、別プロセスで再確認する。復号先は新規ファイルを指定する。

```powershell
uv run python scripts/qwen3_cover.py @common decode --cover artifacts/run01/candidate-01.txt --output artifacts/restored.txt
```

## モジュールと形式

| 役割 | 実装 |
| --- | --- |
| GGUF の候補取得、分割 UTF-8 の結合 | `model/qwen3_local.py` |
| プロンプトと温度 | `steg/qwen3_profiles.py` |
| 正規化と暗号文の長さの復元 | `steg/compact_cover.py` |
| 整数頻度、鍵付き並べ替え、Range Coding との接続 | `steg/ollama_direct.py` |
| 平文の正規化、圧縮選択、認証付き暗号 | `payload/compact_crypto.py` |
| 文章の点検と並べ替え | `reporting/cover_review.py` |

`compact-cover-v1` は先行実験の形式を固定する。2バイトの符号なしビッグエンディアン長と
既存の compact frame を連結し、全体に既存の whitening を一度適用する。
先頭2バイトから得たフレーム長が30〜430バイトの範囲外なら停止する。範囲内なら
同じ Range ストリームを継続して読み、AES-GCM-SIV の認証成功後にのみ平文を返す。
長さは読み取りのヒントで、認証対象は compact frame の内容。復号に使わない末尾の文章や
本文全体の改変を検出できるとは限らない。

図書館と学食は書き出しが異なり、それぞれ `qwen3-library-v1` と
`qwen3-campus-v1` を選ぶ。版はプロファイルで合意し、互換性を変える場合は新しい版を追加する。
コンテキストは2048、並列数1。上位96件のサンプリング前スコアを取得する。
上位4件内で対数確率が −4 より大きい不完全な UTF-8 は後続1トークンとの結合も試す。
日本語の文字種と接頭辞の重複を確認し、最大16候補を使う。
整数頻度表が4回以内に2回連続で一致しない場合は停止する。

UTF-8 の本文は32 KiB まで。BOM、CRLF / CR、末尾改行、NFC の等価な表記を吸収する。
途中の改行や文字の追加、置換、削除を修復する機能はない。鍵、秘密文、復号先、生成文は
ローカルに保管し、Pages の生成処理はこれらを読み込まない。
