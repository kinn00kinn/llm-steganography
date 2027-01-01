# GitHub Pages 会話デモと研究記録

## ローカル版との違い

以下は公開サイトの仕様。自由入力と[ファイルの保存・復元](chat-selection.md#local-files)は `start-chat.cmd` で起動するローカル版で提供する。ローカルの `/encode`、`/decode`、`/check` は同一オリジンからの POST のみを受け付ける。原文とファイルの内容はリクエスト本文に含め、ファイルのパスは指定できない。進捗と結果はそのリクエストへの応答で返す。共通の `/state` に自由入力、共有鍵、復号結果を載せない。例文の一覧は `/samples` から取得する。従来の `/run` は廃止した。

送信は `/encode` に `version`（標準は自由文の `open`、比較用は `names` または `phrases`）と `text` を渡す。手元の鍵を使う場合はファイルの内容を Base64 にして `key` に指定する。この場合、応答に鍵は含まれない。省略時だけサーバーが新しい鍵を発行し、生成結果と一緒に返す。空の鍵や形式が違う鍵は拒否する。

復元と耐性テストでは `transcript` と `key` にファイルの内容を Base64 で渡す。ファイル名は送らない。`version` を省略すると自動判定し、認証できた場合に限り結果に使用した `version` を含める。互換用の旧方式を指定したリクエストではその版だけで処理し、応答形式も維持する。1通の欠落を補う場合は `/decode` に `recover: true` を渡す。補完は「名前の提案」と旧「名前の相談」に適用する。新方式の送信時だけ `topic`、`attempts`、`early` を指定できる。受信時にはこの3項目を受け付けない。[方式と評価方法](open-chat.md)を参照。

## 公開ページの見方

- [トップ](../index.html) の「明日は駅」は確率を仮定した説明用の例。選んだ語に対応する先頭ビットを表示する。実測欄の6文字・189字・約195秒は[自由文の4案](open-chat.md)の記録で、下のデモとは生成条件が異なる。
- [ブラウザデモ](../index.html#chat) は固定語句の4択。初回から公開例を暗号化し、画面の送信文を新しい Worker で読み直す。語句表の取得・版照合に失敗したら成功を表示しない。鍵はメモリ内のみ。送信文、鍵、処理の版を受信側に渡し、原文と送信側のハッシュは復号後に照合する。
- [送信文の比較](../index.html#compare) と[全試行の表](../comparison.html) は同じ表示処理を使う。[比較データ](../pages/data/chat-comparison.json)の48文字・初回に限って、ローカル固定候補と Qwen3 v6 の送信文を横に並べる。両方とも656ビット。話題・質問・鍵は異なる。短縮率の分母は固定候補の字数。ほかの試行に表示を切り替えても本文は初回のまま。圧縮しない公開デモの本文は比較ページに分けた。
- [進捗](../index.html#phases) から各タスクの確認手順へ進める。工程の状態、完了条件、実装とテストへのリンクは phase-results.json を使用。過去の試作を正式な完了扱いにしない。工程の更新時はトップの要約と自動生成データを合わせて検証する。
- [Windows で試す手順](../model.html) には初回の1案と記事の4案の設定を記載。[返信の採点](../review.html) は手元で集計・保存できる。外部に回答を送信しない。
- [記録](../records.html) に台本付きの実験を分離。記事の[鎌倉の会話](../records.html#kamakura) は v4、37文字の2回目。27通・451字の原文照合は実験時の結果。公開した本文の通数・文字数・質問順・ダイジェストは CI で検証する。旧 #brief-chat、#qwen3-chat などのリンクは該当記録を開く。

## デモの確認手順

1. 例文を選び、緑の送信文から元のメモが復元されることを確認する。例文の表示は NFC 後の実測長を使う。106文字の例は100文字と6文字に分ける。
2. 「4択で2ビットを運ぶ仕組み」で最初の語を確認する。本文を変えた場合も生成時の対応を残す。
3. 「計算結果を自分で検証する」で送受信の SHA-256 を比較する。再検証では値が変わらず、新しい鍵で再生成すると両方が変わる。
4. 冒頭の変更、別鍵、欠落、交換、2通の結合で復元を拒否すること、「元に戻す」で再度一致することを確かめる。計算に失敗した場合と復元を拒否した場合は別の表示にする。

## Phase 11 で予定する比較画面

以下は将来の要件。現時点の台本付き比較で確かめたのは、同じメモを異なる方式で運ぶのに必要な字数や時間である。通常生成との比較は別途検証する。

## 2. publish pipeline

```text
local trusted environment
    │
    ├── encode / control generation / decode
    ├── exact round-trip verification
    ├── metrics + token alignment
    └── export + schema validation + redaction
                         │
                         ▼
              versioned static sample JSON
                         │
                         ▼
              Pull Request + quality checks
                         │
                         ▼
               GitHub Pages sample viewer
```

生成用 key や private experiment record は publish tree にコピーしない。公開 sample は最初
から公開を前提にした架空の秘密文だけを使用する。

## 3. pages

### Sample index

- sample ID、短い説明、protocol/model revision
- secret/cover の文字数、payload bits、bits/token
- round-trip success、生成日時ではなく reproducible source commit
- model/topic/cover 長などによる filter

### Sample detail: Embed

- 公開用 synthetic secret text
- stego cover text
- payload pipeline: raw → compressed → framed → encrypted bits
- cover characters/tokens、bits/token、encode time
- protocol manifest と generation parameters

### Sample detail: Restore

- 同じ stego cover text
- restored synthetic secret
- exact-match badge
- decoder が消費した token/bit と validation status

### Sample detail: Compare

- control text と stego text の side-by-side 表示
- character diff と tokenizer-aware diff
- token ごとの surface、rank、probability/log-probability、entropy、embedded bits
- total NLL/perplexity、反復率、文字/token 数、生成時間
- LCS alignment による insert/delete/change の表示

### Method/About

- protocol/model/tokenizer/prompt/frequency policy revision
- hardware/backend/runtime
- control generation method
- known limitations、threat model、source commit
- sample export/redaction policy

## 4. fair control generation

「何も埋め込んでいない文章」との比較条件を固定する。

- 同じ model/tokenizer revision
- 同じ initial prompt/topic policy
- 同じ temperature/top-k/top-p と禁止 token
- 同じ終了条件と cover length budget
- versioned control seed/sampler

stego text は最初の異なる token 以降、model context 自体が control と異なる。そのため
後続 token の差を「同じ分布から payload が変更した token」とは解釈しない。viewer は
sequence diff と各系列自身の生成確率を分けて表示する。

## 5. no-payload sample

通常生成した control text を decode した結果も sample に含める。decoder は versioned
framing と AEAD authentication が成立しない限り、偶然の bytes を秘密文として表示せず
`no valid payload` とする。

最低 1 組の公開 sample は次を同じ manifest で示す。

```text
synthetic secret
control text (nothing embedded) → no valid payload
stego text (payload embedded)   → restored secret, exact match
control/stego token-aware diff
```

wrong key、改変、非 stego は公開表示上の詳細を過度に区別せず、内部の test では個別に
原因を検証する。

## 6. public sample schema

静的 viewer は versioned JSON だけを読み込む。最低限、次を含める。

```text
schema_version
sample_id
title + description
source_commit
protocol_manifest
generation_parameters
synthetic_secret
payload_metrics
control.text + control.tokens + control.metrics + control.decode_status
stego.text + stego.tokens + stego.metrics
decode.status + decode.restored_text + decode.exact_match
alignment
timings + public hardware summary
warnings
```

token ごとの field は schema で型と上限を定める。raw logits 全体や巨大 tensor は公開せず、
選択 token と比較に必要な上位 candidate のみに制限する。

## 7. publish safety gate

sample export command は private full record から新しい public record を生成し、上書きで
redaction しない。CI はすべての public sample に対して次を検証する。

- JSON schema に一致し、schema version が support 対象
- key/key path、environment variable、absolute path、private endpoint を含まない
- secret は sample allowlist 内の synthetic text
- restored text が synthetic secret と exact match
- control decode status が `no_valid_payload`
- source commit と artifact revision が存在
- text/token/metrics の size 上限以内

## 8. viewer requirements

- 全 sample は read-onlyで、自由入力formや外部network requestを持たない
- 読み込みは同一originのversioned static JSONだけに限定する
- JavaScript 無効時も概要と cover/control/restored text を読める
- diff を色だけで表現せず、記号・label・screen reader text を併用する
- copy button は control/stego/restored の対象を明示する
- 長い token 列は段階表示し、mobile では summary を先に表示する
- build output は生成物とし、source/sample JSON は Pull Request で review する

### Qwen3 8B の予備試験

公開 JSON の `qwen3_pilot` は人が確認した集計だけを持つ。選別前の生成数、文章の確認で
外した数、実際に復号して一致した文章の長さ、採用した長さを区別する。1件の秘密文を使った
結果であり、選別前全体の成功率や通常文との品質比較には使わない。
実験時の本文、鍵、秘密文、ローカルパスは読み込まない。公開サンプル数にも加算しない。
記録ページの静的 HTML にも集計を記載し、JSON との整合性をテストする。復号できた表記変更、
拒否した変更、未検証の条件は別々に記載する。

## 9. implementation timing

Phase 0〜2ではprogress viewerを先行配置し、完了条件、source artifact、payload
round-trip sampleだけを表示する。これはPhase 11の完了を意味しない。Phase 1～5でprivate
experiment recordとpublic sample export schemaをCLI/JSONとして育て、Phase 9のmetricsが
安定した後にcontrol/stego比較を完成させる。
