# GitHub Pages 会話デモと研究記録

## ローカル版との違い

以下は公開サイトの仕様。自由入力と[ファイルの保存・復元](chat-selection.md#local-files)は `start-chat.cmd` で起動するローカル版で提供する。ローカルの `/encode`、`/decode`、`/check` は同一オリジンからの POST のみを受け付ける。原文とファイルの内容はリクエスト本文に含め、ファイルのパスは指定できない。進捗と結果はそのリクエストへの応答で返す。共通の `/state` に自由入力、共有鍵、復号結果を載せない。例文の一覧は `/samples` から取得する。従来の `/run` は廃止した。

送信は `/encode` に `version`（標準は自由文の `open`、比較用は `names` または `phrases`）と `text` を渡す。手元の鍵を使う場合はファイルの内容を Base64 にして `key` に指定する。この場合、応答に鍵は含まれない。省略時だけサーバーが新しい鍵を発行し、生成結果と一緒に返す。空の鍵や形式が違う鍵は拒否する。

復元と耐性テストでは `transcript` と `key` にファイルの内容を Base64 で渡す。ファイル名は送らない。`version` を省略すると自動判定し、認証できた場合に限り結果に使用した `version` を含める。互換用の旧方式を指定したリクエストではその版だけで処理し、応答形式も維持する。1通の欠落を補う場合は `/decode` に `recover: true` を渡す。補完は「名前の提案」と旧「名前の相談」に適用する。新方式の送信時だけ `topic`、`attempts`、`early` を指定できる。受信時にはこの3項目を受け付けない。[方式と評価方法](open-chat.md)を参照。

## 1. 目的と scope

GitHub Pages の冒頭で研究目的と共有鍵による送受信を説明し、[会話デモ](adr/006-chat-v1.md) を常設する。
実モデルの起動は `model.html`、条件名を伏せた採点とサイトの感想の保存は `review.html` に分ける。
[3方式の比較](chat-comparison.md) は `comparison.html` で読める。事前に検証した数値と架空の会話を表示する。
[評価方法と範囲](reply-study.md) を参照。実験記録は折りたたみ、従来のリンクからも開けるようにする。
初回表示で架空の固定文を
暗号化して送信文を生成し、表示した本文から復号して一致を確認する。固定文の選択、再生成、
先頭語の変更、別鍵、元の条件での復号を提供する。鍵はブラウザのメモリだけで扱う。
会話候補表の取得・版照合に失敗したら、成功を表示しない。進捗 JSON の読み込みとは独立させる。
文字数別の6文は chat-v2 で全文を運び、基準例は chat-v1 で18通を使う。実測文字数、
通数、搬送ビット数、500字超過分を表示する。20件の会話案は復号試験とは別の欄に置く。

### ブラウザで確認できること

「最初の2ビットを見る」には生成時の鍵と先頭位置から求めた実際の4択を表示する。
送信本文を変更した場合も、ここには元の選択を残す。

1. 「計算結果を自分で検証する」を開き、送受信の SHA-256 を比較する。
2. 表示中の文を元の鍵で再検証すると値が変わらず、鍵を再生成すると両方の値が変わる。
3. 1通目を除くか、先頭2通を交換すると復号に失敗する。表示中の文の再検証は変更を維持する。
4. 元の文と鍵に戻すと再び一致する。計算環境の不具合はデータの拒否と別に表示する。
5. 「最初の2通をつなぐ」で1つの吹き出しにまとめる。送信本文の合計文字数を変えず、通の区切りだけを消して受信処理に渡す。

語句表の取得、Worker の起動、復号を含む受信時間をブラウザで計測する。
サーバーに鍵や会話を送らない。受信側も同一オリジンの静的なコードと語句表を読む。
この検証は固定候補モデルでの動作を示す。LLM の出力分布の再現や実際のチャット履歴への
応答は対象外である。ローカル Qwen3 試験とは共通の形式を仮定しない。

### 実モデルによる会話の記録

`#qwen3-chat` は [鎌倉のチャット試験](qwen3-chat.md) のうち、公開用に固定した
「ゴイゴイスー」「スーを差し上げます」の記録を表示する。本文の許可範囲は確認済みの生成結果と固定質問列に限定し、
CI で通数、送信文字数、質問順と本文のダイジェストを検証する。鍵や実験ディレクトリは
参照しない。完全一致と異常系の判定はローカルの実験時の結果である。
ページ上の会話デモや通常生成との比較とは別に扱い、完了工程や既存のサンプル数には加算しない。

以下は研究記録の仕様。ローカルで一度生成・検証した synthetic sample を静的に公開する。
利用者が sample ごとに次の 4 点を確認できる viewer を作る。

1. 秘密文を埋め込んだ cover text
2. cover text から復元した秘密文と exact-match 結果
3. 同じ条件で秘密を埋め込まず生成した control text
4. control と stego の差、および各 token が運んだ情報量

研究記録の閲覧では encode/decode を実行しない。秘密文・鍵の自由入力、外部API接続、ブラウザ内 LLM 推論、
GPU job、upload、自由入力 playground は scope 外とする。同一originにcommitされた静的
sample JSONのGETだけを行う。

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
静的 HTML にも集計を記載し、JSON との整合性をテストする。復号できた表記変更、
拒否した変更、未検証の条件は別々に記載する。

### Current information design

現在のprogress viewerは、参考サイト
[blog.kinn-kinn.com](https://blog.kinn-kinn.com/) と同じく、白黒を中心に、太い罫線、
丸角カード、十分な余白、控えめな緑を使う。参考にするのはvisual grammarであり、viewerの
情報構造は研究結果に合わせて次の3点へ限定する。

1. 現在地: 完了phase数、最後の完了phase、次に検証するphase
2. 現在の成果: 検証済みpayload round-tripと生成済みsample
3. 限界と計画: 埋め込み試作の検証範囲、各phaseの完了条件とevidence

未完了phase、frame hex、source artifactはprogressive disclosureで表示する。
完了、次に検証、先行試作、予定を明確に分け、実LLMのexit criteria未達を
試作コードの存在だけで完了扱いにしない。擬似console、
装飾用bit列、同じ意味のmetricの重複、実装済みと誤認させるcontrol/stego mockは置かない。

## 9. implementation timing

Phase 0〜2ではprogress viewerを先行配置し、完了条件、source artifact、payload
round-trip sampleだけを表示する。これはPhase 11の完了を意味しない。Phase 1～5でprivate
experiment recordとpublic sample export schemaをCLI/JSONとして育て、Phase 9のmetricsが
安定した後にcontrol/stego比較を完成させる。
