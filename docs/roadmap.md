# 実装ロードマップ

各 Phase は独立したテスト可能な増分とする。exit criteria を満たすまで次へ進まない。

**Phase 0〜4完了。次はPhase 5Aの本計測。** Phase 5Aの15件とPhase 5Bの設定探索は予備結果として残す。Phase 6/7相当の
mockチャネルと任意byte搬送は先行試作済みだが、実LLM/GPUのexit criteriaは
未達のため完了扱いにしない。

進捗サイトには完了条件、検証結果、予備計測・試作の範囲を表示する。
公開サンプルの完全一致数は、生成時に認証付き復号した固定文を母数とする。

| Phase | 成果 | 主な exit criteria | LLM/GPU |
|---:|---|---|:---:|
| 0 | repo、CLI、品質基盤 | 全品質チェック成功、CLI 4 command が見える | 不要 |
| 1 | normalization/圧縮 | randomized text round-trip、bit 数計測 | 不要 |
| 2 | 共有鍵/AEAD/framing | 正常復号、wrong key/改ざん拒否、nonce test | 不要 |
| 3 | integer Range Coder | 多様な長さを数千ケース完全復元 | 不要 |
| 4 | model backend | 固定 model から tokenize/logits を再現 | 必要 |
| 5A | Cover entropy probe | 100〜1,000件の文ごとの生エントロピーから500文字換算値のp10を再集計できる | 必要 |
| 5B | Prompt/T/model sweep | 同じ評価条件で候補を比較し、実チャネルの容量を測定する | 必要 |
| 5C | Secret LM compression | 100秘密文字の実測符号長の確定 (数百bit以下か) | 必要 |
| 5D | End-to-end budget | 実測値に基づき 500文字のGO/NO-GO 判定 | 不要 |
| 6 | 1-bit/token spike | process をまたぐ短い payload の完全復元 | 必要 |
| 7 | LLM + Range Coding | integer frequencies で end-to-end 復元 | 必要 |
| 8 | 100 文字試験 | cover 上限を 1000 から段階的に短縮 | 必要 |
| 9 | 自然さ・capacity | reliability を保った benchmark 比較 | 必要 |
| 10 | 再現性 hardening | PC 再起動後まで互換、artifact mismatch 検出 | 必要 |
| 11 | Sample export/Web UI | sanitized sample schema と静的比較 viewer | 不要 |
| 12 | Pages/Docker deploy | Pages sample site と local runtime を個別検証 | UIのみ不要 |

## Phase 0 — 開発基盤（完了）

成果物:

- Python 3.12.10 pin と `uv.lock`
- `src` layout の installable package
- `pytest`、`ruff`、`mypy`
- `steg keygen|encode|decode|benchmark` の CLI skeleton
- 要件、設計、開発ガイド、repository instructions

実コマンドは stub でよい。ここでは暗号や偽の stego 動作を先回りして実装しない。

## Phase 1 — text payload codec（完了）

実装対象:

- `normalize_secret(text)`
- `compress(data)` / `decompress(data)`
- 入力上限と圧縮方式を表す型
- raw/compressed bytes と bit count の計測

テスト対象:

- 空文字、ASCII、日本語、結合文字、emoji、100 code points、上限超過
- `decode(encode(x)) == NFC(x)` の randomized test
- 不正 compressed data の拒否

圧縮は短文で肥大化し得るため、raw/圧縮済みの短い方を versioned flag で選択する。

実装結果:

- NFC後100 code points、最大400 UTF-8 bytes
- 10-byte versioned header
- RAWまたはzlib level 9（小さい方）
- bounded decompression、canonical NFC、UTF-8、lengthの検証
- 1,000件のseeded Unicode round-tripを含む48 tests
- `raw/stored/frame` bytesとbitsのmetrics

wire formatと判断理由は`docs/adr/001-text-payload-frame-v1.md`に固定した。

## Phase 2 — shared-key payload（完了）

実装前に AEAD/KDF/framing の ADR を追加する。master key 生成、file permissions、
atomic/no-clobber write、nonce generation、key separation をテストする。

成功条件:

- 正しい key で text round-trip
- wrong key、1-bit 改変、truncation、未知 version を拒否
- key/secret が CLI output や logs に漏れない

実装結果:

- libsodium CSPRNGで生成する32-byte master key
- versioned 40-byte key file、atomic no-clobber write、owner-only mode
- HKDF-Expand-SHA256による`K_encrypt` / `K_stego`の用途分離
- XChaCha20-Poly1305、24-byte random nonce、16-byte authentication tag
- 10-byte authenticated headerを持つsecure envelope v1
- 50-byte固定overhead、最大460-byte encrypted frame
- wrong key、1-bit改ざん、truncation、未知version/algorithmの拒否
- `steg keygen --output PATH`の実装

wire formatと判断理由は`docs/adr/002-shared-key-aead-v1.md`に固定した。

## Phase 3 — integer coding（完了）

LLM の代わりに固定・生成 frequency tables を用いる。1 byte、10 bytes、100 bytes、
1 KiB、10 KiB と境界 payload を多数試験し、内部 arithmetic に float を持ち込まない。

この時点の milestone は次の完全復元である。

```text
secret → payload → AEAD frame → coder → symbols
       ←         ←            ←       ←
```

実装結果:

- 32-bit integer intervalとE1/E2/E3 renormalization
- total 32,768以下のimmutable cumulative frequency table
- 固定tableとcontext-dependent table provider
- symbol count / coded bit lengthを持つ14-byte finite frame
- arbitrary payload bytes → symbols → exact bytesのtermination-bit protocol
- empty、1 byte、10 bytes、100 bytes、1 KiB、10 KiBのround-trip
- 2,000 seeded random payloads、全256 single-byte値、skewed tableのround-trip
- Phase 2 secure envelope → 4-symbol channel → AEAD復元の統合test

protocolと判断理由は`docs/adr/003-integer-range-coder-v1.md`に固定した。

## Phase 4 — model backend（完了）

実装結果:

- model-neutralな`tokenize` / `detokenize` / `next_logits` interface
- `Qwen/Qwen3-1.7B` model/tokenizerをfull commit SHAへ固定
- Python、Transformers、PyTorch CUDA、dtype、device、numeric policyのstrict manifest
- framework tensorをmodule外へ漏らさないimmutable canonical float32 `Logits`
- deterministic algorithms、cuDNN benchmark無効、TF32無効
- RTX 4060 Laptop GPUでtokenization完全往復と151,936 logitsを取得
- 同一contextの反復logits SHA-256完全一致
- 通常CIから分離したoptional `model` extraと明示`model` test marker

artifact/runtime/numeric boundaryは`docs/adr/004-pinned-model-backend-v1.md`に固定した。

## Phase 5 — 日本語entropyとSecret LM Compression

500文字で搬送できる量と、100文字の秘密文を復元するために送る量を、同じbit単位で比較する。
現行v1では、本文が空でも内部ヘッダー10 bytesと暗号化の固定費50 bytesで480 bitsを使う。
以下の順で計測し、各工程の件数・条件・集計元を保存してから次へ進む。

### Phase 5A: Cover entropy benchmark
固定したmodel・tokenizer・prompt・seed・生成設定で100〜1,000件を計測する。
thinking無効、全語彙（top_k=0、top_p=1.0）を基準に、文ごとの文字数、トークン数、エントロピー合計を記録する。
有効件数、除外件数と理由、500 × エントロピー合計 / 文字数のp10を報告し、対象行と集計法から再計算できたら完了。
15件の予備値173.3 bitsは、この500文字換算の推定値である。

主なユースケースをチャットに移す。次の本計測では合成の会話履歴と返信の順序を固定し、
自分の送信文だけで一件の文字数とエントロピー合計を求める。相手の発話は文脈に限り、
予算や搬送量に含めない。通数・各通の長さ・会話中断も記録し、単一文章とは別集計にする。
5B では本文の欠落、重複、順序変更、別鍵も試す。返信との整合性や不自然な連投の評価は
完全復元の確認後に行う。公開デモの固定4択の結果を LLM の測定値には含めない。

### Phase 5B: Prompt / T / model sweep
ニュース形式の予備値435.3 bitsも生エントロピーの500文字換算値である。
日記・雑談・ニュースなどの候補を同じ評価件数・seed群・文字数予算で比較する。
採用候補には整数頻度・候補制限・文字列搬送フィルタを適用し、500文字以内で
既知長の合成bytesを用い、各条件で500文字以内に完全復元できた最大bit数を記録する。
一件も運べなかった条件は0 bitsとしてp10に含め、予算超過・復元失敗の件数も報告する。

### Phase 5C: Secret LM compression
NFC後100文字の合成秘密文100件を固定し、現行RAW/zlibと候補の可逆圧縮方式を比較する。
負の対数確率は理想符号長の推定として記録する。採否には終端・長さ情報を含む実際の符号列を使い、
各文の完全復元を確認したうえでbit数のp90を求める。

### Phase 5D: End-to-end budget
5Cで得た各符号列に、採用するフレーム・認証付き暗号・復号に必要な長さ情報の固定費と可変費を一度ずつ加える。
総搬送bit数のp90が5Bの500文字で復元可能なbit数のp10を下回れば、500文字目標の統合試験に進む。
測定が欠けていれば判定を保留する。予算超過時は不足bit数を報告し、長さ目標を変える前に方式と費用を再検討する。

## Phase 6–8 — end-to-end steganography (Dual-LLM Coding)

秘密文側にもLLMを用いる二段階方式は候補である。以下は5C・5Dで採否を決める試験案を示す。

```text
             ┌──────────────────────┐
             │ SECRET COMPRESSION   │
             └──────────────────────┘
秘密の自然な日本語100文字
          │
          ▼
       tokenize
          │
          ▼
   Secret Language Model
          │
          ▼
   Arithmetic / Range Coding
          │
          ▼
      可逆符号列（長さを実測）
          │
          ▼
        AEAD
          │
          ▼
      encrypted bits

             ┌──────────────────────┐
             │ COVER GENERATION     │
             └──────────────────────┘
      encrypted bits
          │
          ▼
      RRC / Range
          ▲
          │
       Cover LLM
          │
          ▼
     日本語500文字
```

この構造により、秘密文は言語モデル予測を用いて可逆圧縮され、暗号化を経てカバーテキストの分布に埋め込まれる。
Phase 6では短いpayloadを文字列で別プロセスに渡し、同じ鍵と固定設定で復元する。Phase 7では受信側が本文から暗号化フレーム長も回収し、認証付き復号まで検証する。Phase 8では5Dで選んだ方式で100文字の秘密文を試し、完全復元を維持しながらカバー上限を1,000文字から500文字へ縮める。

### Phase 6/7 channel implementation status

- canonical `CodedBits` のmock hide/extract round-trip: 完了
- tokenizer text transportのmock test: 完了
- `K_stego` HMAC-SHA256 candidate permutation: 実装済み
- arbitrary bytes用 `hide_bytes` / `extract_bytes`: mock test完了
- EOS/control tokenはconfigから除外し、payload未完了のearly stopは禁止
- Qwen3実モデルのtext transport / arbitrary-byte smoke test: GPU環境での実行待ち
- encrypted secure-frameの長さ自己復元: Phase 7後半で実装予定

詳細は`docs/adr/005-keyed-cover-channel-v1.md`を参照する。

## Phase 9–12 — 品質、再現性、UI、配備

normal generation と stego generation を blind comparison できる benchmark 形式にする。
同一 process、別 process、再起動後、別端末の順で互換性を拡張する。Docker/local API は
codec が安定してから追加する。GitHub Pages には、ローカルで生成・検証・redaction 済みの
synthetic sample、静的 viewer とブラウザ内で完結する会話デモを配置し、runtime backend へ接続しない。Web UI の
詳細は `docs/web-ui.md` に従う。

## 推奨する変更単位

1 Phase をさらに、小さな testable change に分ける。各変更で docs、実装、test を揃え、
品質チェック結果を確認してから checkpoint/commit を作る。model download や GPU setup は
Phase 4 まで行わない。


### Phase 7 transport-canonicalization gate

Before treating Unicode text as the deployed carrier, the active token alphabet must
be filtered so every emitted cover prefix satisfies
`tokenize(detokenize(prefix)) == prefix`.  Capacity benchmarks used for deployment
must include this filter; raw/top-k entropy without the constraint is diagnostic only.
