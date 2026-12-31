# Security policy

## Scope

この repository は研究開発段階であり、現時点の release や generated cover text を
機密通信の保証された手段として扱わないでください。暗号 payload が完成した後も、
steganographic detectability は別途評価が必要です。

## Reporting

key disclosure、plaintext disclosure、authentication bypass、nonce reuse、decoder の
resource exhaustion、dependency compromise につながる問題を発見した場合、秘密情報や
再利用可能な key を public issue に載せないでください。

GitHub の Private vulnerability reporting が repository で有効な場合はそれを使用する。
未設定の場合は、再現用の無害な synthetic data だけで public issue を作り、機密な詳細を
送る手段の案内を待ってください。

## Handling test data

- 実在する password、token、個人情報を secret text の sample に使わない。
- key file、`.env`、raw experiment artifact を commit しない。
- GitHub Pages は自由入力や runtime API 接続を持たず、公開用の架空の固定文だけを扱う。
  会話デモは生成ごとに一時鍵を作り、端末内で検証する。鍵の保存や送信は行わない。
- ローカル版で保存した `.txt` と `.key` は別々に管理する。原文と鍵はループバック上で処理し、公開ページには渡さない。受信後に保存するメモは平文なので、保存先やクラウド同期の設定に注意する。
- sample publish 前に key、private input、内部 path、不要な metadata の redaction を検証する。
