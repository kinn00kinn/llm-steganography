"""Allowlisted examples for the local sender. Keep the receiver independent."""

# ruff: noqa: RUF001  Preserve the original public samples verbatim.

from __future__ import annotations

_LONG = (
    "新潟にいくしかないってことでしょ？はい。長袖がいります。そんな暇ないです。お願い"
    "します、長袖を取りに行かせてください。そんな暇ないです、すぐに向かいましょう。じ"
    "ゃあユニクロ寄ってください。いやそんな暇はないです。"
)
SAMPLES = {
    "6": "ゴイゴイスー",
    "9": "スーを差し上げます",
    "19": "なんで俺がこんな暗号を解かなあかんねん",
    "37": "クソ！腹立つな！もうええ加減にせえよ！オレ、せめて血の通った会話がしたい！",
    "48": (
        "おい、みなみかわ。ちょっと来てくれ。さっきまで喋ってた人が、"
        "また死んでんねんけど！なんなんこれ！"
    ),
    "100": _LONG[:100],
    "tail": _LONG[100:],
}
