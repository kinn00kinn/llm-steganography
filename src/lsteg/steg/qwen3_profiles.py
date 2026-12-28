"""Frozen Japanese presets for the Qwen3 8B local pilot."""

from lsteg.model.qwen3_local import CONTEXT
from lsteg.steg.compact_cover import CoverProfile
from lsteg.steg.ollama_direct import OllamaDirectConfig, render_qwen25_raw_prompt

_NON_THINKING = "<think>\n\n</think>\n\n"

LIBRARY = CoverProfile(
    "qwen3-library-v1",
    render_qwen25_raw_prompt(
        "あなたは日本語で暮らしの随筆を書く作家です。素直な言葉を使い、短めの文を重ねて、"
        "具体的な場面を描きます。抽象的な感想や教訓でまとめず、常体で書きます。",
        "近所の図書館で雨の午後を過ごした話を、静かな一人称の随筆にしてください。"
        "雨の日が好きな理由、いつも選ぶ席、本棚の間を歩いて出会った一冊、その本を"
        "読みながら思い出した旅の風景、帰り道の様子を順を追って詳しく。"
        "本文のみ、日本語で。 /no_think",
        assistant_prefix=_NON_THINKING,
    ),
    "雨の日の図書館が好きだ。",
    OllamaDirectConfig(temperature=1.23, top_p=0.99, num_ctx=CONTEXT),
)

CAMPUS = CoverProfile(
    "qwen3-campus-v1",
    render_qwen25_raw_prompt(
        "自然な現代日本語の一人称の日常文を書く。設定、時刻、場所を保ち、"
        "普通の出来事だけを具体的に描写する。恋愛、身体接触、過去回想、"
        "新しい登場人物を勝手に追加しない。",
        "大学の研究室で過ごした一日の記録を、具体的な出来事を一つずつ思い出しながら、"
        "時系列で詳しく書いてください。午前の実験の片付け、友人と食堂まで歩いたときの"
        "会話、献立選び、食事、帰り道、午後の研究室の作業、夕方の帰宅まで丁寧に"
        "描いてください。本文のみ、日本語で。 /no_think",
        assistant_prefix=_NON_THINKING,
    ),
    "正午が近づいたころ、私は大学の研究室で午前中の作業を続けていた。",
    OllamaDirectConfig(temperature=1.17, top_p=0.99, num_ctx=CONTEXT),
)
