from lsteg.reporting.cover_review import review_cover


def test_review_prioritizes_shape_then_repetition_then_length() -> None:
    good = review_cover("「本だ。」")
    longer = review_cover("窓辺に本を置いた。")
    repeated = review_cover("窓辺に本を置いた。\n窓辺に本を置いた。")
    broken = review_cover("」本だ。「")
    assert good.balanced_quotes and good.complete_ending
    assert not broken.balanced_quotes
    assert repeated.characters == 19
    assert repeated.repeated_windows == 2
    assert good.review_order < longer.review_order < repeated.review_order < broken.review_order


def test_closing_quotes_must_match_in_order() -> None:
    assert not review_cover("「『本。」』").balanced_quotes
    assert not review_cover("「本。").balanced_quotes
    assert not review_cover("続きは").complete_ending
