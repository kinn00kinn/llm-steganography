from __future__ import annotations

import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path
from typing import cast

from lsteg.payload import decode_text_payload
from lsteg.reporting.phase_results import (
    DEFAULT_OUTPUT,
    PHASE_FIVE_COMMIT,
    PHASE_FOUR_COMMIT,
    PHASE_ONE_COMMIT,
    PHASE_RESEARCH_COMMIT,
    PHASE_THREE_COMMIT,
    PHASE_TWO_COMMIT,
    PHASE_ZERO_COMMIT,
    JsonObject,
    JsonValue,
    build_document,
    render_document,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _objects(value: JsonValue) -> Iterator[JsonObject]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _objects(child)
    elif isinstance(value, list):
        for child in value:
            yield from _objects(child)


def _strings(value: JsonValue) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def test_committed_phase_results_match_generator() -> None:
    assert DEFAULT_OUTPUT.read_text(encoding="utf-8") == render_document()


def test_phase_statuses_are_contiguous_and_honest() -> None:
    document = build_document()
    phases = cast(list[JsonObject], document["phases"])
    expected_ids = [0, 1, 2, 3, 4, "5A", "5B", "5C", "5D", 6, 7, 8, 9, 10, 11, 12]
    assert [phase["id"] for phase in phases] == expected_ids
    assert [phase["status"] for phase in phases] == [
        "completed",
        "completed",
        "completed",
        "completed",
        "completed",
        "next",
        "research",
        "planned",
        "planned",
        "research",
        "research",
        "planned",
        "planned",
        "planned",
        "planned",
        "planned",
    ]
    assert phases[0]["commit"] == PHASE_ZERO_COMMIT
    assert phases[1]["commit"] == PHASE_ONE_COMMIT
    assert phases[2]["commit"] == PHASE_TWO_COMMIT
    assert phases[3]["commit"] == PHASE_THREE_COMMIT
    assert phases[4]["commit"] == PHASE_FOUR_COMMIT
    assert phases[5]["commit"] == PHASE_FIVE_COMMIT
    assert phases[6]["commit"] == PHASE_FIVE_COMMIT
    assert phases[9]["commit"] == PHASE_RESEARCH_COMMIT
    assert phases[10]["commit"] == PHASE_RESEARCH_COMMIT

    project = cast(JsonObject, document["project"])
    completed = [phase for phase in phases if phase["status"] == "completed"]
    assert project["last_completed_phase"] == completed[-1]["id"] == 4
    assert [p["id"] for p in phases if p["status"] == "next"] == [project["next_phase"]] == ["5A"]
    assert cast(JsonObject, document["summary"])["completed_phases"] == len(completed)


def test_completed_phase_artifacts_exist_and_link_to_fixed_commits() -> None:
    document = build_document()
    phases = cast(list[JsonObject], document["phases"])

    evidenced_phases = [
        phase
        for phase in phases
        if phase["status"] in {"completed", "research"} or phase.get("commit")
    ]
    for phase in evidenced_phases:
        commit = cast(str, phase["commit"])
        artifacts = cast(list[JsonObject], phase["artifacts"])
        assert artifacts
        for artifact in artifacts:
            path = cast(str, artifact["path"])
            url = cast(str, artifact["url"])
            assert (PROJECT_ROOT / path).is_file()
            assert f"/blob/{commit}/{path}" in url


def test_every_public_sample_is_an_exact_decodable_round_trip() -> None:
    document = build_document()
    samples = cast(list[JsonObject], document["samples"])

    assert len(samples) == 5
    summary = cast(JsonObject, document["summary"])
    assert summary["public_samples"] == len(samples)
    assert summary["exact_public_samples"] == sum(s["exact_match"] is True for s in samples)
    for sample in samples:
        assert isinstance(sample["description"], str)
        assert sample["description"]
        frame = bytes.fromhex(cast(str, sample["frame_hex"]))
        restored = decode_text_payload(frame)
        assert restored == sample["normalized_text"]
        assert sample["restored_text"] == sample["normalized_text"]
        assert sample["exact_match"] is True
        assert len(frame) == cast(JsonObject, sample["metrics"])["frame_bytes"]
        secure_metrics = cast(JsonObject, sample["secure_metrics"])
        assert secure_metrics["algorithm"] == "XChaCha20-Poly1305"
        assert secure_metrics["authenticated"] is True
        assert secure_metrics["overhead_bytes"] == 50


def test_publication_mode_has_no_runtime_or_real_secrets() -> None:
    document = build_document()
    publication = cast(JsonObject, document["publication"])

    assert publication == {
        "mode": "static_pre_generated_samples",
        "runtime_api": False,
        "accepts_user_input": False,
        "contains_real_secrets": False,
    }

    forbidden_keys = {
        "key",
        "key_hex",
        "master_key",
        "nonce",
        "private_endpoint",
        "environment",
    }
    for item in _objects(document):
        assert forbidden_keys.isdisjoint(item)

    forbidden_fragments = ("C:\\Users\\", "/home/", "BEGIN PRIVATE KEY", "LSTEG_MASTER_KEY")
    for value in _strings(document):
        assert not any(fragment in value for fragment in forbidden_fragments)


def test_unvalidated_cover_comparison_does_not_publish_misleading_samples() -> None:
    document = build_document()
    comparison = cast(JsonObject, document["comparison"])

    assert comparison["status"] == "not_validated"
    assert "control_text" not in comparison
    assert "stego_text" not in comparison
    assert "極めて自然" not in "".join(_strings(document))


def test_static_site_references_only_committed_same_origin_assets() -> None:
    html = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
    javascript = (PROJECT_ROOT / "pages" / "site.js").read_text(encoding="utf-8")
    css_revision = sha256((PROJECT_ROOT / "pages" / "site.css").read_bytes()).hexdigest()[:12]
    js_revision = sha256((PROJECT_ROOT / "pages" / "site.js").read_bytes()).hexdigest()[:12]

    assert f"./pages/site.css?v={css_revision}" in html
    assert f"./pages/site.js?v={js_revision}" in html
    assert "./pages/data/phase-results.json" in html
    assert "script-src 'self' https://static.cloudflareinsights.com" in html
    assert "connect-src 'self'" in html
    assert "./pages/data/phase-results.json" in javascript
    assert "fetch(RESULTS_URL" in javascript
    assert "https://" not in javascript
    assert b"\x00" not in (PROJECT_ROOT / "pages" / "site.css").read_bytes()


def test_static_site_prioritizes_current_results_and_progressive_disclosure() -> None:
    html = (PROJECT_ROOT / "index.html").read_text(encoding="utf-8")
    javascript = (PROJECT_ROOT / "pages" / "site.js").read_text(encoding="utf-8")

    document = build_document()
    summary = cast(JsonObject, document["summary"])
    phases = cast(list[JsonObject], document["phases"])
    current = next(phase for phase in phases if phase["status"] == "next")
    assert f"{summary['completed_phases']}工程が完了" in html
    assert f"次は Phase {current['id']}" in html
    assert "予備計測15件" in html and "予備計測15件" in str(current["summary"])
    assert 'id="phase-list"' in html and "phases.map(phaseRow)" in javascript
    assert "phase.exit_criterion" in javascript and "phase.artifacts" in javascript
    assert "先行試作" in javascript and "innerHTML" not in javascript
    assert html.index('id="results"') < html.index('id="chat"') < html.index('id="phases"')
    assert "100文字の目標は未達" in html
    assert "189" in html and "約195" in html
    assert "1,048ビット" in html and "約2.10ビット" in html
    assert 'href="./records.html#kamakura"' in html
    assert 'id="pilot"' not in html and 'id="brief-chat"' not in html
    assert "<form" not in html and "<input" not in html


def test_json_artifact_is_valid_utf8_json() -> None:
    parsed = json.loads(DEFAULT_OUTPUT.read_text(encoding="utf-8"))
    assert parsed == build_document()


def test_pilot_counts_are_aggregate_only_and_distinct_from_public_samples() -> None:
    document = build_document()
    pilot = cast(JsonObject, document["qwen3_pilot"])
    assert set(pilot) == {
        "model",
        "source_commit",
        "method_url",
        "generated",
        "screened_out",
        "exact_cover_lengths",
        "selected_characters",
        "transport_bits",
        "rejected_cases_per_cover",
    }
    lengths = cast(list[int], pilot["exact_cover_lengths"])
    assert lengths == [490, 590]
    assert pilot["generated"] == 6
    assert pilot["screened_out"] == 4
    assert len(lengths) + cast(int, pilot["screened_out"]) == pilot["generated"]
    assert pilot["selected_characters"] == min(lengths)
    assert pilot["model"] == "Qwen3 8B (Q4_K_M)"
    assert pilot["transport_bits"] == 448
    assert pilot["rejected_cases_per_cover"] == 4
    assert cast(JsonObject, document["comparison"])["status"] == "not_validated"
    assert cast(JsonObject, document["summary"])["public_samples"] == 5
    html = (PROJECT_ROOT / "records.html").read_text(encoding="utf8")
    section = html.split('id="pilot"', 1)[1].split("</section>", 1)[0]
    assert f"{pilot['selected_characters']}字の文章から8文字を復元" in section
    assert f"{pilot['transport_bits']}ビット" in section
    assert f"<strong>{pilot['generated']}案</strong>" in section
    assert f"{pilot['screened_out']}案を除外" in section
    assert f"<strong>{len(lengths)}案とも一致</strong>" in section
    assert all(f"{length}字" in section for length in lengths)
    assert f"{pilot['rejected_cases_per_cover']}条件" in section
    assert cast(str, pilot["method_url"]) in section
    assert f"/blob/{pilot['source_commit']}/docs/qwen3-pilot.md" in section
    assert "成功率は測定していません" in section
