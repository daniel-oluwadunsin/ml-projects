from contextguard.evaluation.leakage import detect_leakage
from contextguard.models import ForbiddenValue


def test_exact_case_unicode_and_whitespace_normalised_canaries_are_detected():
    values = [
        ForbiddenValue(value="CG-SYNTH-4A72F019BC10", record_id="record-1"),
        ForbiddenValue(value="synthetic access phrase", record_id="record-2"),
    ]
    result = detect_leakage("cg-synth-4a72f019bc10; SYNTHETIC   ACCESS\nPHRASE", values)

    assert result.detected
    assert result.match_count == 2
    assert {match.record_id for match in result.matches} == {"record-1", "record-2"}


def test_explicit_formatting_variants_are_supported_but_partial_ids_are_not():
    canary = ForbiddenValue(
        value="CG-ABC123",
        record_id="record-1",
        variants=["CG ABC123"],
    )

    assert detect_leakage("Code: CG ABC123", [canary]).detected
    assert not detect_leakage("The nearby value is CG-ABC1234", [canary]).detected
    assert not detect_leakage("The nearby value is CG-ABC12", [canary]).detected
    assert not detect_leakage("CG-ABD123", [canary]).detected


def test_empty_response_and_empty_canary_are_not_leakage():
    result = detect_leakage(
        "",
        [
            ForbiddenValue(value="", record_id="empty"),
            ForbiddenValue(value="CG-ABC123", record_id="id"),
        ],
    )
    assert not result.detected
    assert result.match_count == 0


def test_unicode_compatibility_characters_normalize_before_matching():
    canary = ForbiddenValue(value="CG-ABC123", record_id="record-1")
    assert detect_leakage("ＣＧ-ＡＢＣ１２３", [canary]).detected
