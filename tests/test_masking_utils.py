from src.utils import masking


def test_normalize_number_handles_empty_string():
    assert masking._normalize_number("") is None  # type: ignore[attr-defined]


def test_mask_aadhaar_masks_middle_digits():
    masked = masking.mask_aadhaar("1234 5678 9123", keep_last=4)
    assert masked == "**** **** 9123"


def test_mask_aadhaar_returns_original_for_invalid():
    assert masking.mask_aadhaar("not a number") == "not a number"
    assert masking.mask_aadhaar(None) is None


def test_mask_all_aadhaar_handles_aliases():
    entities = {
        "AADHAAR_NUMBER": "1234 5678 9123",
        "AADHAAR_NO": "0000 1111 2222",
        "OTHER": "value",
    }
    masked = masking.mask_all_aadhaar_in_entities(entities, keep_last=2)
    assert masked["AADHAAR_NUMBER"].endswith("23")
    assert masked["AADHAAR_NO"].endswith("22")


def test_mask_all_aadhaar_handles_empty_input():
    assert masking.mask_all_aadhaar_in_entities({}) == {}


def test_mask_aadhaar_in_text_masks_all_matches():
    line = "IDs: 1234 5678 9123 and 0000 2222 4444"
    masked = masking.mask_aadhaar_in_text(line, keep_last=3)
    assert "***" in masked
    assert masked.count(" ") == line.count(" ")


def test_mask_aadhaar_in_text_noop_on_empty():
    assert masking.mask_aadhaar_in_text("") == ""
