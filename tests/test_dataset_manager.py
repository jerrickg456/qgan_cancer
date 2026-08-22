from backend.data.dataset_manager import (
    assert_no_patient_leakage,
    assert_train_only,
    stratified_patient_split,
)
from backend.data.dataset_loader import extract_breakhis_patient_id


def _records():
    records = []
    for label, name in ((0, "benign"), (1, "malignant")):
        for patient_number in range(10):
            patient = f"{name}-{patient_number}"
            for image_number in range(2):
                records.append({
                    "path": f"/{patient}-{image_number}.png",
                    "label": label,
                    "label_name": name,
                    "subtype": "test",
                    "patient_id": patient,
                    "magnification": "200X",
                })
    return records


def test_stratified_patient_split_is_disjoint_and_deterministic():
    first = stratified_patient_split(_records(), seed=7)
    second = stratified_patient_split(_records(), seed=7)
    assert first == second
    assert_no_patient_leakage(first)
    for split in ("train", "val", "test"):
        assert {record["label"] for record in first[split]} == {0, 1}


def test_train_only_guard_accepts_train_and_rejects_validation():
    train = [{"split": "train", "patient_id": "p1"}]
    assert_train_only(train)

    try:
        assert_train_only([{"split": "val", "patient_id": "p2"}])
    except AssertionError as error:
        assert "split='train'" in str(error)
    else:
        raise AssertionError("Expected validation data to be rejected")


def test_breakhis_patient_id_keeps_the_full_identifier():
    assert (
        extract_breakhis_patient_id("SOB_B_F-14-14134-200-001.png")
        == "14-14134"
    )
    assert (
        extract_breakhis_patient_id("SOB_M_DC-14-2523-400-007.png")
        == "14-2523"
    )
