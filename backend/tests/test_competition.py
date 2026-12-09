"""Wettkampf-Kontext beim Upload (R4.4): Disziplin und Runde werden geprüft."""
import pytest

from app.disciplines import DISCIPLINES, OUT_OF_GAIT_CAP, ROUNDS, normalize_discipline, normalize_round


def _upload(client, **fields):
    return client.post(
        "/api/upload",
        files={"file": ("clip.mp4", b"\x00" * 16, "video/mp4")},
        data=fields,
    )


@pytest.mark.parametrize("fields,detail", [
    ({"discipline": "T9"}, "Unbekannte Disziplin"),
    ({"discipline": "T1", "competition_round": "halbfinale"}, "Unbekannte Runde"),
])
def test_upload_rejects_unknown_context(client, fields, detail):
    res = _upload(client, **fields)
    assert res.status_code == 400
    assert detail in res.json()["detail"]


def test_normalization():
    assert normalize_discipline(" t1 ") == "T1"
    assert normalize_discipline("") is None
    assert normalize_round("Finale") == "finale"
    assert normalize_round("  ") is None


def test_catalogue_and_caps():
    assert {"T1", "T2", "F1", "V1", "PP1"} <= set(DISCIPLINES)
    assert set(OUT_OF_GAIT_CAP) == set(ROUNDS)
    assert OUT_OF_GAIT_CAP["vorlauf"] == 6.5 and OUT_OF_GAIT_CAP["finale"] == 7.5
