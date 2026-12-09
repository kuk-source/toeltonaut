"""Sprint 3 (R3.1): Admin-/Besitzer-Prüfung, Upload-Grenze."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.auth import get_current_user
from app.core import _require_owner
from app.main import app

ADMIN_ROUTES = [
    ("delete", "/api/admin/reset"),
    ("get", "/api/admin/backup/full"),
    ("get", "/api/admin/backup/learned"),
    ("get", "/api/training/export-bulk"),
]


@pytest.mark.parametrize("method, path", [("post", "/api/training/start"),
                                          ("post", "/api/training/activate/1"),
                                          ("get", "/api/training/jobs")])
def test_training_pipeline_removed(client, method, path):
    """Fine-Tuning wurde entfernt (Review W6/W7) – die Endpunkte gibt es nicht mehr."""
    assert getattr(client, method)(path).status_code in (404, 405)


@pytest.mark.parametrize("method, path", ADMIN_ROUTES)
def test_admin_routes_need_login(client, method, path):
    assert getattr(client, method)(path).status_code == 401


@pytest.mark.parametrize("method, path", ADMIN_ROUTES)
def test_admin_routes_reject_normal_user(client, method, path):
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id=7, email="x@y.z")
    try:
        assert getattr(client, method)(path).status_code == 403
    finally:
        app.dependency_overrides.pop(get_current_user, None)


def test_upload_rejected_by_content_length(client):
    res = client.post("/api/upload", content=b"x", headers={
        "content-length": str(10 ** 13), "content-type": "multipart/form-data; boundary=b"})
    assert res.status_code == 413


def _db_with_owner(owner):
    result = MagicMock()
    result.scalar_one_or_none.return_value = owner
    db = AsyncMock()
    db.execute = AsyncMock(return_value=result)
    return db


def test_owner_guard():
    job = "00000000-0000-0000-0000-000000000001"
    run = asyncio.run
    run(_require_owner(job, None, _db_with_owner(None)))                    # anonymes Video: offen
    run(_require_owner(job, SimpleNamespace(id=5, email="a"), _db_with_owner(5)))  # Besitzer
    with pytest.raises(HTTPException) as e:
        run(_require_owner(job, None, _db_with_owner(5)))
    assert e.value.status_code == 401
    with pytest.raises(HTTPException) as e:
        run(_require_owner(job, SimpleNamespace(id=6, email="b"), _db_with_owner(5)))
    assert e.value.status_code == 403


def test_password_hash_roundtrip_and_limits():
    from app.auth import MAX_PASSWORD_BYTES, hash_password, verify_password
    h = hash_password("korrektes-pferd-tölt")
    assert verify_password("korrektes-pferd-tölt", h)
    assert not verify_password("falsch", h)
    assert not verify_password("x" * 100, h)          # zu lang → False statt Fehler
    with pytest.raises(ValueError):
        hash_password("ä" * (MAX_PASSWORD_BYTES // 2 + 1))


def test_token_roundtrip_and_tamper():
    from app.auth import create_access_token, decode_token
    tok = create_access_token(3, "a@b.c")
    assert decode_token(tok)["sub"] == "3"
    with pytest.raises(HTTPException) as e:
        decode_token(tok[:-2] + ("AA" if not tok.endswith("AA") else "BB"))
    assert e.value.status_code == 401
