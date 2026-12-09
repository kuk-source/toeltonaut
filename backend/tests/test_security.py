"""Sprint 3 (R3.1): Admin-/Besitzer-Prüfung, Upload-Grenze."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app.auth import get_current_user
from app.main import _require_owner, app

ADMIN_ROUTES = [
    ("delete", "/api/admin/reset"),
    ("get", "/api/admin/backup/full"),
    ("get", "/api/admin/backup/learned"),
    ("get", "/api/training/export-bulk"),
    ("post", "/api/training/start"),
    ("post", "/api/training/activate/1"),
]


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
