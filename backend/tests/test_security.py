"""Sprint 3 (R3.1): Admin-/Besitzer-Prüfung, Upload-Grenze."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from app import config
from app.auth import LOCAL_ADMIN_USER, get_request_user, is_local_request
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
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7, email="x@y.z")
    try:
        assert getattr(client, method)(path).status_code == 403
    finally:
        app.dependency_overrides.pop(get_request_user, None)


# ── LOCAL_ADMIN ─────────────────────────────────────────────────────────────
# Nur GET-Routen anfragen: der Reset wäre zwar gegen die Mock-DB harmlos, bleibt
# aber aus Prinzip außen vor (Zugriffsprüfung ist für alle Routen dieselbe).
SAFE_ADMIN_ROUTES = [r for r in ADMIN_ROUTES if r[0] == "get"]


@pytest.fixture
def local_admin_on(monkeypatch):
    monkeypatch.setattr(config, "LOCAL_ADMIN", True)


def _client_from(host, headers=None):
    from fastapi.testclient import TestClient
    return TestClient(app, raise_server_exceptions=False, client=(host, 50000),
                      headers=headers or {})


@pytest.mark.parametrize("method, path", ADMIN_ROUTES)
def test_admin_routes_without_local_admin_need_login_even_from_localhost(client, method, path):
    assert config.LOCAL_ADMIN is False                 # Standard im Code
    c = _client_from("127.0.0.1")
    assert getattr(c, method)(path).status_code == 401


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "172.18.0.4", "172.18.0.1",
                                  "::ffff:127.0.0.1"])
@pytest.mark.parametrize("method, path", SAFE_ADMIN_ROUTES)
def test_local_admin_allows_local_addresses(client, local_admin_on, host, method, path):
    res = getattr(_client_from(host), method)(path)
    assert res.status_code not in (401, 403), res.text


@pytest.mark.parametrize("host", ["192.168.1.20", "10.0.0.5", "8.8.8.8", "testclient",
                                  "2001:db8::1"])
@pytest.mark.parametrize("method, path", ADMIN_ROUTES)
def test_local_admin_rejects_foreign_addresses(client, local_admin_on, host, method, path):
    assert getattr(_client_from(host), method)(path).status_code == 401


@pytest.mark.parametrize("method, path", ADMIN_ROUTES)
def test_local_admin_rejects_lan_browser_behind_nginx(client, local_admin_on, method, path):
    """nginx (172.x) hängt die echte Browser-Adresse an X-Forwarded-For an."""
    c = _client_from("172.18.0.4", {"X-Forwarded-For": "192.168.1.20"})
    assert getattr(c, method)(path).status_code == 401
    # gefälschter erster Eintrag ändert nichts, maßgeblich ist der letzte
    c = _client_from("172.18.0.4", {"X-Forwarded-For": "127.0.0.1, 192.168.1.20"})
    assert getattr(c, method)(path).status_code == 401


def test_local_admin_allows_host_browser_behind_nginx(client, local_admin_on):
    c = _client_from("172.18.0.4", {"X-Forwarded-For": "172.18.0.1"})
    assert c.get("/api/admin/backup/learned").status_code not in (401, 403)


def test_local_admin_ignores_stale_token_but_keeps_valid_token_rules(client, local_admin_on):
    c = _client_from("127.0.0.1", {"Authorization": "Bearer kaputt"})
    assert c.get("/api/admin/backup/learned").status_code not in (401, 403)
    # gültiger Token eines Nicht-Admins: bisheriges Verhalten (403), kein lokaler Admin
    app.dependency_overrides[get_request_user] = lambda: SimpleNamespace(id=7, email="x@y.z")
    try:
        assert _client_from("127.0.0.1").get("/api/admin/backup/learned").status_code == 403
    finally:
        app.dependency_overrides.pop(get_request_user, None)


def test_stale_token_without_local_admin_is_401(client):
    c = _client_from("127.0.0.1", {"Authorization": "Bearer kaputt"})
    assert c.get("/api/admin/backup/learned").status_code == 401


def test_admin_access_endpoint(client, monkeypatch):
    res = _client_from("127.0.0.1").get("/api/admin/access").json()
    assert res == {"is_admin": False, "mode": "none", "local_admin_enabled": False}
    monkeypatch.setattr(config, "LOCAL_ADMIN", True)
    res = _client_from("127.0.0.1").get("/api/admin/access").json()
    assert res == {"is_admin": True, "mode": "local", "local_admin_enabled": True}
    res = _client_from("192.168.1.20").get("/api/admin/access").json()
    assert res["is_admin"] is False and res["mode"] == "none"


def test_is_local_request_parsing():
    def req(host, xff=None):
        return SimpleNamespace(client=SimpleNamespace(host=host) if host else None,
                               headers={"x-forwarded-for": xff} if xff else {})
    assert is_local_request(req("127.0.0.1"))
    assert is_local_request(req("172.31.255.254"))
    assert not is_local_request(req("172.32.0.1"))
    assert not is_local_request(req(None))
    assert not is_local_request(req("localhost"))     # nur IP-Literale
    assert not is_local_request(req("172.18.0.4", "kein-ip"))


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
    run(_require_owner(job, LOCAL_ADMIN_USER, _db_with_owner(5)))          # lokaler Admin: alles


@pytest.mark.parametrize("host, expected", [("127.0.0.1", 200), ("192.168.1.20", 401)])
def test_owner_guard_route_with_local_admin(client, local_admin_on, monkeypatch, host, expected):
    """Route mit _require_owner: Video gehört Konto 5, Anfrage ohne Token."""
    import app.routers.annotations as ann
    calls = {}

    async def fake_owner(job_id, user, db):
        calls["user"] = user
        if user is None:
            raise HTTPException(401, "x")
    monkeypatch.setattr(ann, "_require_owner", fake_owner)
    job = "00000000-0000-0000-0000-000000000001"
    res = _client_from(host).delete(f"/api/annotations/{job}")
    if expected == 401:
        assert res.status_code == 401 and calls["user"] is None
    else:
        assert calls["user"] is LOCAL_ADMIN_USER and res.status_code not in (401, 403)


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
