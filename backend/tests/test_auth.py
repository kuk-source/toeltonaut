"""Anmeldung + Rollen (Admin / Standardbenutzer) gegen eine echte SQLite-In-Memory-DB.

conftest ersetzt app.database durch eine Mock-Session; hier wird get_db pro Test auf eine
synchrone SQLAlchemy-Session (SQLite) mit kleinem Async-Adapter umgebogen. Nur die
Tabellen users + videos werden angelegt (JSONB als JSON kompiliert).
"""
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app import config
from app.auth import SESSION_COOKIE, create_access_token, hash_password
from app.database import get_db
from app.db_models import Base, User, Video
from app.main import app


@compiles(JSONB, "sqlite")
def _jsonb_sqlite(_type, _compiler, **_kw):
    return "JSON"


class _AsyncAdapter:
    """Genau die AsyncSession-Methoden, die die Routen nutzen."""

    def __init__(self, s: Session):
        self.s = s

    async def execute(self, stmt, *a, **kw):
        return self.s.execute(stmt, *a, **kw)

    async def commit(self):
        self.s.commit()

    async def flush(self):
        self.s.flush()

    async def refresh(self, obj):
        self.s.refresh(obj)

    async def delete(self, obj):
        self.s.delete(obj)

    async def rollback(self):
        self.s.rollback()

    def add(self, obj):
        self.s.add(obj)


@pytest.fixture
def db(client):
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine, tables=[User.__table__, Video.__table__])
    session = Session(engine)

    async def _get_db():
        yield _AsyncAdapter(session)

    app.dependency_overrides[get_db] = _get_db
    try:
        yield session
    finally:
        app.dependency_overrides.pop(get_db, None)
        session.close()
        engine.dispose()


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(config, "AUTH_REQUIRED", True)


def _client(host="127.0.0.1"):
    return TestClient(app, raise_server_exceptions=False, client=(host, 50000))


def _user(db, email, admin=False, active=True, pw="geheim-123"):
    u = User(email=email, hashed_password=hash_password(pw), is_admin=admin, is_active=active)
    db.add(u)
    db.commit()
    return u


def _video(db, owner_id):
    job = str(uuid.uuid4())
    db.add(Video(job_id=job, filename="v.mp4", status="done", user_id=owner_id))
    db.commit()
    return job


def _as(user):
    c = _client()
    c.cookies.set(SESSION_COOKIE, create_access_token(user.id, user.email))
    return c


# ── Setup / Status ───────────────────────────────────────────────────────────

def test_setup_once_local_only_and_claims_ownerless_videos(db):
    job = _video(db, None)
    assert _client().get("/api/auth/status").json() == {
        "needs_setup": True, "auth_required": False, "user": None}
    body = {"email": "Admin@Example.org", "password": "geheim-123"}
    assert _client("192.168.1.20").post("/api/auth/setup", json=body).status_code == 403

    c = _client()
    res = c.post("/api/auth/setup", json=body)
    assert res.status_code == 200, res.text
    assert res.json()["is_admin"] is True and res.json()["email"] == "admin@example.org"
    assert SESSION_COOKIE in res.cookies
    assert "httponly" in res.headers["set-cookie"].lower()
    assert "samesite=lax" in res.headers["set-cookie"].lower()
    db.expire_all()
    assert db.get(Video, job).user_id == res.json()["id"]

    st = c.get("/api/auth/status").json()
    assert st["needs_setup"] is False and st["user"]["email"] == "admin@example.org"
    assert _client().post("/api/auth/setup", json=body).status_code == 409


# ── Login / Logout / Cookie ─────────────────────────────────────────────────

def test_login_sets_cookie_json_and_form(db):
    _user(db, "a@b.de")
    c = _client()
    res = c.post("/api/auth/login", json={"email": "A@b.de", "password": "geheim-123"})
    assert res.status_code == 200
    assert res.json()["email"] == "a@b.de" and res.json()["access_token"]
    assert c.cookies.get(SESSION_COOKIE)
    assert c.get("/api/auth/me").json()["email"] == "a@b.de"
    # altes Formular-Format
    res = _client().post("/api/auth/login", data={"username": "a@b.de", "password": "geheim-123"})
    assert res.status_code == 200
    # Logout löscht das Cookie
    res = c.post("/api/auth/logout")
    assert res.status_code == 204 and SESSION_COOKIE in res.headers["set-cookie"]
    assert c.get("/api/auth/me").status_code == 401


def test_login_wrong_password_and_inactive(db):
    _user(db, "a@b.de")
    _user(db, "weg@b.de", active=False)
    res = _client().post("/api/auth/login", json={"email": "a@b.de", "password": "falsch-123"})
    assert res.status_code == 401 and "falsch" in res.json()["detail"]
    res = _client().post("/api/auth/login", json={"email": "weg@b.de", "password": "geheim-123"})
    assert res.status_code == 401


def test_bearer_still_works(db):
    u = _user(db, "a@b.de")
    res = _client().get("/api/auth/me", headers={
        "Authorization": f"Bearer {create_access_token(u.id, u.email)}"})
    assert res.status_code == 200 and res.json()["id"] == u.id


# ── AUTH_REQUIRED ───────────────────────────────────────────────────────────

def test_auth_required_blocks_and_cookie_opens_frame(db, auth_on):
    u = _user(db, "a@b.de")
    job = _video(db, u.id)
    anon = _client()
    for path in ("/api/videos", "/api/stats", f"/api/frame/{job}/0", f"/api/status/{job}",
                 "/api/auth/me", "/api/admin/users"):
        res = anon.get(path)
        assert res.status_code == 401, path
        assert res.json() == {"detail": "Anmeldung erforderlich"}
    res = _as(u).get(f"/api/frame/{job}/0")
    assert res.status_code not in (401, 403)          # Zugriff ok (Bild fehlt im Test → 404)


def test_auth_required_whitelist(db, auth_on):
    c = _client()
    assert c.get("/api/auth/status").status_code == 200
    assert c.get("/api/auth/status").json()["auth_required"] is True
    assert c.get("/health").status_code == 200
    assert c.get("/openapi.json").status_code == 200
    assert c.get("/api/docs").status_code == 200
    assert c.post("/api/auth/logout").status_code == 204
    assert c.post("/api/auth/login", json={"email": "x@y.de", "password": "12345678"}
                  ).status_code == 401              # erreichbar, nur falsche Daten


def test_auth_required_deactivated_user_locked_out(db, auth_on):
    u = _user(db, "a@b.de", active=False)
    assert _as(u).get("/api/videos").status_code == 401


def test_local_admin_emergency_access_with_auth_required(db, auth_on, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_ADMIN", True)
    _user(db, "a@b.de", admin=True)
    assert _client().get("/api/admin/users").status_code == 200
    assert _client("192.168.1.20").get("/api/admin/users").status_code == 401


# ── Sichtbarkeit / Besitz ───────────────────────────────────────────────────

def test_standard_user_sees_only_own_videos(db):
    admin = _user(db, "admin@b.de", admin=True)
    a = _user(db, "a@b.de")
    b = _user(db, "b@b.de")
    own, foreign, ownerless = _video(db, a.id), _video(db, b.id), _video(db, None)

    ids = {v["job_id"] for v in _as(a).get("/api/videos").json()}
    assert ids == {own}
    assert _as(a).get("/api/stats").json()["total_videos"] == 1
    assert _as(a).get(f"/api/status/{own}").status_code == 200
    for path in (f"/api/status/{foreign}", f"/api/frame/{foreign}/0",
                 f"/api/keypoints/{foreign}/0", f"/api/download/{foreign}",
                 f"/api/toelt-score/{foreign}", f"/api/takt-timeline/{foreign}",
                 f"/api/export/{foreign}", f"/api/validation/hooves/{foreign}"):
        assert _as(a).get(path).status_code in (403, 404), path
    assert _as(a).get(f"/api/status/{foreign}").status_code == 403
    assert _as(a).get(f"/api/status/{ownerless}").status_code == 404
    assert _as(a).patch(f"/api/job/{foreign}/metadata", json={"horse_name": "x"}).status_code == 403
    assert _as(a).delete(f"/api/job/{foreign}").status_code == 403

    ids = {v["job_id"] for v in _as(admin).get("/api/videos").json()}
    assert ids == {own, foreign, ownerless}
    assert _as(admin).get(f"/api/status/{foreign}").status_code == 200
    assert _as(admin).get(f"/api/status/{ownerless}").status_code == 200


def test_anonymous_open_mode_only_ownerless(db):
    """AUTH_REQUIRED=false: Anonyme sehen nur Videos ohne Besitzer (wie bisher)."""
    a = _user(db, "a@b.de")
    owned, ownerless = _video(db, a.id), _video(db, None)
    ids = {v["job_id"] for v in _client().get("/api/videos").json()}
    assert ids == {ownerless}
    assert _client().get(f"/api/status/{owned}").status_code == 401


# ── Benutzerverwaltung ──────────────────────────────────────────────────────

def test_admin_user_management(db):
    admin = _user(db, "admin@b.de", admin=True)
    c = _as(admin)
    res = c.post("/api/admin/users", json={"email": "Neu@b.de", "password": "geheim-123"})
    assert res.status_code == 201
    new = res.json()
    assert new["email"] == "neu@b.de" and new["is_admin"] is False and new["is_active"] is True
    assert c.post("/api/admin/users", json={"email": "neu@b.de", "password": "geheim-123"}
                  ).status_code == 409
    assert c.post("/api/admin/users", json={"email": "k@b.de", "password": "kurz"}
                  ).status_code == 422

    job = _video(db, new["id"])
    users = {u["email"]: u for u in c.get("/api/admin/users").json()}
    assert users["neu@b.de"]["video_count"] == 1 and users["admin@b.de"]["is_admin"] is True

    res = c.patch(f"/api/admin/users/{new['id']}", json={"is_admin": True})
    assert res.status_code == 200 and res.json()["is_admin"] is True
    res = c.patch(f"/api/admin/users/{new['id']}", json={"password": "neues-pw-123"})
    assert res.status_code == 200
    assert _client().post("/api/auth/login", json={"email": "neu@b.de", "password": "neues-pw-123"}
                          ).status_code == 200

    # Löschen: Videos gehen an den löschenden Admin
    assert c.delete(f"/api/admin/users/{new['id']}").status_code == 204
    db.expire_all()
    assert db.get(Video, job).user_id == admin.id
    assert c.delete(f"/api/admin/users/{new['id']}").status_code == 404


def test_admin_endpoints_forbidden_for_standard_user(db):
    a = _user(db, "a@b.de")
    assert _as(a).get("/api/admin/users").status_code == 403
    assert _as(a).post("/api/admin/users", json={"email": "x@b.de", "password": "geheim-123"}
                       ).status_code == 403


def test_self_and_last_admin_protection(db):
    admin = _user(db, "admin@b.de", admin=True)
    c = _as(admin)
    for body in ({"is_admin": False}, {"is_active": False}):
        assert c.patch(f"/api/admin/users/{admin.id}", json=body).status_code == 409
    assert c.delete(f"/api/admin/users/{admin.id}").status_code == 409
    assert c.delete("/api/auth/account").status_code == 409      # letzter Admin

    # zweiter Admin: jetzt darf der eine den anderen degradieren, aber nicht den letzten
    other = _user(db, "zwei@b.de", admin=True)
    assert c.patch(f"/api/admin/users/{other.id}", json={"is_admin": False}).status_code == 200


def test_last_admin_protection_via_local_admin(db, monkeypatch):
    monkeypatch.setattr(config, "LOCAL_ADMIN", True)
    admin = _user(db, "admin@b.de", admin=True)
    c = _client()                                               # lokaler Admin ohne Konto
    assert c.patch(f"/api/admin/users/{admin.id}", json={"is_active": False}).status_code == 409
    assert c.delete(f"/api/admin/users/{admin.id}").status_code == 409
    # Notfall: Passwort zurücksetzen geht
    assert c.patch(f"/api/admin/users/{admin.id}", json={"password": "notfall-123"}
                   ).status_code == 200
    # Löschen durch den lokalen Admin: Videos an den ältesten anderen aktiven Admin
    a = _user(db, "a@b.de")
    job = _video(db, a.id)
    assert c.delete(f"/api/admin/users/{a.id}").status_code == 204
    db.expire_all()
    assert db.get(Video, job).user_id == admin.id


# ── Registrierung / Passwort ────────────────────────────────────────────────

def test_registration_disabled_by_default(db, monkeypatch):
    body = {"email": "x@b.de", "password": "geheim-123"}
    res = _client().post("/api/auth/register", json=body)
    assert res.status_code == 403 and "Registrierung deaktiviert" in res.json()["detail"]
    monkeypatch.setattr(config, "ALLOW_REGISTRATION", True)
    assert _client().post("/api/auth/register", json=body).status_code == 201
    db.expire_all()
    assert db.query(User).filter_by(email="x@b.de").one().is_admin is False


def test_password_change(db):
    a = _user(db, "a@b.de")
    c = _as(a)
    assert c.post("/api/auth/password", json={"old_password": "falsch-123",
                                              "new_password": "neues-pw-123"}).status_code == 400
    assert c.post("/api/auth/password", json={"old_password": "geheim-123",
                                              "new_password": "kurz"}).status_code == 422
    assert c.post("/api/auth/password", json={"old_password": "geheim-123",
                                              "new_password": "neues-pw-123"}).status_code == 204
    assert _client().post("/api/auth/login", json={"email": "a@b.de", "password": "neues-pw-123"}
                          ).status_code == 200
    assert _client().post("/api/auth/password", json={"old_password": "x",
                                                      "new_password": "y" * 8}).status_code == 401
