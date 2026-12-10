"""Rollen: users.is_admin (Admin / Standardbenutzer).

Bis 0006 war Admin, wessen E-Mail in ADMIN_EMAILS stand (leer: das zuerst registrierte
Konto). Jetzt steht die Rolle in der Datenbank:

- Konten mit E-Mail in ADMIN_EMAILS (Umgebung zum Migrationszeitpunkt) werden Admin.
- Gibt es danach keinen Admin, wird das älteste Konto Admin (wie bisher).

ADMIN_EMAILS wirkt danach nur noch als Bootstrap beim Start (migrations.bootstrap_admins).

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-10
"""
import os

from alembic import op
from sqlalchemy import bindparam, text

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    bind.execute(text(
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS is_admin BOOLEAN NOT NULL DEFAULT FALSE"))
    emails = sorted({e.strip().lower() for e in os.getenv("ADMIN_EMAILS", "").split(",")
                     if e.strip()})
    if emails:
        bind.execute(
            text("UPDATE users SET is_admin = TRUE WHERE lower(email) IN :emails")
            .bindparams(bindparam("emails", expanding=True)),
            {"emails": emails},
        )
    has_admin = bind.execute(text("SELECT 1 FROM users WHERE is_admin LIMIT 1")).first()
    if has_admin is None:
        bind.execute(text(
            "UPDATE users SET is_admin = TRUE WHERE id = "
            "(SELECT id FROM users ORDER BY created_at, id LIMIT 1)"))


def downgrade() -> None:
    op.get_bind().execute(text("ALTER TABLE users DROP COLUMN IF EXISTS is_admin"))
