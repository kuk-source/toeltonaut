"""Datenbank-Migrationen mit Alembic.

Beim Start ruft main.py run_migrations() auf; das bringt die Datenbank auf den
neuesten Stand (alembic upgrade head). Neue Schemaänderungen bekommen eine
eigene Revision in app/alembic/versions/.
"""
from pathlib import Path

from alembic import command
from alembic.config import Config

from . import config
from .config import DATABASE_URL

_ALEMBIC_DIR = Path(__file__).parent / "alembic"


def alembic_config() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(_ALEMBIC_DIR))
    # ConfigParser-Interpolation: % in Passwörtern maskieren
    cfg.set_main_option("sqlalchemy.url", DATABASE_URL.replace("%", "%%"))
    return cfg


def run_migrations() -> None:
    """Synchron – im Executor aufrufen, nicht im Event-Loop."""
    command.upgrade(alembic_config(), "head")
    bootstrap_admins()


def bootstrap_admins() -> None:
    """ADMIN_EMAILS als Bootstrap: diese Konten bei jedem Start zum Admin befördern.
    Degradiert nie – die Rolle wird sonst nur in der Benutzerverwaltung geändert."""
    if not config.ADMIN_EMAILS:
        return
    from sqlalchemy import bindparam, create_engine, pool, text
    engine = create_engine(DATABASE_URL, poolclass=pool.NullPool)
    try:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE users SET is_admin = TRUE "
                     "WHERE lower(email) IN :emails AND NOT is_admin")
                .bindparams(bindparam("emails", expanding=True)),
                {"emails": sorted(config.ADMIN_EMAILS)},
            )
    finally:
        engine.dispose()
