"""Datenbank-Migrationen mit Alembic.

Beim Start ruft main.py run_migrations() auf; das bringt die Datenbank auf den
neuesten Stand (alembic upgrade head). Neue Schemaänderungen bekommen eine
eigene Revision in app/alembic/versions/.
"""
from pathlib import Path

from alembic import command
from alembic.config import Config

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
