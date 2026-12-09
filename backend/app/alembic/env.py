"""Alembic-Umgebung für Töltonaut.

Die Datenbank-URL kommt aus app.config (DATABASE_URL), nicht aus alembic.ini.
Kein fileConfig(): das Logging bleibt so, wie Uvicorn es eingerichtet hat.
"""
from alembic import context
from sqlalchemy import create_engine, pool

from app.config import DATABASE_URL
from app.db_models import Base

target_metadata = Base.metadata


def _url() -> str:
    # psycopg3 kann synchron und asynchron – derselbe Dialekt-Präfix funktioniert hier.
    return context.config.get_main_option("sqlalchemy.url") or DATABASE_URL


def run_migrations_offline() -> None:
    context.configure(url=_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
