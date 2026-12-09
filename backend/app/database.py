from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from .config import DATABASE_URL
from . import db_models

engine = create_async_engine(DATABASE_URL, pool_pre_ping=True)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(db_models.Base.metadata.create_all)
        # Migration: gait-Spalte in frames (für bestehende DBs)
        await conn.execute(text(
            "ALTER TABLE frames ADD COLUMN IF NOT EXISTS gait VARCHAR"
        ))
        # Migration G2: stockmass_cm in videos (für bestehende DBs)
        await conn.execute(text(
            "ALTER TABLE videos ADD COLUMN IF NOT EXISTS stockmass_cm INTEGER"
        ))
        # Migration G3: speed_ms pro Frame (für bestehende DBs)
        await conn.execute(text(
            "ALTER TABLE frames ADD COLUMN IF NOT EXISTS speed_ms FLOAT"
        ))
        # Migration G4: Pferde-Box je Frame als Bezug für die Hufhöhe
        await conn.execute(text(
            "ALTER TABLE frames ADD COLUMN IF NOT EXISTS bbox_y1 FLOAT"
        ))
        await conn.execute(text(
            "ALTER TABLE frames ADD COLUMN IF NOT EXISTS bbox_y2 FLOAT"
        ))
        await conn.execute(text(
            "ALTER TABLE videos ADD COLUMN IF NOT EXISTS frame_aspect FLOAT"
        ))
        # Sprint 2 (R2.1): Analyse-/Ausgabe-Takt pro Video
        for col, typ in (("source_fps", "FLOAT"), ("analysis_stride", "INTEGER"),
                         ("output_stride", "INTEGER")):
            await conn.execute(text(
                f"ALTER TABLE videos ADD COLUMN IF NOT EXISTS {col} {typ}"
            ))
