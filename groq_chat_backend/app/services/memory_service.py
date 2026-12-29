from app.db.database import connect


async def memory_set(key: str, value: str) -> dict[str, str]:
    async with connect() as db:
        await db.execute("""CREATE TABLE IF NOT EXISTS memories (
            key TEXT PRIMARY KEY, value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        await db.execute(
            """INSERT INTO memories(key,value,updated_at) VALUES(?,?,CURRENT_TIMESTAMP)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=CURRENT_TIMESTAMP""",
            (key, value),
        )
        await db.commit()
    return {"key": key, "value": value}


async def memory_get(key: str) -> dict[str, str] | None:
    async with connect() as db:
        await db.execute("""CREATE TABLE IF NOT EXISTS memories (
            key TEXT PRIMARY KEY, value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        cursor = await db.execute("SELECT key,value,updated_at FROM memories WHERE key=?", (key,))
        row = await cursor.fetchone()
    return dict(row) if row else None


async def memory_list() -> list[dict[str, str]]:
    async with connect() as db:
        await db.execute("""CREATE TABLE IF NOT EXISTS memories (
            key TEXT PRIMARY KEY, value TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        cursor = await db.execute("SELECT key,value,updated_at FROM memories ORDER BY key")
        return [dict(row) for row in await cursor.fetchall()]
