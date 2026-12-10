import sqlite3
from datetime import date

TODAY = date.today().isoformat()  # YYYY-MM-DD

# 1. Get today's thread IDs from the chat DB
chat = sqlite3.connect("data/chatbot_memory.db")
rows = chat.execute(
    "SELECT thread_id, title FROM conversations WHERE date(created_at) = ?",
    (TODAY,),
).fetchall()
chat.close()

if not rows:
    print(f"No conversations created today ({TODAY}). Nothing to do.")
    raise SystemExit(0)

print(f"Found {len(rows)} conversation(s) created today ({TODAY}):")
for tid, title in rows:
    print(f"  {tid}  —  {title}")

ids = [r[0] for r in rows]
placeholders = ",".join("?" for _ in ids)

# 2. Delete from LangGraph checkpoint DB
cp = sqlite3.connect("data/langraph_checkpoints.sqlite")
try:
    cp.execute("BEGIN")
    w = cp.execute(
        f"DELETE FROM writes WHERE thread_id IN ({placeholders})", ids
    ).rowcount
    c = cp.execute(
        f"DELETE FROM checkpoints WHERE thread_id IN ({placeholders})", ids
    ).rowcount
    cp.commit()
    print(f"Deleted {w} write row(s), {c} checkpoint row(s).")
except Exception as e:
    cp.rollback()
    print(f"Rollback — error: {e}")
    raise
finally:
    cp.close()