
from Database import (
    SessionLocal,
    User,
    Conversation,
    claim_orphaned_conversations,
)

EMAIL = input("Enter your registered Researchly email: ").strip().lower()

db = SessionLocal()

try:
    user = db.query(User).filter(User.email == EMAIL).first()

    if not user:
        print("\nERROR: No registered account found with this email.")
        print("Please sign up first.")
        raise SystemExit

    user_id = user.id

    orphan_count = (
        db.query(Conversation)
        .filter(Conversation.user_id.is_(None))
        .count()
    )

    print("\n========== MIGRATION PREVIEW ==========")
    print("Account:", user.email)
    print("User ID:", user_id)
    print("Old conversations available:", orphan_count)

    if orphan_count == 0:
        print("\nNo unassigned conversations found.")
        raise SystemExit

    confirmation = input(
        "\nIf ALL these old conversations belong to you, "
        "type CLAIM to continue: "
    ).strip()

    if confirmation != "CLAIM":
        print("\nMigration cancelled. Nothing was changed.")
        raise SystemExit

finally:
    db.close()

claimed = claim_orphaned_conversations(user_id)

print("\n========== MIGRATION COMPLETE ==========")
print("Conversations assigned:", claimed)

db = SessionLocal()
try:
    remaining = (
        db.query(Conversation)
        .filter(Conversation.user_id.is_(None))
        .count()
    )

    owned = (
        db.query(Conversation)
        .filter(Conversation.user_id == user_id)
        .count()
    )

    print("Your conversations:", owned)
    print("Remaining unassigned conversations:", remaining)

finally:
    db.close()
