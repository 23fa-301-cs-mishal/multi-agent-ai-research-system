from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    create_engine, Column, Integer, String, Text, DateTime,
    Float, Boolean, JSON, ForeignKey, inspect, text,
)
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.exc import IntegrityError

Path("data").mkdir(exist_ok=True)

DATABASE_URL = "sqlite:///data/chatbot_memory.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    name = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, unique=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True)
    role = Column(String)
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class LongTermMemory(Base):
    __tablename__ = "long_term_memory"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True)
    memory = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    thread_id = Column(String, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), index=True, nullable=False)
    report_content = Column(Text, nullable=False)
    report_format = Column(String, default="md")
    critic_score = Column(Float, nullable=True)
    report_approved = Column(Boolean, nullable=True)
    revision_count = Column(Integer, default=0)
    quality_target_met = Column(Boolean, nullable=True)
    analytics = Column(JSON, nullable=True)
    retrieval_details = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)


def _migrate_add_user_id() -> None:
    insp = inspect(engine)

    if "conversations" not in insp.get_table_names():
        return

    cols = {c["name"] for c in insp.get_columns("conversations")}

    if "user_id" in cols:
        return

    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE conversations ADD COLUMN user_id INTEGER "
            "REFERENCES users(id)"
        ))

    print("[DB] migrated: added conversations.user_id")

from abc import ABC
class Database(ABC):
    
    @staticmethod
    def init_db():
        Base.metadata.create_all(bind=engine)
        _migrate_add_user_id()

    @staticmethod
    def create_user(
        email: str,
        password_hash: str,
        name: Optional[str] = None
    ) -> Optional[User]:

        db = SessionLocal()

        try:
            email = (email or "").strip().lower()

            if not email:
                raise ValueError("email required")

            if db.query(User).filter(User.email == email).first():
                return None

            user = User(
                email=email,
                password_hash=password_hash,
                name=(name or "").strip() or None,
                created_at=datetime.utcnow()
            )

            db.add(user)

            try:
                db.commit()
            except IntegrityError:
                db.rollback()
                return None

            db.refresh(user)
            return user

        finally:
            db.close()

    @staticmethod
    def get_user_by_email(email: str) -> Optional[User]:

        db = SessionLocal()

        try:
            return (
                db.query(User)
                .filter(User.email == (email or "").strip().lower())
                .first()
            )

        finally:
            db.close()

    @staticmethod
    def get_user_by_id(user_id: int) -> Optional[User]:

        db = SessionLocal()

        try:
            return db.query(User).filter(User.id == user_id).first()

        finally:
            db.close()

    @staticmethod
    def count_users() -> int:

        db = SessionLocal()

        try:
            return db.query(User).count()

        finally:
            db.close()

    @staticmethod
    def claim_orphaned_conversations(user_id: int) -> int:

        if user_id is None:
            return 0

        db = SessionLocal()

        try:
            n = (
                db.query(Conversation)
                .filter(Conversation.user_id.is_(None))
                .update(
                    {Conversation.user_id: user_id},
                    synchronize_session=False,
                )
            )

            db.commit()
            return n or 0

        finally:
            db.close()

    @staticmethod
    def create_or_update_conversation(
        thread_id: str,
        first_message: str | None = None,
        user_id: Optional[int] = None
    ):

        if not thread_id:
            return False

        db = SessionLocal()

        try:
            conversation = (
                db.query(Conversation)
                .filter(Conversation.thread_id == thread_id)
                .first()
            )

            if not conversation:

                title = "New Chat"

                if first_message:
                    title = first_message.strip()[:40]

                    if len(first_message.strip()) > 40:
                        title += "..."

                conversation = Conversation(
                    thread_id=thread_id,
                    user_id=user_id,
                    title=title,
                    created_at=datetime.utcnow(),
                    updated_at=datetime.utcnow()
                )

                db.add(conversation)

            else:
                # Never allow an existing conversation to be reassigned
                # or modified by a different user.
                if user_id is not None:

                    if conversation.user_id not in (None, user_id):
                        return False

                    if conversation.user_id is None:
                        conversation.user_id = user_id # type: ignore

                conversation.updated_at = datetime.utcnow() # type: ignore

            db.commit()
            return True

        finally:
            db.close()

    @staticmethod
    def ensure_conversation(
        thread_id: str,
        user_id: int,
        title: Optional[str] = None
    ) -> bool:

        if not thread_id or user_id is None:
            return False

        db = SessionLocal()

        try:
            conversation = (
                db.query(Conversation)
                .filter(Conversation.thread_id == thread_id)
                .first()
            )

            if conversation is not None:
                return conversation.user_id == user_id # type: ignore

            clean_title = "New Chat"

            if title:
                clean_title = title.strip()[:40]

                if len(title.strip()) > 40:
                    clean_title += "..."

            db.add(Conversation(
                thread_id=thread_id,
                user_id=user_id,
                title=clean_title,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            ))

            try:
                db.commit()
                return True

            except IntegrityError:
                db.rollback()

                existing = (
                    db.query(Conversation)
                    .filter(Conversation.thread_id == thread_id)
                    .first()
                )

                return bool(
                    existing is not None
                    and existing.user_id == user_id
                )

        finally:
            db.close()

    @staticmethod
    def thread_owned_by(thread_id: str, user_id: int) -> bool:

        if not thread_id or user_id is None:
            return False

        db = SessionLocal()

        try:
            return (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
                is not None
            )

        finally:
            db.close()

    @staticmethod
    def get_chat_history(
        thread_id: str,
        user_id: Optional[int] = None
    ):

        db = SessionLocal()

        try:
            # Fail closed: never return messages without verified ownership.
            if not thread_id or user_id is None:
                return []

            owned = (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if owned is None:
                return []

            return (
                db.query(ChatMessage)
                .filter(ChatMessage.thread_id == thread_id)
                .order_by(ChatMessage.created_at.asc())
                .all()
            )

        finally:
            db.close()

    @staticmethod
    def list_conversations(user_id: Optional[int] = None):

        db = SessionLocal()

        try:
            # Fail closed: never return all users' conversations.
            if user_id is None:
                return []

            return (
                db.query(Conversation)
                .filter(Conversation.user_id == user_id)
                .order_by(Conversation.updated_at.desc())
                .all()
            )

        finally:
            db.close()

    @staticmethod
    def save_chat_message(
        thread_id: str,
        role: str,
        content: str,
        user_id: int
    ) -> bool:

        db = SessionLocal()

        try:
            if not thread_id or user_id is None:
                return False

            conversation = (
                db.query(Conversation)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if conversation is None:
                return False

            msg = ChatMessage(
                thread_id=thread_id,
                role=role,
                content=content,
                created_at=datetime.utcnow(),
            )

            db.add(msg)
            conversation.updated_at = datetime.utcnow() # type: ignore

            db.commit()
            return True

        finally:
            db.close()

    @staticmethod
    def save_memory(
        thread_id: str,
        memory: str,
        user_id: Optional[int] = None
    ):

        db = SessionLocal()

        try:
            if not thread_id or user_id is None:
                return "Thread not found."

            owned = (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if owned is None:
                return "Thread not found."

            item = LongTermMemory(
                thread_id=thread_id,
                memory=memory,
                created_at=datetime.utcnow()
            )

            db.add(item)
            db.commit()

            return "Memory saved successfully."

        finally:
            db.close()

    @staticmethod
    def search_memory(
        thread_id: str,
        query: str,
        user_id: Optional[int] = None
    ):

        db = SessionLocal()

        try:
            if not thread_id or user_id is None:
                return "no saved memory found"

            owned = (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if owned is None:
                return "no saved memory found"

            memories = (
                db.query(LongTermMemory)
                .filter(LongTermMemory.thread_id == thread_id)
                .order_by(LongTermMemory.created_at.desc())
                .limit(20)
                .all()
            )

            if not memories:
                return "no saved memory found"

            return "\n".join([f"-{m.memory}" for m in memories])

        finally:
            db.close()

    @staticmethod
    def save_report(
        thread_id: str,
        user_id: int,
        report_content: str,
        report_format: str = "md",
        critic_score: Optional[float] = None,
        report_approved: Optional[bool] = None,
        revision_count: int = 0,
        quality_target_met: Optional[bool] = None,
        analytics: Optional[dict] = None,
        retrieval_details: Optional[dict] = None,
    ) -> Optional[Report]:

        if not thread_id or not user_id or not (report_content or "").strip():
            return None

        db = SessionLocal()

        try:
            # Verify ownership inside the same database session before saving.
            owned = (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if owned is None:
                return None

            row = Report(
                thread_id=thread_id,
                user_id=user_id,
                report_content=report_content.strip(),
                report_format=report_format or "md",
                critic_score=critic_score,
                report_approved=report_approved,
                revision_count=revision_count or 0,
                quality_target_met=quality_target_met,
                analytics=analytics,
                retrieval_details=retrieval_details,
                created_at=datetime.utcnow(),
            )

            db.add(row)
            db.commit()
            db.refresh(row)

            return row

        finally:
            db.close()

    @staticmethod
    def list_reports(
        user_id: int,
        limit: int = 200,
        approved_only: bool = False,
        min_critic_score: Optional[float] = None,
    ):

        if user_id is None:
            return []

        db = SessionLocal()

        try:
            q = db.query(Report).filter(Report.user_id == user_id)

            if approved_only:
                q = q.filter(Report.report_approved.is_(True))

            if min_critic_score is not None:
                q = q.filter(Report.critic_score >= min_critic_score)

            return (
                q.order_by(Report.created_at.desc())
                .limit(max(1, min(limit, 1000)))
                .all()
            )

        finally:
            db.close()

    @staticmethod
    def get_report(
        report_id: int,
        user_id: int
    ) -> Optional[Report]:

        if user_id is None:
            return None

        db = SessionLocal()

        try:
            return (
                db.query(Report)
                .filter(
                    Report.id == report_id,
                    Report.user_id == user_id,
                )
                .first()
            )

        finally:
            db.close()

    @staticmethod
    def reports_for_thread(
        thread_id: str,
        user_id: int
    ):

        if not thread_id or user_id is None:
            return []

        db = SessionLocal()

        try:
            owned = (
                db.query(Conversation.id)
                .filter(
                    Conversation.thread_id == thread_id,
                    Conversation.user_id == user_id,
                )
                .first()
            )

            if owned is None:
                return []

            return (
                db.query(Report)
                .filter(
                    Report.thread_id == thread_id,
                    Report.user_id == user_id,
                )
                .order_by(Report.created_at.desc())
                .all()
            )

        finally:
            db.close()