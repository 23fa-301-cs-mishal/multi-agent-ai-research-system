import re


class UserMemoryService:
    """Persist explicit personal facts and preferences for each user."""

    _REMEMBER_PATTERN = re.compile(
        r"\bremember(?:\s+that)?\s+(.+)$",
        re.IGNORECASE | re.DOTALL,
    )
    _PERSONAL_FACT_PATTERN = re.compile(
        r"\b(?:my name is|call me|i prefer|i like|i love|i dislike|"
        r"i don't like|i do not like|i work as|i live in|"
        r"my preferred [^.!?]{1,60} is)\b",
        re.IGNORECASE,
    )

    def __init__(self, database_functions):
        self._database_functions = database_functions

    def _extract_memory(self, message: str) -> str:
        text = (message or "").strip()
        if not text or text.endswith("?"):
            return ""

        match = self._REMEMBER_PATTERN.search(text)
        if match:
            memory = match.group(1).strip()
        elif self._PERSONAL_FACT_PATTERN.search(text):
            memory = text
        else:
            return ""

        memory = re.sub(r"^that\s+", "", memory, flags=re.IGNORECASE)
        memory = memory.strip().strip('"\' ')
        memory = re.sub(r"\s+", " ", memory)
        if not memory:
            return ""
        if len(memory) > 500:
            memory = memory[:500].rsplit(" ", 1)[0]
        return memory

    def remember_explicit_facts(self, user_id: int, thread_id: str, message: str):
        memory = self._extract_memory(message)
        if not memory:
            return None
        return self._database_functions.save_user_memory(
            user_id=user_id,
            thread_id=thread_id,
            memory=memory,
        )

    def get_user_profile(self, user_id: int, limit: int = 20) -> str:
        memories = self._database_functions.get_user_memories(user_id, limit)
        if not memories:
            return "No saved personal facts or preferences."
        return "\n".join(f"- {memory}" for memory in memories)
