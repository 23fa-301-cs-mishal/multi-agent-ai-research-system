import unittest
from unittest.mock import patch

from database import Database as database_ops


class _Query:
    def filter(self, *conditions):
        return self

    def first(self):
        return None


class _Session:
    def __init__(self):
        self.added = None
        self.committed = False

    def query(self, *entities):
        return _Query()

    def add(self, value):
        self.added = value

    def commit(self):
        self.committed = True

    def close(self):
        pass


class SaveUserMemoryTests(unittest.TestCase):
    def test_module_function_saves_memory_without_unbound_self(self):
        session = _Session()
        with patch.object(database_ops, "SessionLocal", return_value=session):
            result = database_ops.save_user_memory(
                user_id=7,
                memory="My name is Mishal",
            )

        self.assertEqual(result, "Memory saved successfully.")
        self.assertEqual(session.added.user_id, 7)
        self.assertEqual(session.added.memory, "My name is Mishal")
        self.assertTrue(session.committed)


if __name__ == "__main__":
    unittest.main()
