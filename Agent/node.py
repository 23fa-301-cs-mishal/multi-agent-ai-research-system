from contextvars import ContextVar
from typing import Any, Callable


class PauseRequested(BaseException):
    """Internal signal that unwinds the current operation to its graph node."""


class AgentNode:
    """Base callable workflow node with shared naming and dependencies."""

    def __init__(self, name, **dependencies):
        self.__name = name
        self._dependencies = dependencies

    @property
    def name(self):
        return self.__name

    def extract_response_text(self, response):
        """Convert common model/message payloads to plain text."""
        content = getattr(response, "content", response)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)

    def __call__(self, _state):
        raise NotImplementedError("AgentNode subclasses must implement __call__.")


class PauseController:
    """Manage pause checks and cached operations for the active graph node."""

    def __init__(
        self,
        pause_requested: Callable[[], bool],
        cache: dict[tuple[int, ...], Any],
    ):
        self._pause_requested = pause_requested
        self._cache = cache
        self._path: tuple[int, ...] = ()
        self._counters: dict[tuple[int, ...], int] = {}

    @classmethod
    def execute_node_with_pause(
        cls,
        pause_requested: Callable[[], bool],
        cache: dict[tuple[int, ...], Any],
        operation: Callable[[], Any],
    ) -> Any:
        """Run a node with pause checks and restore the active context."""
        token = _CURRENT_CONTROLLER.set(cls(pause_requested, cache))
        try:
            cls.pause_checkpoint()
            result = operation()
            cls.pause_checkpoint()
            return result
        finally:
            _CURRENT_CONTROLLER.reset(token)

    @classmethod
    def pause_checkpoint(cls) -> None:
        """Interrupt the active node when its thread has requested a pause."""
        controller = _CURRENT_CONTROLLER.get()
        if controller is not None and controller._pause_requested():
            raise PauseRequested()

    @classmethod
    def run_cached_operation(cls, operation: Callable[[], Any]) -> Any:
        """Cache completed work so a resumed node does not repeat it."""
        controller = _CURRENT_CONTROLLER.get()
        if controller is None:
            return operation()

        cls.pause_checkpoint()
        parent = controller._path
        index = controller._counters.get(parent, 0)
        controller._counters[parent] = index + 1
        key = parent + (index,)
        controller._path = key
        try:
            if key in controller._cache:
                return controller._cache[key]

            result = operation()
            controller._cache[key] = result
            cls.pause_checkpoint()
            return result
        finally:
            controller._path = parent

    @classmethod
    def invoke_tool_with_pause(cls, tool, tool_input, config=None):
        """Run one tool call as a resumable operation."""
        if config is None:
            return cls.run_cached_operation(
                lambda: tool.invoke(tool_input)
            )
        return cls.run_cached_operation(
            lambda: tool.invoke(tool_input, config=config)
        )

    @classmethod
    def invoke_llm_with_pause(cls, llm, messages, on_chunk=None):
        """Stream and cache an LLM response, checking for pause requests."""
        def invoke():
            controller = _CURRENT_CONTROLLER.get()
            try:
                stream = llm.stream(messages)
                iterator = iter(stream)
            except (AttributeError, NotImplementedError, TypeError):
                return llm.invoke(messages)

            chunks = []
            try:
                for chunk in iterator:
                    if (
                        controller is not None
                        and controller._pause_requested()
                    ):
                        close = getattr(iterator, "close", None)
                        if close is not None:
                            close()
                        cls.pause_checkpoint()
                    chunks.append(chunk)
                    if on_chunk is not None:
                        on_chunk(chunk)
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()

            if not chunks:
                return llm.invoke(messages)

            response = chunks[0]
            for chunk in chunks[1:]:
                response = response + chunk
            return response

        return cls.run_cached_operation(invoke)


_CURRENT_CONTROLLER: ContextVar[PauseController | None] = ContextVar(
    "researchly_pause_controller", default=None
)
