class AgentNode:
    """Base callable workflow node with shared naming and dependencies."""

    def __init__(self, name, **dependencies):
        self._name = name
        self._dependencies = dependencies

    @property
    def name(self):
        return self._name

    def __call__(self, _state):
        raise NotImplementedError("AgentNode subclasses must implement __call__.")
