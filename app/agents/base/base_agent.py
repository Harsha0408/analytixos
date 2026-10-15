from abc import ABC, abstractmethod

from app.state.platform_state import PlatformFactoryState


class BaseAgent(ABC):
    """Base contract for all ASAPF agents."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the unique agent name."""
        raise NotImplementedError

    @abstractmethod
    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        """Execute the agent against the current platform state."""
        raise NotImplementedError
