import pytest

from app.agents.base.base_agent import BaseAgent
from app.state.platform_state import (
    PlatformFactoryState,
    WorkflowStatus,
)


class TestAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "test_agent"

    def run(self, state: PlatformFactoryState) -> PlatformFactoryState:
        state.workflow_status = WorkflowStatus.RUNNING
        return state


def test_concrete_agent_name():
    agent = TestAgent()

    assert agent.name == "test_agent"


def test_concrete_agent_runs():
    agent = TestAgent()
    state = PlatformFactoryState(project_name="test_project")

    result = agent.run(state)

    assert isinstance(result, PlatformFactoryState)
    assert result.workflow_status.value == "running"


def test_agent_preserves_project_state():
    agent = TestAgent()
    state = PlatformFactoryState(project_name="test_project")

    result = agent.run(state)

    assert result.project_name == "test_project"


def test_base_agent_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BaseAgent()


def test_agent_run_receives_state():
    agent = TestAgent()
    state = PlatformFactoryState(project_name="test_project")

    result = agent.run(state)

    assert isinstance(result, PlatformFactoryState)


def test_invalid_state_rejected():
    agent = TestAgent()

    with pytest.raises(AttributeError):
        agent.run("not_platform_state")

def test_agent_name_is_string():
    agent = TestAgent()

    assert isinstance(agent.name, str)
    assert agent.name == "test_agent"


def test_agent_returns_platform_state():
    agent = TestAgent()
    state = PlatformFactoryState(project_name="test_project")

    result = agent.run(state)

    assert isinstance(result, PlatformFactoryState)


def test_agent_preserves_state_identity():
    agent = TestAgent()
    state = PlatformFactoryState(project_name="test_project")

    result = agent.run(state)

    assert result is state