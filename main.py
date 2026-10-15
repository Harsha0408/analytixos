from app.agents.base.bootstrap_agent import BootstrapAgent
from app.state.platform_state import PlatformFactoryState


def main() -> None:
    state = PlatformFactoryState(
        project_name="automated_snowflake_analytics_tool"
    )

    agent = BootstrapAgent()
    state = agent.run(state)

    print(state.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
