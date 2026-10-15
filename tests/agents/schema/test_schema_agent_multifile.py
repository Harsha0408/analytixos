from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from app.agents.schema.schema_agent import SchemaAgent
from app.state.platform_state import PlatformFactoryState


def test_schema_agent_profiles_multiple_files_and_detects_relationship():
    service = Mock()
    service.read_file.side_effect = [
        pd.DataFrame({"ID": [1, 2], "NAME": ["A", "B"]}),
        pd.DataFrame({"ID": [1, 1, 2], "VALUE": [10, 20, 30]}),
    ]
    agent = SchemaAgent(
        file_path=[Path("/tmp/master.csv"), Path("/tmp/events.csv")],
        ingestion_service=service,
    )
    result = agent.run(PlatformFactoryState(project_name="p"))
    assert len(result.source_profile.tables) == 2
    assert result.source_profile.relationship_candidates
    assert result.source_profile.relationship_candidates[0].validated is True


def test_schema_agent_does_not_force_unrelated_files():
    service = Mock()
    service.read_file.side_effect = [
        pd.DataFrame({"A": [1, 2]}),
        pd.DataFrame({"B": [3, 4]}),
    ]
    result = SchemaAgent(
        file_path=[Path("/tmp/a.csv"), Path("/tmp/b.csv")],
        ingestion_service=service,
    ).run(PlatformFactoryState(project_name="p"))
    assert result.source_profile.relationship_candidates == []
