"""Release identity helpers shared by the workflow trace and customer UI."""

RELEASE_VERSION = "v51.6"
RELEASE_NAME = "Keyless Initial Ingestion and Dataset Isolation"


def recorded_run_release_version(events, run_id: str | None = None) -> str | None:
    """Return the build recorded by the bootstrap event for this run.

    Looking only at the bootstrap event avoids mistaking a later event emitted
    after an app upgrade for the build that originally created an old run.
    Legacy runs without a release marker deliberately return ``None``.
    """
    if not isinstance(events, (list, tuple)):
        return None
    for event in events:
        if not isinstance(event, dict) or str(event.get("stage", "")) != "bootstrap":
            continue
        event_run_id = event.get("run_id")
        if run_id and event_run_id and str(event_run_id) != str(run_id):
            continue
        value = event.get("release_version")
        return str(value) if value else None
    return None
