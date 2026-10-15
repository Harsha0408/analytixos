from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys


def run(command: list[str]) -> None:
    print("$", " ".join(command))
    subprocess.run(command, check=True)


def assert_gateway_only() -> None:
    offenders: list[str] = []
    for path in Path("app").rglob("*.py"):
        if path.as_posix() == "app/services/security/snowflake_execution_gateway.py":
            continue
        for line_no, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if "cursor.execute(" in line:
                offenders.append(f"{path}:{line_no}")
    if offenders:
        raise RuntimeError("Direct cursor.execute() calls found outside SnowflakeExecutionGateway: " + ", ".join(offenders))
    print("SQL execution boundary: PASS")


def main() -> int:
    # Keep release validation output bounded; interactive terminal debugging
    # remains enabled by default in RunTrace/show_run_trace.
    os.environ["PLATFORM_TRACE_CONSOLE"] = "0"
    run([sys.executable, "-m", "compileall", "-q", "app", "streamlit_app", "tests", "scripts"])
    assert_gateway_only()
    run([sys.executable, "-m", "pytest", "-q", "tests/production"])
    run([sys.executable, "-m", "pytest", "-q", "--ignore=tests/workflows", "--ignore=tests/api", "--ignore=tests/integration"])
    print("Release validation passed: compile + gateway boundary + production tests + regression tests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
