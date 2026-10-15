"""Repeatable browser smoke tests for a running AnalytixOS deployment.

Set ANALYTIXOS_BROWSER_BASE_URL to a test/staging workspace that already has a
sample project. The tests do not upload production data or need Snowflake secrets.
"""
from __future__ import annotations

import os
import re
import pytest

BASE_URL = os.getenv("ANALYTIXOS_BROWSER_BASE_URL", "").strip()
pytestmark = pytest.mark.browser


@pytest.mark.skipif(not BASE_URL, reason="Set ANALYTIXOS_BROWSER_BASE_URL to run live browser smoke checks")
def test_customer_workspace_hides_internal_build_and_gate_diagnostics(page):
    page.goto(BASE_URL, wait_until="domcontentloaded", timeout=60_000)
    page.wait_for_timeout(1500)
    page_text = page.locator("body").inner_text(timeout=20_000)
    assert not re.search(r"Current app build\s*:\s*v\d+", page_text, re.IGNORECASE)
    assert "workflow and evaluation completed, but some outputs are partial" not in page_text.casefold()
    assert "Traceback (most recent call last)" not in page_text


@pytest.mark.skipif(not BASE_URL, reason="Set ANALYTIXOS_BROWSER_BASE_URL to run live browser smoke checks")
def test_dashboard_studio_explains_ask_review_add_flow(page):
    page.goto(BASE_URL, wait_until="domcontentloaded", timeout=60_000)
    studio_button = page.get_by_role("button", name=re.compile("Dashboard Studio", re.IGNORECASE))
    if studio_button.count():
        studio_button.first.click()
    page.get_by_text("Build your dashboard", exact=False).wait_for(timeout=20_000)
    for phrase in ("Start with the question you want answered", "Ask", "Review", "Add and save"):
        assert phrase.casefold() in page.locator("body").inner_text().casefold()
