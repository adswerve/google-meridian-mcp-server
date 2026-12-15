"""Contract test: the bundled meridian-analyst skill is served and readable."""

from __future__ import annotations

import pytest
from fastmcp import Client

from google_meridian_mcp_server.server import create_server

SKILL_URI = "skill://meridian-analyst/SKILL.md"


@pytest.fixture(autouse=True)
def _hermetic_local_config(monkeypatch, tmp_path):
    """Keep skill contract tests independent of an optional local .env file."""
    monkeypatch.setenv("PERSISTENCE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_MODELS_ROOT", str(tmp_path))
    monkeypatch.setenv("ANALYSIS_POOL_PREWARM", "false")


@pytest.mark.asyncio
async def test_skill_resource_is_served_and_readable():
    mcp = create_server()
    async with Client(mcp) as client:
        uris = {str(r.uri) for r in await client.list_resources()}
        assert SKILL_URI in uris
        assert "skill://meridian-analyst/_manifest" in uris

        contents = await client.read_resource(SKILL_URI)
        text = contents[0].text
        assert "name: meridian-analyst" in text
        assert "description:" in text


FULL_FUNNEL_URI = "skill://meridian-analyst/references/full-funnel.md"


@pytest.mark.asyncio
async def test_full_funnel_reference_is_served_and_states_the_double_counting_rule():
    mcp = create_server()
    async with Client(mcp) as client:
        contents = await client.read_resource(FULL_FUNNEL_URI)
        flat = " ".join(contents[0].text.split())  # markdown wraps lines
        assert (
            "Never add the brand signal's full effect on top of the paid channels"
            in flat
        )
        assert "it belongs in that sum" in flat  # the rest row IS in the identity
        skill = (await client.read_resource(SKILL_URI))[0].text
        assert "references/full-funnel.md" in skill


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("uri", "kept"),
    [
        (
            "skill://meridian-analyst/references/budget-optimization.md",
            "the shares you name are kept exactly as given",
        ),
        (
            "skill://meridian-analyst/references/glossary.md",
            "the named shares are kept as given",
        ),
    ],
)
async def test_skill_states_the_planned_allocation_rule(uri, kept):
    """The skill must state the current planned-mix rule, never the old
    fill-with-spend-and-renormalise one."""
    mcp = create_server()
    async with Client(mcp) as client:
        contents = await client.read_resource(uri)
        flat = " ".join(contents[0].text.split())
        assert kept in flat
        assert "split among the channels left out in proportion to their" in flat
        assert "a left-out channel with no spend there gets 0" in flat
        assert "when its shares sum to 1 or more" in flat
        assert "every channel left out had no" in flat
        assert "renormalized" not in flat


@pytest.mark.asyncio
async def test_skill_says_roi_exists_only_over_a_window():
    """No call returns weekly ROI; the skill says so up front, with the options."""
    mcp = create_server()
    async with Client(mcp) as client:
        flat = " ".join((await client.read_resource(SKILL_URI))[0].text.split())
        assert "ROI is one figure per time window, not a weekly series" in flat
        assert "say so at once, before running any code" in flat
        assert "do not build a weekly ROI series out of one-week windows" in flat
        assert "one call per window" in flat
        assert "shown as two series and not divided" in flat


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri",
    [
        "skill://meridian-analyst/SKILL.md",
        "skill://meridian-analyst/references/budget-optimization.md",
        "skill://meridian-analyst/references/consultation.md",
    ],
)
async def test_skill_says_what_a_target_value_means_under_each_objective(uri):
    """`target_value` is a cost per extra conversion under the KPI objective and a
    return per dollar under the revenue objective, each tied to its own arm."""
    mcp = create_server()
    async with Client(mcp) as client:
        flat = " ".join((await client.read_resource(uri))[0].text.split())
        assert "has_revenue_per_kpi" in flat
        assert "ever call a cost per extra conversion a ROAS" in flat or (
            "never a ROAS" in flat
        )
        if uri.endswith("SKILL.md"):
            assert (
                "Under the KPI objective a `target_roas`/`target_mroas` "
                "`target_value` is a cost per extra conversion"
            ) in flat
            assert "Under the revenue objective it is a return per dollar" in flat
        elif uri.endswith("budget-optimization.md"):
            assert (
                "**KPI objective** (`use_kpi` true): a **cost per extra conversion**"
                in flat
            )
            assert (
                "**Revenue objective** (`use_kpi` false): a **return per dollar**"
                in flat
            )
            assert "A *lower* figure is a *stricter* cap" in flat
        else:
            assert (
                "is a return per dollar under the revenue objective and a cost per extra conversion under the KPI objective"
                in flat
            )
