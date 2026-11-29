"""The get_channel_data description names every channel_type value the data emits."""

from __future__ import annotations

import re

import pytest

from google_meridian_mcp_server.meridian.dataset_mapper import (
    _CHANNEL_DATA_COLUMNS,
    _CHANNEL_DATA_SOURCES,
)
from google_meridian_mcp_server.server import create_server

_COLUMNS = set(_CHANNEL_DATA_COLUMNS)


@pytest.mark.asyncio
async def test_description_names_each_emitted_channel_type_and_its_columns():
    mcp = create_server()
    by_name = {t.name: t for t in await mcp.list_tools()}
    text = " ".join(by_name["get_channel_data"].description.split())
    for channel_type, _coord, sources in _CHANNEL_DATA_SOURCES:
        columns = ", ".join(column for _attr, column in sources)
        assert f"`{channel_type}` ({columns})" in text, channel_type


@pytest.mark.asyncio
async def test_description_names_no_channel_type_the_data_lacks():
    mcp = create_server()
    by_name = {t.name: t for t in await mcp.list_tools()}
    text = by_name["get_channel_data"].description
    named = {
        m
        for m in re.findall(r"`([a-z_]+)`", text)
        if m != "channel_type" and m not in _COLUMNS
    }
    assert named == {t for t, _coord, _sources in _CHANNEL_DATA_SOURCES}
