"""Unit tests for InputDatasetReader pre-sliced xarray extraction."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from google_meridian_mcp_server.domain.filters import AnalysisFilters
from google_meridian_mcp_server.meridian.dataset_mapper import _CHANNEL_DATA_COLUMNS
from google_meridian_mcp_server.meridian.input_reader import InputDatasetReader
from google_meridian_mcp_server.meridian.loaded_model import LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


class _SpyDataArray:
    """Wrapper around xr.DataArray that records materialized sizes on to_dataframe()."""

    def __init__(
        self,
        da: xr.DataArray,
        log: list[tuple[str, int, dict[str, int]]],
    ) -> None:
        self._da = da
        self._log = log

    @property
    def dims(self) -> tuple[Any, ...]:
        return self._da.dims

    @property
    def coords(self) -> Any:
        return self._da.coords

    @property
    def sizes(self) -> Any:
        return self._da.sizes

    @property
    def size(self) -> int:
        return int(self._da.size)

    @property
    def name(self) -> Any:
        return self._da.name

    def isel(self, indexers: Any = None, **kwargs: Any) -> _SpyDataArray:
        return _SpyDataArray(self._da.isel(indexers, **kwargs), self._log)

    def sel(self, indexers: Any = None, **kwargs: Any) -> _SpyDataArray:
        return _SpyDataArray(self._da.sel(indexers, **kwargs), self._log)

    def to_dataframe(self, name: str | None = None) -> pd.DataFrame:
        label = name or str(self._da.name)
        self._log.append((label, int(self._da.size), dict(self._da.sizes)))
        return self._da.to_dataframe(name=name)


def _build_spy_model(
    *,
    n_geos: int = 10,
    n_times: int = 52,
    n_media: int = 4,
    n_rf: int = 3,
    n_lag_weeks: int = 0,
    include_optional: bool = True,
) -> tuple[SimpleNamespace, list[tuple[str, int, dict[str, int]]], list[str]]:
    log: list[tuple[str, int, dict[str, int]]] = []
    start = date(2023, 1, 1)
    times = [(start + timedelta(weeks=i)).isoformat() for i in range(n_times)]
    lag_times = [
        (start - timedelta(weeks=n_lag_weeks - i)).isoformat()
        for i in range(n_lag_weeks)
    ]
    media_times = lag_times + times
    n_media_times = len(media_times)

    geos = [f"geo_{i}" for i in range(n_geos)]
    media_channels = [f"media_{i}" for i in range(n_media)]
    rf_channels = [f"rf_{i}" for i in range(n_rf)]

    def spy(da: xr.DataArray) -> _SpyDataArray:
        return _SpyDataArray(da, log)

    geo_idx = np.arange(n_geos, dtype=float)
    time_idx = np.arange(n_times, dtype=float)
    mtime_idx = np.arange(n_media_times, dtype=float)
    mch_idx = np.arange(n_media, dtype=float)
    rfch_idx = np.arange(n_rf, dtype=float)

    kpi_vals = geo_idx[:, None] * 1000.0 + time_idx[None, :]
    pop_vals = (geo_idx + 1.0) * 10_000.0
    media_vals = (
        geo_idx[:, None, None] * 10_000.0
        + mtime_idx[None, :, None] * 10.0
        + mch_idx[None, None, :]
    )
    media_spend_vals = (
        geo_idx[:, None, None] * 1_000.0
        + time_idx[None, :, None] * 10.0
        + mch_idx[None, None, :]
        + 0.5
    )
    reach_vals = (
        geo_idx[:, None, None] * 5_000.0
        + mtime_idx[None, :, None] * 10.0
        + rfch_idx[None, None, :]
    )
    freq_vals = (
        1.0
        + geo_idx[:, None, None] * 0.1
        + mtime_idx[None, :, None] * 0.01
        + rfch_idx[None, None, :] * 0.001
    )
    rf_spend_vals = (
        geo_idx[:, None, None] * 500.0
        + time_idx[None, :, None] * 5.0
        + rfch_idx[None, None, :]
        + 0.25
    )

    input_data = SimpleNamespace(
        geo=xr.DataArray(geos, coords={"geo": geos}, dims=("geo",)),
        time=xr.DataArray(times, coords={"time": times}, dims=("time",)),
        media_time=xr.DataArray(
            media_times, coords={"media_time": media_times}, dims=("media_time",)
        ),
        media_channel=xr.DataArray(
            media_channels,
            coords={"media_channel": media_channels},
            dims=("media_channel",),
        ),
        rf_channel=xr.DataArray(
            rf_channels, coords={"rf_channel": rf_channels}, dims=("rf_channel",)
        ),
        kpi=spy(
            xr.DataArray(
                kpi_vals,
                coords={"geo": geos, "time": times},
                dims=("geo", "time"),
                name="kpi",
            )
        ),
        revenue_per_kpi=None,
        population=spy(
            xr.DataArray(
                pop_vals,
                coords={"geo": geos},
                dims=("geo",),
                name="population",
            )
        ),
        media=spy(
            xr.DataArray(
                media_vals,
                coords={
                    "geo": geos,
                    "media_time": media_times,
                    "media_channel": media_channels,
                },
                dims=("geo", "media_time", "media_channel"),
                name="media",
            )
        ),
        media_spend=spy(
            xr.DataArray(
                media_spend_vals,
                coords={
                    "geo": geos,
                    "time": times,
                    "media_channel": media_channels,
                },
                dims=("geo", "time", "media_channel"),
                name="media_spend",
            )
        ),
        reach=spy(
            xr.DataArray(
                reach_vals,
                coords={
                    "geo": geos,
                    "media_time": media_times,
                    "rf_channel": rf_channels,
                },
                dims=("geo", "media_time", "rf_channel"),
                name="reach",
            )
        )
        if include_optional
        else None,
        frequency=spy(
            xr.DataArray(
                freq_vals,
                coords={
                    "geo": geos,
                    "media_time": media_times,
                    "rf_channel": rf_channels,
                },
                dims=("geo", "media_time", "rf_channel"),
                name="frequency",
            )
        )
        if include_optional
        else None,
        rf_spend=spy(
            xr.DataArray(
                rf_spend_vals,
                coords={"geo": geos, "time": times, "rf_channel": rf_channels},
                dims=("geo", "time", "rf_channel"),
                name="rf_spend",
            )
        )
        if include_optional
        else None,
        organic_media_channel=xr.DataArray(
            ["org_0"],
            coords={"organic_media_channel": ["org_0"]},
            dims=("organic_media_channel",),
        )
        if include_optional
        else None,
        organic_media=spy(
            xr.DataArray(
                np.ones((n_geos, n_media_times, 1)),
                coords={
                    "geo": geos,
                    "media_time": media_times,
                    "organic_media_channel": ["org_0"],
                },
                dims=("geo", "media_time", "organic_media_channel"),
                name="organic_media",
            )
        )
        if include_optional
        else None,
        organic_rf_channel=None,
        organic_reach=None,
        organic_frequency=None,
        non_media_channel=xr.DataArray(
            ["promo_0"],
            coords={"non_media_channel": ["promo_0"]},
            dims=("non_media_channel",),
        )
        if include_optional
        else None,
        non_media_treatments=spy(
            xr.DataArray(
                np.full((n_geos, n_times, 1), 2.0),
                coords={
                    "geo": geos,
                    "time": times,
                    "non_media_channel": ["promo_0"],
                },
                dims=("geo", "time", "non_media_channel"),
                name="non_media_treatments",
            )
        )
        if include_optional
        else None,
        controls=None,
    )
    mmm = SimpleNamespace(input_data=input_data)
    return mmm, log, times


def test_read_training_datasets_preslices_xarray_before_dataframe():
    mmm, log, times = _build_spy_model(n_geos=10, n_times=52, n_media=4, n_rf=3)
    metadata = ModelMetadataInspector(mmm)
    reader = InputDatasetReader(mmm, metadata)

    # Filter to 1 geo (geo_3), 2 dates (times[2], times[3]), 1 channel (media_2).
    filters = AnalysisFilters(
        geos=["geo_3"],
        start_date=date.fromisoformat(times[2]),
        end_date=date.fromisoformat(times[3]),
        channels=["media_2"],
    )

    df = reader.read_training_datasets(["media_spend", "kpi"], filters)

    # Exact filtered rows: 1 geo x 2 dates x 1 channel = 2 rows.
    assert list(df.columns) == ["geo", "time", "media_channel", "media_spend", "kpi"]
    assert len(df) == 2
    assert df["geo"].tolist() == ["geo_3", "geo_3"]
    assert df["time"].tolist() == [times[2], times[3]]
    assert df["media_channel"].tolist() == ["media_2", "media_2"]
    assert df["media_spend"].tolist() == [
        3 * 1_000.0 + 2 * 10.0 + 2 + 0.5,
        3 * 1_000.0 + 3 * 10.0 + 2 + 0.5,
    ]
    assert df["kpi"].tolist() == [3 * 1000.0 + 2, 3 * 1000.0 + 3]

    # Verify .to_dataframe() only materialized the pre-sliced subsets (NOT 2080 / 520).
    assert log == [
        ("media_spend", 2, {"geo": 1, "time": 2, "media_channel": 1}),
        ("kpi", 2, {"geo": 1, "time": 2}),
    ]

    # LoadedModel attaches .datasets sharing its .metadata inspector.
    loaded = LoadedModel("m1", mmm)
    assert isinstance(loaded.datasets, InputDatasetReader)
    log.clear()
    df2 = loaded.datasets.read_training_datasets(["media_spend", "kpi"], filters)
    pd.testing.assert_frame_equal(df, df2)
    assert log == [
        ("media_spend", 2, {"geo": 1, "time": 2, "media_channel": 1}),
        ("kpi", 2, {"geo": 1, "time": 2}),
    ]


def test_read_training_datasets_ignores_absent_filter_dims_and_short_circuits_empty_preslice():
    mmm, log, times = _build_spy_model(n_geos=10, n_times=52, n_media=4, n_rf=3)
    reader = InputDatasetReader(mmm, ModelMetadataInspector(mmm))

    # 1) ["population", "kpi"] with valid dates keeps population on geo.
    valid_dates = AnalysisFilters(
        start_date=date.fromisoformat(times[5]),
        end_date=date.fromisoformat(times[6]),
    )
    df = reader.read_training_datasets(["population", "kpi"], valid_dates)
    assert list(df.columns) == ["geo", "time", "population", "kpi"]
    assert len(df) == 10 * 2
    assert df["population"].notna().all()
    assert df["kpi"].notna().all()
    assert set(df["time"]) == {times[5], times[6]}
    # population materialized 10 geos, kpi materialized 10 x 2 = 20 (NOT 520).
    assert log == [
        ("population", 10, {"geo": 10}),
        ("kpi", 20, {"geo": 10, "time": 2}),
    ]

    # 2) ["media", "kpi"] with unknown channel -> empty DataFrame, zero NaN outer-join rows.
    log.clear()
    df_unknown_ch = reader.read_training_datasets(
        ["media", "kpi"], AnalysisFilters(channels=["unknown"])
    )
    assert df_unknown_ch.empty
    assert len(df_unknown_ch) == 0
    assert log == []

    # 3) ["population", "kpi"] with out-of-range dates -> empty DataFrame, zero NaN rows.
    log.clear()
    df_oor_dates = reader.read_training_datasets(
        ["population", "kpi"],
        AnalysisFilters(start_date=date(2099, 1, 1), end_date=date(2099, 12, 31)),
    )
    assert df_oor_dates.empty
    assert len(df_oor_dates) == 0
    assert log == []

    # 4) Requesting only ["population"] with date & channel filters ignores absent dims.
    log.clear()
    df_pop_only = reader.read_training_datasets(
        ["population"],
        AnalysisFilters(
            start_date=date(2099, 1, 1),
            channels=["unknown"],
        ),
    )
    assert len(df_pop_only) == 10
    assert list(df_pop_only.columns) == ["geo", "population"]


def test_read_training_datasets_missing_optional_dataset_adds_none_column_and_incompatible_join_raises():
    mmm, _log, times = _build_spy_model(
        n_geos=2, n_times=3, n_media=2, n_rf=1, include_optional=False
    )
    # Add a controls array without geo dim so it shares no dims with population.
    mmm.input_data.controls = xr.DataArray(
        np.ones((3, 1)),
        coords={"time": times, "control_variable": ["ctrl_0"]},
        dims=("time", "control_variable"),
        name="controls",
    )
    reader = InputDatasetReader(mmm, ModelMetadataInspector(mmm))

    # Missing optional dataset ("reach" is None) adds a None column in requested order.
    df = reader.read_training_datasets(
        ["reach", "media_spend"],
        AnalysisFilters(geos=["geo_0"], channels=["media_1"]),
    )
    assert list(df.columns) == ["geo", "time", "media_channel", "reach", "media_spend"]
    assert len(df) == 3
    assert df["reach"].isna().all()
    assert all(v is None for v in df["reach"].tolist())
    assert df["media_channel"].tolist() == ["media_1"] * 3

    # Incompatible join raises exact ValueError contract.
    with pytest.raises(
        ValueError,
        match=r"Unable to merge dataset 'controls' because it shares no dimension columns with prior selections",
    ):
        reader.read_training_datasets(["population", "controls"])

    # Incompatible join still raises even when an active filter matches 0 rows.
    with pytest.raises(
        ValueError,
        match=r"Unable to merge dataset 'controls' because it shares no dimension columns with prior selections",
    ):
        reader.read_training_datasets(
            ["population", "controls"],
            AnalysisFilters(start_date=date(2099, 1, 1)),
        )

    # Validation parity for empty / unknown dataset lists.
    with pytest.raises(ValueError, match="At least one dataset must be requested"):
        reader.read_training_datasets([])
    with pytest.raises(ValueError, match="Unknown dataset 'bogus'"):
        reader.read_training_datasets(["bogus"])


def test_read_channel_data_preslices_and_skips_unmatched_channel_types():
    mmm, log, times = _build_spy_model(
        n_geos=10, n_times=52, n_media=4, n_rf=3, n_lag_weeks=3
    )
    reader = InputDatasetReader(mmm, ModelMetadataInspector(mmm))

    filters = AnalysisFilters(
        geos=["geo_2"],
        start_date=date.fromisoformat(times[10]),
        end_date=date.fromisoformat(times[11]),
        channels=["rf_1"],
    )
    df = reader.read_channel_data(filters)

    # Exact _CHANNEL_DATA_COLUMNS order preserved.
    assert list(df.columns) == _CHANNEL_DATA_COLUMNS
    assert len(df) == 2
    assert df["channel"].tolist() == ["rf_1", "rf_1"]
    assert df["channel_type"].tolist() == ["rf", "rf"]
    assert df["geo"].tolist() == ["geo_2", "geo_2"]
    assert df["time"].tolist() == [times[10], times[11]]

    # Pre-sliced RF values match (note 3 lag weeks offset in media_time).
    assert df["reach"].tolist() == [
        2 * 5_000.0 + (10 + 3) * 10.0 + 1,
        2 * 5_000.0 + (11 + 3) * 10.0 + 1,
    ]
    assert df["rf_spend"].tolist() == [
        2 * 500.0 + 10 * 5.0 + 1 + 0.25,
        2 * 500.0 + 11 * 5.0 + 1 + 0.25,
    ]
    assert df["impressions"].isna().all()
    assert df["spend"].isna().all()
    assert df["value"].isna().all()

    # Only "rf" sources materialized, and only the 1x2x1 pre-sliced subset.
    materialized_names = [entry[0] for entry in log]
    assert materialized_names == ["reach", "frequency", "rf_spend"]
    assert log == [
        ("reach", 2, {"geo": 1, "media_time": 2, "rf_channel": 1}),
        ("frequency", 2, {"geo": 1, "media_time": 2, "rf_channel": 1}),
        ("rf_spend", 2, {"geo": 1, "time": 2, "rf_channel": 1}),
    ]

    # Filtering to an unknown channel skips every source and returns empty DataFrame.
    log.clear()
    empty_df = reader.read_channel_data(AnalysisFilters(channels=["does_not_exist"]))
    assert empty_df.empty
    assert list(empty_df.columns) == _CHANNEL_DATA_COLUMNS
    assert log == []

    # Out-of-range dates or unknown geo also short-circuit with zero materializations.
    log.clear()
    empty_date_df = reader.read_channel_data(
        AnalysisFilters(start_date=date(2099, 1, 1))
    )
    assert empty_date_df.empty
    assert list(empty_date_df.columns) == _CHANNEL_DATA_COLUMNS
    assert log == []


def test_read_training_datasets_mixed_time_and_media_time_and_multi_channel_dims():
    mmm, log, times = _build_spy_model(
        n_geos=2, n_times=6, n_media=2, n_rf=2, n_lag_weeks=2
    )
    # Test without ModelMetadataInspector (metadata=None fallback) as well.
    reader = InputDatasetReader(mmm)

    # Mixed time + media_time: both dims pre-sliced to [times[1], times[2]] (no lag leak).
    filters = AnalysisFilters(
        geos=["geo_1"],
        start_date=date.fromisoformat(times[1]),
        end_date=date.fromisoformat(times[2]),
        channels=["media_0"],
    )
    df = reader.read_training_datasets(["media", "kpi"], filters)
    assert set(df["media_time"]) == {times[1], times[2]}
    assert set(df["time"]) == {times[1], times[2]}
    assert log == [
        ("media", 2, {"geo": 1, "media_time": 2, "media_channel": 1}),
        ("kpi", 2, {"geo": 1, "time": 2}),
    ]

    # Multi-channel-dim request: media matches "media_0", reach slices to 0 without spurious rf rows.
    log.clear()
    df_multi = reader.read_training_datasets(["media", "reach"], filters)
    assert list(df_multi.columns) == [
        "geo",
        "media_time",
        "media_channel",
        "rf_channel",
        "media",
        "reach",
    ]
    assert len(df_multi) == 2
    assert df_multi["media_channel"].tolist() == ["media_0", "media_0"]
    assert df_multi["rf_channel"].isna().all()
    assert df_multi["reach"].isna().all()
    assert log == [
        ("media", 2, {"geo": 1, "media_time": 2, "media_channel": 1}),
        ("reach", 0, {"geo": 1, "media_time": 2, "rf_channel": 0}),
    ]


def test_input_reader_handles_datetime64_coords_without_top_level_time_attr():
    dt_times = pd.date_range("2023-01-01", periods=4, freq="W")
    kpi = xr.DataArray(
        np.arange(4, dtype=float).reshape(1, 4),
        coords={"geo": ["us"], "time": dt_times},
        dims=("geo", "time"),
        name="kpi",
    )
    # Minimal SimpleNamespace without top-level input_data.time attribute.
    mmm = SimpleNamespace(input_data=SimpleNamespace(kpi=kpi))
    reader = InputDatasetReader(mmm, ModelMetadataInspector(mmm))

    df = reader.read_training_datasets(
        ["kpi"],
        AnalysisFilters(start_date=date(2023, 1, 8), end_date=date(2023, 1, 15)),
    )
    assert len(df) == 2
    assert df["kpi"].tolist() == [1.0, 2.0]
