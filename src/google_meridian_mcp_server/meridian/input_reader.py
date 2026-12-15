"""Pre-sliced xarray input dataset reader for training and channel data."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from google_meridian_mcp_server.domain.filters import (
    TRAINING_DATASETS,
    AnalysisFilters,
)

if TYPE_CHECKING:
    from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector

_TIME_DIMS = ("time", "media_time")
_CHANNEL_SUFFIX = "_channel"

CHANNEL_DATA_COLUMNS = [
    "channel",
    "channel_type",
    "geo",
    "time",
    "impressions",
    "spend",
    "reach",
    "frequency",
    "rf_spend",
    "value",
]

# (channel_type, channel_coord, [(array_attr, value_column), ...])
CHANNEL_DATA_SOURCES = [
    (
        "paid_media",
        "media_channel",
        [("media", "impressions"), ("media_spend", "spend")],
    ),
    (
        "rf",
        "rf_channel",
        [("reach", "reach"), ("frequency", "frequency"), ("rf_spend", "rf_spend")],
    ),
    ("organic_media", "organic_media_channel", [("organic_media", "impressions")]),
    (
        "organic_rf",
        "organic_rf_channel",
        [("organic_reach", "reach"), ("organic_frequency", "frequency")],
    ),
    ("non_media", "non_media_channel", [("non_media_treatments", "value")]),
]


def _is_channel_dim(dim: str) -> bool:
    return dim == "channel" or dim.endswith(_CHANNEL_SUFFIX)


def _coord_strings(values: Any) -> list[str]:
    raw = np.asarray(values).reshape(-1).tolist()
    if not isinstance(raw, list):
        raw = [raw]
    return [str(value) for value in raw]


def _parse_date_values(raw_values: Any) -> tuple[date, ...]:
    arr = np.asarray(raw_values).reshape(-1)
    if arr.size == 0:
        return ()
    if np.issubdtype(arr.dtype, np.datetime64):
        return tuple(pd.DatetimeIndex(arr).date.tolist())

    raw = arr.tolist()
    if not isinstance(raw, list):
        raw = [raw]
    parsed: list[date] = []
    for value in raw:
        if isinstance(value, pd.Timestamp):
            parsed.append(value.date())
            continue
        if isinstance(value, datetime):
            parsed.append(value.date())
            continue
        if isinstance(value, date):
            parsed.append(value)
            continue
        text = str(value)
        try:
            parsed.append(date.fromisoformat(text[:10]))
        except ValueError:
            parsed.append(pd.Timestamp(text).date())
    return tuple(parsed)


def _array_dim_names(data_array: Any, dataset: str) -> set[str]:
    dims = {str(dim) for dim in data_array.dims}
    coords = getattr(data_array, "coords", None)
    if coords is not None:
        dims |= {str(coord) for coord in coords if str(coord) != dataset}
    return dims


class InputDatasetReader:
    """Reads Meridian input datasets by pre-slicing xarray coords before Pandas."""

    def __init__(
        self,
        mmm: Any,
        metadata: ModelMetadataInspector | None = None,
    ) -> None:
        self._mmm = mmm
        self._metadata = metadata
        self._time_dates_cache: dict[str, tuple[date, ...]] = {}

    def _cached_model_dates(self, dim: str) -> tuple[date, ...]:
        if dim in self._time_dates_cache:
            return self._time_dates_cache[dim]

        parsed: tuple[date, ...] = ()
        if self._metadata is not None and dim in _TIME_DIMS:
            try:
                parsed = (
                    self._metadata.get_time_dates()
                    if dim == "time"
                    else self._metadata.get_media_time_dates()
                )
            except (ValueError, OverflowError):
                raw_coord = getattr(self._mmm.input_data, dim, None)
                parsed = _parse_date_values(raw_coord) if raw_coord is not None else ()
        else:
            raw_coord = getattr(self._mmm.input_data, dim, None)
            parsed = _parse_date_values(raw_coord) if raw_coord is not None else ()

        self._time_dates_cache[dim] = parsed
        return parsed

    def _dim_dates(self, data_array: Any, dim: str) -> tuple[date, ...]:
        coord = data_array.coords[dim]
        dim_len = len(coord)
        cached = self._cached_model_dates(dim)
        if cached and len(cached) == dim_len:
            return cached
        return _parse_date_values(coord)

    def _plan_slices(
        self,
        arrays: Sequence[tuple[str, Any]],
        filters: AnalysisFilters,
    ) -> tuple[list[tuple[str, Any, dict[str, list[int]]]], bool]:
        """Compute per-array .isel() indexers and evaluate the empty pre-slice guard."""
        geo_set = {str(geo) for geo in filters.geos}
        channel_set = {str(channel) for channel in filters.channels}
        start_date = filters.start_date
        end_date = filters.end_date
        has_date_filter = start_date is not None or end_date is not None

        geo_dim_seen = False
        geo_matched = False
        time_dim_seen = False
        time_matched = False
        channel_dim_seen = False
        channel_matched = False

        planned: list[tuple[str, Any, dict[str, list[int]]]] = []

        for label, data_array in arrays:
            dims = tuple(str(dim) for dim in data_array.dims)
            indexers: dict[str, list[int]] = {}

            if geo_set and "geo" in dims:
                geo_dim_seen = True
                indices = [
                    i
                    for i, value in enumerate(_coord_strings(data_array.coords["geo"]))
                    if value in geo_set
                ]
                if indices:
                    geo_matched = True
                indexers["geo"] = indices

            if has_date_filter:
                for dim in dims:
                    if dim in _TIME_DIMS:
                        time_dim_seen = True
                        dates = self._dim_dates(data_array, dim)
                        indices = [
                            i
                            for i, d in enumerate(dates)
                            if (start_date is None or d >= start_date)
                            and (end_date is None or d <= end_date)
                        ]
                        if indices:
                            time_matched = True
                        indexers[dim] = indices

            if channel_set:
                for dim in dims:
                    if _is_channel_dim(dim):
                        channel_dim_seen = True
                        indices = [
                            i
                            for i, value in enumerate(
                                _coord_strings(data_array.coords[dim])
                            )
                            if value in channel_set
                        ]
                        if indices:
                            channel_matched = True
                        indexers[dim] = indices

            planned.append((label, data_array, indexers))

        is_empty = (
            (bool(geo_set) and geo_dim_seen and not geo_matched)
            or (has_date_filter and time_dim_seen and not time_matched)
            or (bool(channel_set) and channel_dim_seen and not channel_matched)
        )
        return planned, is_empty

    def read_training_datasets(
        self,
        datasets: Sequence[str],
        filters: AnalysisFilters | None = None,
    ) -> pd.DataFrame:
        """Extract and outer-join requested training datasets with xarray pre-slicing."""
        if not datasets:
            raise ValueError("At least one dataset must be requested")

        ordered_datasets = list(dict.fromkeys(datasets))
        invalid_datasets = [
            dataset for dataset in ordered_datasets if dataset not in TRAINING_DATASETS
        ]
        if invalid_datasets:
            raise ValueError(f"Unknown dataset '{invalid_datasets[0]}'")

        input_data = self._mmm.input_data
        present: list[tuple[str, Any]] = []
        missing_datasets: list[str] = []

        for dataset in ordered_datasets:
            data_array = getattr(input_data, dataset, None)
            if data_array is None:
                missing_datasets.append(dataset)
            else:
                present.append((dataset, data_array))

        if not present:
            return pd.DataFrame()

        # Verify join compatibility before short-circuiting empty pre-slices so
        # incompatible dataset pairs always raise the exact ValueError contract.
        seen_dims: set[str] = set()
        for idx, (dataset, data_array) in enumerate(present):
            array_dims = _array_dim_names(data_array, dataset)
            if idx == 0:
                seen_dims = set(array_dims)
            else:
                if not (seen_dims & array_dims):
                    raise ValueError(
                        f"Unable to merge dataset '{dataset}' because it shares no dimension columns with prior selections"
                    )
                seen_dims |= array_dims

        active_filters = filters if filters is not None else AnalysisFilters()
        planned, is_empty = self._plan_slices(present, active_filters)
        if is_empty:
            return pd.DataFrame()

        merged: pd.DataFrame | None = None
        for dataset, data_array, indexers in planned:
            sliced = data_array.isel(**indexers) if indexers else data_array
            current = sliced.to_dataframe(name=dataset).reset_index()
            if merged is None:
                merged = current
                continue

            join_keys = [
                column
                for column in current.columns
                if column != dataset and column in merged.columns
            ]
            if not join_keys:
                raise ValueError(
                    f"Unable to merge dataset '{dataset}' because it shares no dimension columns with prior selections"
                )
            merged = merged.merge(current, how="outer", on=join_keys)

        if merged is None:
            return pd.DataFrame()

        for dataset in missing_datasets:
            if dataset not in merged.columns:
                merged[dataset] = None

        ordered_columns = [
            column for column in merged.columns if column not in ordered_datasets
        ] + ordered_datasets
        return merged.reindex(columns=ordered_columns)

    def read_channel_data(
        self,
        filters: AnalysisFilters | None = None,
    ) -> pd.DataFrame:
        """Extract channel-keyed inputs as one unified long table with pre-slicing."""
        input_data = self._mmm.input_data
        active_filters = filters if filters is not None else AnalysisFilters()
        channel_set = {str(channel) for channel in active_filters.channels}
        type_frames: list[pd.DataFrame] = []

        for channel_type, channel_coord, sources in CHANNEL_DATA_SOURCES:
            if channel_set:
                coord_array = getattr(input_data, channel_coord, None)
                if coord_array is not None and not any(
                    value in channel_set for value in _coord_strings(coord_array)
                ):
                    continue

            type_sources: list[tuple[str, Any]] = []
            for array_attr, value_column in sources:
                array = getattr(input_data, array_attr, None)
                if array is None:
                    continue
                dims = tuple(str(dim) for dim in array.dims)
                coords = getattr(array, "coords", ())
                if channel_coord not in dims and channel_coord not in coords:
                    continue
                type_sources.append((value_column, array))

            if not type_sources:
                continue

            planned, is_empty = self._plan_slices(type_sources, active_filters)
            if is_empty:
                continue

            merged: pd.DataFrame | None = None
            for value_column, array, indexers in planned:
                if any(len(indices) == 0 for indices in indexers.values()):
                    continue
                sliced = array.isel(**indexers) if indexers else array
                frame = sliced.to_dataframe(name=value_column).reset_index()
                if channel_coord not in frame.columns:
                    continue
                frame = frame.rename(columns={channel_coord: "channel"})
                if "media_time" in frame.columns:
                    frame = frame.rename(columns={"media_time": "time"})
                keep = [
                    column
                    for column in ("channel", "geo", "time", value_column)
                    if column in frame.columns
                ]
                frame = frame[keep]
                if merged is None:
                    merged = frame
                else:
                    join_keys = [
                        column
                        for column in merged.columns
                        if column in frame.columns and column != value_column
                    ]
                    merged = merged.merge(frame, how="outer", on=join_keys)

            if merged is None:
                continue
            merged["channel_type"] = channel_type
            type_frames.append(merged)

        if not type_frames:
            return pd.DataFrame(columns=CHANNEL_DATA_COLUMNS)

        combined = pd.concat(type_frames, ignore_index=True, sort=False)
        return combined.reindex(columns=CHANNEL_DATA_COLUMNS)
