"""Cached read-only metadata and schema inspection for a loaded Meridian model."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from google_meridian_mcp_server.domain.optimization import resolve_use_kpi
from google_meridian_mcp_server.meridian.dataset_mapper import (
    TRAINING_DATASETS,
    dataset_to_records,
)
from google_meridian_mcp_server.meridian.full_funnel.decomposition import rest_label


class _AsksForAnObjective(Protocol):
    """Anything that carries a ``use_kpi``: analysis filters and optimization configs."""

    use_kpi: bool | None


class ModelMetadataInspector:
    """Cached read-only schema, coordinate, and sizing inspector for a Meridian model."""

    def __init__(self, mmm: Any, mediators: Mapping[str, Any] | None = None) -> None:
        self._mmm = mmm
        self._mediators: dict[str, Any] = dict(sorted((mediators or {}).items()))

        self._is_national: bool | None = None
        self._has_revenue_per_kpi: bool | None = None
        self._data_inputs: dict[str, list[str]] | None = None
        self._geos_info: pd.DataFrame | None = None
        self._geo_names: list[str] | None = None
        self._time_values: list[str] | None = None
        self._time_dates: tuple[date, ...] | None = None
        self._media_time_dates: tuple[date, ...] | None = None
        self._paid_channels: list[str] | None = None
        self._all_channels: list[str] | None = None
        self._mediator_channels: dict[str, list[str]] = {}
        self._available_training_datasets: list[str] | None = None
        self._changepoints: dict[str, list[str]] | None = None
        self._changepoint_intervals: (
            dict[str, list[tuple[int, str, str, list[int]]]] | None
        ) = None
        self._overview: dict[str, Any] | None = None
        self._size_features: dict[str, int] | None = None

    @property
    def is_full_funnel(self) -> bool:
        return bool(self._mediators)

    @property
    def mediator_names(self) -> list[str]:
        return list(self._mediators)

    @property
    def rest_labels(self) -> dict[str, str]:
        return {name: rest_label(name) for name in self._mediators}

    def mediator_channels(self, name: str) -> list[str]:
        """Paid channels driving this mediator, in the stage-2 model's paid order."""
        if name not in self._mediator_channels:
            driving = {
                str(c) for c in self._mediators[name].input_data.get_all_paid_channels()
            }
            self._mediator_channels[name] = [
                c for c in self.paid_channels() if c in driving
            ]
        return list(self._mediator_channels[name])

    def paid_channels(self) -> list[str]:
        """Paid channels in Meridian order (media, then RF)."""
        if self._paid_channels is None:
            self._paid_channels = [
                str(c) for c in self._mmm.input_data.get_all_paid_channels()
            ]
        return list(self._paid_channels)

    def all_channels(self) -> list[str]:
        """All channels in include_non_paid_channels=True column order."""
        if self._all_channels is None:
            self._all_channels = [
                str(c) for c in self._mmm.input_data.get_all_channels()
            ]
        return list(self._all_channels)

    def is_national(self) -> bool:
        if self._is_national is None:
            value = getattr(self._mmm, "is_national", False)
            self._is_national = bool(value() if callable(value) else value)
        return self._is_national

    def has_revenue_per_kpi(self) -> bool:
        if self._has_revenue_per_kpi is None:
            self._has_revenue_per_kpi = (
                getattr(self._mmm.input_data, "revenue_per_kpi", None) is not None
            )
        return self._has_revenue_per_kpi

    def has_rf_channels(self) -> bool:
        return len(self.get_data_inputs()["rf_media"]) > 0

    def get_changepoints(self) -> dict[str, list[str]]:
        if self._changepoints is None:
            model_spec = getattr(self._mmm, "model_spec", None)
            if model_spec is None:
                model_spec = getattr(
                    getattr(self._mmm, "model_context", None), "model_spec", None
                )
            raw = getattr(model_spec, "changepoints", None)
            if not isinstance(raw, Mapping) or not raw:
                self._changepoints = {}
            else:
                normalized: dict[str, list[str]] = {}
                for channel, raw_dates in raw.items():
                    if not raw_dates:
                        continue
                    parsed = sorted(
                        {self._parse_single_date(value) for value in raw_dates}
                    )
                    if parsed:
                        normalized[str(channel)] = [d.isoformat() for d in parsed]
                if not normalized:
                    self._changepoints = {}
                else:
                    paid_order = self.paid_channels()
                    paid_set = set(paid_order)
                    ordered_channels = [
                        ch for ch in paid_order if ch in normalized
                    ] + sorted(ch for ch in normalized if ch not in paid_set)
                    self._changepoints = {ch: normalized[ch] for ch in ordered_channels}
        return {ch: list(dates) for ch, dates in self._changepoints.items()}

    def has_changepoints(self) -> bool:
        return bool(self.get_changepoints())

    def get_changepoint_intervals(
        self,
    ) -> dict[str, list[tuple[int, str, str, list[int]]]]:
        if self._changepoint_intervals is None:
            changepoints = self.get_changepoints()
            if not changepoints:
                self._changepoint_intervals = {}
            else:
                time_dates = self.get_time_dates()
                intervals: dict[str, list[tuple[int, str, str, list[int]]]] = {}
                for channel, cp_strs in changepoints.items():
                    cp_dates = [date.fromisoformat(s) for s in cp_strs]
                    n_cps = len(cp_dates)
                    channel_intervals: list[tuple[int, str, str, list[int]]] = []
                    for k in range(n_cps + 1):
                        if k == 0:
                            indices = [
                                idx
                                for idx, d_t in enumerate(time_dates)
                                if d_t < cp_dates[0]
                            ]
                        elif k == n_cps:
                            indices = [
                                idx
                                for idx, d_t in enumerate(time_dates)
                                if d_t >= cp_dates[-1]
                            ]
                        else:
                            indices = [
                                idx
                                for idx, d_t in enumerate(time_dates)
                                if cp_dates[k - 1] <= d_t < cp_dates[k]
                            ]
                        if not indices:
                            continue
                        channel_intervals.append(
                            (
                                k,
                                time_dates[indices[0]].isoformat(),
                                time_dates[indices[-1]].isoformat(),
                                indices,
                            )
                        )
                    intervals[channel] = channel_intervals
                self._changepoint_intervals = intervals
        return {
            ch: [
                (idx, start, end, list(t_idxs))
                for idx, start, end, t_idxs in channel_intervals
            ]
            for ch, channel_intervals in self._changepoint_intervals.items()
        }

    def resolve_use_kpi(
        self,
        request: _AsksForAnObjective,
        *,
        purpose: Literal["analysis", "optimization"] = "analysis",
    ) -> bool:
        """Resolve the effective objective for an analysis or optimization request."""
        return resolve_use_kpi(
            request.use_kpi,
            has_revenue_per_kpi=self.has_revenue_per_kpi(),
            purpose=purpose,
        )

    def get_geos_info(self) -> pd.DataFrame:
        if self._geos_info is None:
            input_data = self._mmm.input_data
            geos = getattr(input_data, "geo", None)
            population = getattr(input_data, "population", None)
            if geos is None or population is None:
                self._geos_info = pd.DataFrame(columns=["geo", "population"])
            else:
                self._geos_info = pd.DataFrame(
                    {
                        "geo": self._coord_values("geo"),
                        "population": self._numeric_values(population),
                    }
                ).sort_values("population", ascending=False, ignore_index=True)
        return self._geos_info

    def geo_names(self) -> list[str]:
        if self._geo_names is None:
            geos = self.get_geos_info()
            if "geo" not in geos.columns:
                self._geo_names = []
            else:
                self._geo_names = [str(geo) for geo in geos["geo"].tolist()]
        return list(self._geo_names)

    def get_time_values(self) -> list[str]:
        if self._time_values is None:
            self._time_values = [str(value) for value in self._raw_coord_values("time")]
        return list(self._time_values)

    def get_time_dates(self) -> tuple[date, ...]:
        if self._time_dates is None:
            self._time_dates = self._parse_dates("time")
        return self._time_dates

    def get_media_time_dates(self) -> tuple[date, ...]:
        if self._media_time_dates is None:
            self._media_time_dates = self._parse_dates("media_time")
        return self._media_time_dates

    def get_data_inputs(self) -> dict[str, list[str]]:
        if self._data_inputs is None:
            self._data_inputs = {
                "media": self._coord_values("media_channel"),
                "rf_media": self._coord_values("rf_channel"),
                "non_media": self._coord_values("non_media_channel"),
                "organic_media": self._coord_values("organic_media_channel"),
                "organic_rf_media": self._coord_values("organic_rf_channel"),
                "controls": self._coord_values("control_variable"),
            }
        return {k: list(v) for k, v in self._data_inputs.items()}

    def get_data_schema(self, include_kpi: bool = False) -> dict[str, dict | list[str]]:
        inputs = self.get_data_inputs()
        media_channels = inputs["media"]
        rf_channels = inputs["rf_media"]

        schema: dict[str, dict | list[str]] = OrderedDict(
            {
                "media": OrderedDict(
                    {
                        "impressions": media_channels,
                        "spend": [f"{channel}_spend" for channel in media_channels],
                    }
                ),
                "rf_media": OrderedDict(
                    {
                        "reach": [f"{channel}_reach" for channel in rf_channels],
                        "frequency": [
                            f"{channel}_frequency" for channel in rf_channels
                        ],
                        "spend": [f"{channel}_rf_spend" for channel in rf_channels],
                    }
                ),
                "non_media": inputs["non_media"],
                "organic_media": inputs["organic_media"],
                "organic_rf_media": inputs["organic_rf_media"],
                "controls": inputs["controls"],
            }
        )

        if include_kpi:
            input_data = self._mmm.input_data
            schema["kpi"] = (
                ["kpi"] if getattr(input_data, "kpi", None) is not None else []
            )
            schema["population"] = (
                ["population"]
                if getattr(input_data, "population", None) is not None
                else []
            )
            schema["revenue_per_kpi"] = (
                ["revenue_per_kpi"]
                if getattr(input_data, "revenue_per_kpi", None) is not None
                else []
            )

        return schema

    def get_available_training_datasets(self) -> list[str]:
        if self._available_training_datasets is None:
            input_data = self._mmm.input_data
            self._available_training_datasets = [
                dataset
                for dataset in TRAINING_DATASETS
                if getattr(input_data, dataset, None) is not None
            ]
        return list(self._available_training_datasets)

    def get_input_column_names(self, include_kpi: bool = True) -> list[str]:
        return self._flatten_schema_values(
            self.get_data_schema(include_kpi=include_kpi)
        )

    def get_model_overview(self) -> dict[str, Any]:
        if self._overview is None:
            time_values = self.get_time_values()
            data_inputs = self.get_data_inputs()
            media_channels = data_inputs["media"]
            rf_channels = data_inputs["rf_media"]
            organic_media = data_inputs["organic_media"]
            organic_rf = data_inputs["organic_rf_media"]
            geo_rows = dataset_to_records(self.get_geos_info())
            has_kpi = getattr(self._mmm.input_data, "kpi", None) is not None
            has_revenue = self.has_revenue_per_kpi()
            metric_views: list[str] = []
            if has_kpi:
                metric_views.append("kpi")
            if has_revenue:
                metric_views.append("revenue")

            overview: dict[str, Any] = {
                "model_type": "national" if self.is_national() else "geo",
                "is_national": self.is_national(),
                "time": {
                    "start": time_values[0] if time_values else None,
                    "end": time_values[-1] if time_values else None,
                    "count": len(time_values),
                    "values": time_values,
                },
                "geo_count": len(geo_rows),
                "geo_names": [str(row["geo"]) for row in geo_rows],
                "total_population": (
                    sum(row["population"] for row in geo_rows) if geo_rows else None
                ),
                "geos": geo_rows,
                "data_inputs": data_inputs,
                "media_channels": media_channels,
                "rf_channels": rf_channels,
                "total_channels": len(media_channels) + len(rf_channels),
                "organic_media": organic_media,
                "organic_rf": organic_rf,
                "data_schema": self.get_data_schema(include_kpi=True),
                "input_column_names": self.get_input_column_names(include_kpi=True),
                "available_training_datasets": self.get_available_training_datasets(),
                "metric_views": metric_views,
                "has_revenue_per_kpi": has_revenue,
                "has_changepoints": self.has_changepoints(),
            }
            if overview["has_changepoints"]:
                changepoints = self.get_changepoints()
                intervals = self.get_changepoint_intervals()
                overview["changepoints"] = {
                    ch: {
                        "dates": changepoints[ch],
                        "intervals": [
                            {
                                "interval": interval_idx,
                                "start_date": start_date,
                                "end_date": end_date,
                            }
                            for interval_idx, start_date, end_date, _ in intervals.get(
                                ch, []
                            )
                        ],
                    }
                    for ch in changepoints
                }
            overview["funnel"] = "full_funnel" if self.is_full_funnel else "single"
            if self.is_full_funnel:
                labels = self.rest_labels
                overview["full_funnel"] = {
                    "mediators": [
                        {
                            "name": name,
                            "driven_by": self.mediator_channels(name),
                            "brand_equity_label": labels[name],
                        }
                        for name in self.mediator_names
                    ]
                }
            self._overview = overview
        return self._overview

    def size_features(self) -> dict[str, int]:
        if self._size_features is None:
            inputs = self.get_data_inputs()
            n_channels = len(inputs["media"]) + len(inputs["rf_media"])
            posterior = self._mmm.inference_data.posterior
            sizes = dict(posterior.sizes)
            n_posterior_samples = int(sizes.get("chain", 1)) * int(sizes.get("draw", 1))
            features: dict[str, int] = {
                "n_geos": max(1, len(self.geo_names())),
                "n_time_units": max(1, len(self.get_time_values())),
                "n_channels": max(1, n_channels),
                "n_posterior_samples": max(1, n_posterior_samples),
            }
            if self.is_full_funnel:
                features["n_models"] = 1 + len(self._mediators)
            self._size_features = features
        return dict(self._size_features)

    def _coord_values(self, attr: str) -> list[str]:
        return [str(value) for value in self._raw_coord_values(attr)]

    def _raw_coord_values(self, attr: str) -> list[Any]:
        values = getattr(self._mmm.input_data, attr, None)
        if values is None:
            return []

        raw = np.asarray(values).reshape(-1).tolist()
        if not isinstance(raw, list):
            raw = [raw]
        return [self._to_python(value) for value in raw]

    @staticmethod
    def _parse_single_date(value: Any) -> date:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, (pd.Timestamp, np.datetime64)):
            return pd.Timestamp(value).date()
        text = str(value)
        try:
            return date.fromisoformat(text[:10])
        except ValueError:
            return pd.Timestamp(text).date()

    def _parse_dates(self, attr: str) -> tuple[date, ...]:
        raw = self._raw_coord_values(attr)
        return tuple(self._parse_single_date(value) for value in raw)

    def _numeric_values(self, values: Any) -> list[int | float]:
        numeric = []
        for value in np.asarray(values).reshape(-1).tolist():
            parsed = self._to_python(value)
            numeric.append(parsed if isinstance(parsed, (int, float)) else 0)
        return numeric

    @staticmethod
    def _flatten_schema_values(schema: dict[str, dict | list[str]]) -> list[str]:
        flattened: list[str] = []

        def _append(values: Iterable[str]) -> None:
            for value in values:
                if value not in flattened:
                    flattened.append(value)

        for value in schema.values():
            if isinstance(value, dict):
                for nested in value.values():
                    _append(nested)
                continue
            _append(value)

        return flattened

    @staticmethod
    def _to_python(value: Any) -> Any:
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        if isinstance(value, np.datetime64):
            return pd.Timestamp(value).isoformat()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return value
