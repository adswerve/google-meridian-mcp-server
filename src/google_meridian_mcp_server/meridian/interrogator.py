"""Model metadata extraction and shared Meridian helpers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any, Literal, Protocol

import pandas as pd

from google_meridian_mcp_server.domain.optimization import resolve_use_kpi
from google_meridian_mcp_server.meridian.loaded_model import AnalyzerSet, LoadedModel
from google_meridian_mcp_server.meridian.metadata import ModelMetadataInspector


class _AsksForAnObjective(Protocol):
    """Anything that carries a ``use_kpi``: analysis filters and optimization configs."""

    use_kpi: bool | None


class MeridianInterrogator:
    """Shared accessors over a loaded Meridian model."""

    def __init__(
        self,
        mmm: LoadedModel | Any,
        mediators: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(mmm, LoadedModel):
            self._loaded: LoadedModel | None = mmm
            self._mmm = mmm.mmm
            self._mediators: dict[str, Any] = dict(mmm.mediators)
            self._analyzers = mmm.analyzers
            self._metadata = mmm.metadata
        else:
            self._loaded = None
            self._mmm = mmm
            # Full funnel: stage-1 mediator models keyed by the stage-2 organic channel
            # they model. Sorted so every derived list is deterministic.
            self._mediators = dict(sorted((mediators or {}).items()))
            self._analyzers = AnalyzerSet(mmm, self._mediators)
            self._metadata = ModelMetadataInspector(mmm, self._mediators)

    def _ensure_analyzers(self) -> AnalyzerSet:
        analyzers = getattr(self, "_analyzers", None)
        if analyzers is None:
            analyzers = AnalyzerSet(self._mmm, getattr(self, "_mediators", None))
            self._analyzers = analyzers
        return analyzers

    def _ensure_metadata(self) -> ModelMetadataInspector:
        metadata = getattr(self, "_metadata", None)
        if metadata is None:
            metadata = ModelMetadataInspector(
                self._mmm, getattr(self, "_mediators", None)
            )
            self._metadata = metadata
        return metadata

    @property
    def is_full_funnel(self) -> bool:
        metadata = getattr(self, "_metadata", None)
        if metadata is not None:
            return metadata.is_full_funnel
        return bool(getattr(self, "_mediators", {}))

    @property
    def mediator_names(self) -> list[str]:
        metadata = getattr(self, "_metadata", None)
        if metadata is not None:
            return metadata.mediator_names
        return list(sorted(getattr(self, "_mediators", {})))

    def mediator_channels(self, name: str) -> list[str]:
        """Paid channels driving this mediator, in the stage-2 model's paid order."""
        return self._ensure_metadata().mediator_channels(name)

    def paid_channels(self) -> list[str]:
        """Paid channels in Meridian order (media, then RF)."""
        return self._ensure_metadata().paid_channels()

    def all_channels(self) -> list[str]:
        """All channels in include_non_paid_channels=True column order."""
        return self._ensure_metadata().all_channels()

    @property
    def rest_labels(self) -> dict[str, str]:
        return self._ensure_metadata().rest_labels

    def _get_analyzer(self):
        return self._ensure_analyzers().primary

    def _get_direct_analyzer(self):
        """Plain stage-2 analyzer (direct effects only); the analyzer itself if single."""
        return self._ensure_analyzers().direct

    def _get_single_mediator_analyzer(self, name: str):
        return self._ensure_analyzers().single_mediator(name)

    def _get_stage1_analyzer(self, name: str):
        """Plain analyzer over one mediator model (native mediator units)."""
        return self._ensure_analyzers().stage1(name)

    def is_national(self) -> bool:
        return self._ensure_metadata().is_national()

    def has_revenue_per_kpi(self) -> bool:
        return self._ensure_metadata().has_revenue_per_kpi()

    def has_rf_channels(self) -> bool:
        return self._ensure_metadata().has_rf_channels()

    # What this interrogator is asked for, which only words a refused objective.
    objective_purpose: Literal["analysis", "optimization"] = "analysis"

    def resolve_use_kpi(self, request: _AsksForAnObjective) -> bool:
        """The objective every analysis and optimization of this model runs under.

        The one resolution (``domain.optimization.resolve_use_kpi``): an omitted
        ``use_kpi`` takes the model's native objective, and an explicit ``false`` on a
        model without revenue per KPI is refused with ``objective_not_available``.
        """
        return resolve_use_kpi(
            request.use_kpi,
            has_revenue_per_kpi=self.has_revenue_per_kpi(),
            purpose=self.objective_purpose,
        )

    def get_geos_info(self) -> pd.DataFrame:
        return self._ensure_metadata().get_geos_info()

    def geo_names(self) -> list[str]:
        return self._ensure_metadata().geo_names()

    def get_time_values(self) -> list[str]:
        return self._ensure_metadata().get_time_values()

    def get_time_dates(self) -> tuple[date, ...]:
        return self._ensure_metadata().get_time_dates()

    def get_media_time_dates(self) -> tuple[date, ...]:
        return self._ensure_metadata().get_media_time_dates()

    def get_data_inputs(self) -> dict[str, list[str]]:
        return self._ensure_metadata().get_data_inputs()

    def get_data_schema(self, include_kpi: bool = False) -> dict[str, dict | list[str]]:
        return self._ensure_metadata().get_data_schema(include_kpi=include_kpi)

    def get_available_training_datasets(self) -> list[str]:
        return self._ensure_metadata().get_available_training_datasets()

    def get_input_column_names(self, include_kpi: bool = True) -> list[str]:
        return self._ensure_metadata().get_input_column_names(include_kpi=include_kpi)

    def get_model_overview(self) -> dict[str, Any]:
        return self._ensure_metadata().get_model_overview()

    def size_features(self) -> dict[str, int]:
        return self._ensure_metadata().size_features()

    def get_data(
        self,
        agg_geos: bool = True,
        geos: list[str] | None = None,
        dt_start: str | None = None,
        dt_end: str | None = None,
    ) -> pd.DataFrame:
        """Return the model input data as one wide dataframe."""
        input_data = self._mmm.input_data
        frames: list[pd.DataFrame] = []

        if getattr(input_data, "kpi", None) is not None:
            frames.append(self._to_dataframe(input_data.kpi, "kpi"))
        if getattr(input_data, "revenue_per_kpi", None) is not None:
            frames.append(
                self._to_dataframe(input_data.revenue_per_kpi, "revenue_per_kpi")
            )
        if getattr(input_data, "population", None) is not None:
            frames.append(self._build_population_df())
        if getattr(input_data, "media", None) is not None:
            frames.extend(self._extract_media_data())
        if getattr(input_data, "reach", None) is not None:
            frames.extend(self._extract_rf_media_data())
        if getattr(input_data, "organic_media", None) is not None:
            frames.extend(self._extract_organic_media_data())
        if getattr(input_data, "organic_reach", None) is not None:
            frames.extend(self._extract_organic_rf_data())
        if getattr(input_data, "non_media_treatments", None) is not None:
            frames.extend(self._extract_non_media_data())
        if getattr(input_data, "controls", None) is not None:
            frames.extend(self._extract_controls_data())

        if not frames:
            return pd.DataFrame()

        data = pd.concat(frames, axis=1)
        if isinstance(data.index, pd.MultiIndex):
            data = data.sort_index(level=["time", "geo"], ascending=[True, True])

        if geos is not None and isinstance(data.index, pd.MultiIndex):
            data = data[data.index.get_level_values("geo").isin(geos)]

        if dt_start is not None or dt_end is not None:
            data = self._filter_data_by_date_range(data, dt_start, dt_end)

        if agg_geos and isinstance(data.index, pd.MultiIndex):
            data = data.groupby(level="time").sum()

        return data

    def _coord_values(self, attr: str) -> list[str]:
        return self._ensure_metadata()._coord_values(attr)

    def _build_population_df(self) -> pd.DataFrame:
        input_data = self._mmm.input_data
        time_df = self._to_dataframe(input_data.time, "time").reset_index(drop=True)
        population_df = self._to_dataframe(
            input_data.population, "population"
        ).reset_index()
        time_df["join_key"] = 0
        population_df["join_key"] = 0
        population = time_df.merge(population_df, on="join_key", how="outer")
        population.set_index(["geo", "time"], inplace=True)
        return population.drop(columns="join_key")

    def _extract_media_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("media_channel")
        result: list[pd.DataFrame] = []

        media_df = self._to_dataframe(input_data.media, "media").reset_index()
        for channel in channels:
            channel_df = media_df[media_df.media_channel == channel].copy()
            channel_df[channel] = channel_df["media"]
            channel_df["time"] = channel_df["media_time"]
            channel_df.drop(
                columns=["media_channel", "media", "media_time"], inplace=True
            )
            channel_df.set_index(["geo", "time"], inplace=True)
            result.append(channel_df)

        spend_df = self._to_dataframe(
            input_data.media_spend, "media_spend"
        ).reset_index()
        for channel in channels:
            channel_df = spend_df[spend_df.media_channel == channel].copy()
            channel_df[f"{channel}_spend"] = channel_df["media_spend"]
            channel_df.drop(columns=["media_channel", "media_spend"], inplace=True)
            channel_df.set_index(["geo", "time"], inplace=True)
            result.append(channel_df)

        return result

    def _extract_rf_media_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("rf_channel")
        result: list[pd.DataFrame] = []

        if input_data.reach is not None:
            reach_df = self._to_dataframe(input_data.reach, "reach").reset_index()
            for channel in channels:
                channel_df = reach_df[reach_df.rf_channel == channel].copy()
                channel_df[f"{channel}_reach"] = channel_df["reach"]
                if "media_time" in channel_df.columns:
                    channel_df["time"] = channel_df["media_time"]
                    channel_df.drop(columns=["media_time"], inplace=True)
                channel_df.drop(columns=["rf_channel", "reach"], inplace=True)
                channel_df.set_index(["geo", "time"], inplace=True)
                result.append(channel_df)

        if input_data.frequency is not None:
            frequency_df = self._to_dataframe(
                input_data.frequency, "frequency"
            ).reset_index()
            for channel in channels:
                channel_df = frequency_df[frequency_df.rf_channel == channel].copy()
                channel_df[f"{channel}_frequency"] = channel_df["frequency"]
                if "media_time" in channel_df.columns:
                    channel_df["time"] = channel_df["media_time"]
                    channel_df.drop(columns=["media_time"], inplace=True)
                channel_df.drop(columns=["rf_channel", "frequency"], inplace=True)
                channel_df.set_index(["geo", "time"], inplace=True)
                result.append(channel_df)

        if input_data.rf_spend is not None:
            spend_df = self._to_dataframe(input_data.rf_spend, "rf_spend").reset_index()
            for channel in channels:
                channel_df = spend_df[spend_df.rf_channel == channel].copy()
                channel_df[f"{channel}_rf_spend"] = channel_df["rf_spend"]
                channel_df.drop(columns=["rf_channel", "rf_spend"], inplace=True)
                channel_df.set_index(["geo", "time"], inplace=True)
                result.append(channel_df)

        return result

    def _extract_organic_media_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("organic_media_channel")
        organic_df = self._to_dataframe(
            input_data.organic_media, "organic_media"
        ).reset_index()
        result: list[pd.DataFrame] = []

        for channel in channels:
            channel_df = organic_df[organic_df.organic_media_channel == channel].copy()
            channel_df[channel] = channel_df["organic_media"]
            channel_df["time"] = channel_df["media_time"]
            channel_df.drop(
                columns=["organic_media_channel", "organic_media", "media_time"],
                inplace=True,
            )
            channel_df.set_index(["geo", "time"], inplace=True)
            result.append(channel_df)

        return result

    def _extract_organic_rf_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("organic_rf_channel")
        result: list[pd.DataFrame] = []

        if input_data.organic_reach is not None:
            reach_df = self._to_dataframe(
                input_data.organic_reach, "organic_reach"
            ).reset_index()
            for channel in channels:
                channel_df = reach_df[reach_df.organic_rf_channel == channel].copy()
                channel_df[f"{channel}_organic_reach"] = channel_df["organic_reach"]
                if "media_time" in channel_df.columns:
                    channel_df["time"] = channel_df["media_time"]
                    channel_df.drop(columns=["media_time"], inplace=True)
                channel_df.drop(
                    columns=["organic_rf_channel", "organic_reach"], inplace=True
                )
                channel_df.set_index(["geo", "time"], inplace=True)
                result.append(channel_df)

        if input_data.organic_frequency is not None:
            frequency_df = self._to_dataframe(
                input_data.organic_frequency, "organic_frequency"
            ).reset_index()
            for channel in channels:
                channel_df = frequency_df[
                    frequency_df.organic_rf_channel == channel
                ].copy()
                channel_df[f"{channel}_organic_frequency"] = channel_df[
                    "organic_frequency"
                ]
                if "media_time" in channel_df.columns:
                    channel_df["time"] = channel_df["media_time"]
                    channel_df.drop(columns=["media_time"], inplace=True)
                channel_df.drop(
                    columns=["organic_rf_channel", "organic_frequency"], inplace=True
                )
                channel_df.set_index(["geo", "time"], inplace=True)
                result.append(channel_df)

        return result

    def _extract_non_media_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("non_media_channel")
        non_media_df = self._to_dataframe(
            input_data.non_media_treatments, "non_media_treatments"
        ).reset_index()
        result: list[pd.DataFrame] = []

        for channel in channels:
            channel_df = non_media_df[non_media_df.non_media_channel == channel].copy()
            channel_df[channel] = channel_df["non_media_treatments"]
            channel_df.drop(
                columns=["non_media_channel", "non_media_treatments"], inplace=True
            )
            channel_df.set_index(["geo", "time"], inplace=True)
            result.append(channel_df)

        return result

    def _extract_controls_data(self) -> list[pd.DataFrame]:
        input_data = self._mmm.input_data
        channels = self._coord_values("control_variable")
        controls_df = self._to_dataframe(input_data.controls, "controls").reset_index()
        result: list[pd.DataFrame] = []

        for channel in channels:
            channel_df = controls_df[controls_df.control_variable == channel].copy()
            channel_df[channel] = channel_df["controls"]
            channel_df.drop(columns=["control_variable", "controls"], inplace=True)
            channel_df.set_index(["geo", "time"], inplace=True)
            result.append(channel_df)

        return result

    @staticmethod
    def _filter_data_by_date_range(
        data: pd.DataFrame, dt_start: str | None, dt_end: str | None
    ) -> pd.DataFrame:
        if data.empty:
            return data

        if isinstance(data.index, pd.MultiIndex):
            time_values = pd.to_datetime(data.index.get_level_values("time"))
        else:
            time_values = pd.to_datetime(data.index)

        mask = pd.Series(True, index=data.index)
        if dt_start is not None:
            mask &= time_values >= pd.Timestamp(dt_start)
        if dt_end is not None:
            mask &= time_values <= pd.Timestamp(dt_end)

        return data.loc[mask.to_numpy()]

    @staticmethod
    def _to_dataframe(data: Any, name: str) -> pd.DataFrame:
        try:
            return data.to_dataframe(name=name)
        except TypeError:
            return data.to_dataframe()

    _to_python = staticmethod(ModelMetadataInspector._to_python)
