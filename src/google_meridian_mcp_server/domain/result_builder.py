"""Columnar table and spend-scenario formatters (Meridian-free, worker/test only).

Lives in ``domain/`` so worker dispatch (``execution/analysis_ops.py``) can shape
responses directly without importing ``services/``. Must never be imported by
server-side modules that boot without pandas/numpy.
"""

from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


class TableResultBuilder:
    """Formats pandas DataFrames and record dicts into columnar MCP responses."""

    @staticmethod
    def _envelope(
        *,
        model_id: str,
        columns: list[str],
        rows: list[list[Any]],
        output_type: str | None = None,
        dataset: str | None = None,
        datasets: list[str] | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {"model_id": model_id}
        if output_type is not None:
            result["output_type"] = output_type
        if dataset is not None:
            result["dataset"] = dataset
        if datasets is not None:
            result["datasets"] = datasets
        result["columns"] = columns
        result["rows"] = rows
        result["row_count"] = len(rows)
        return result

    @staticmethod
    def round_measure(value: Any) -> Any:
        """Normalize a single cell scalar for JSON wire output.

        Bools and ints pass through as native Python types; finite floats round
        to 6 significant figures (with ``±0.0`` normalized to ``0.0``);
        non-finite floats (``NaN``, ``±Inf``) and pandas missing sentinels
        (``pd.NaT``, ``pd.NA``) become ``None``; timestamps/dates become
        ISO-8601 strings.
        """
        if value is None or value is pd.NaT or value is pd.NA:
            return None
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (float, np.floating)):
            f = float(value)
            if not math.isfinite(f):
                return None
            if f == 0.0:
                return 0.0
            return float(f"{f:.6g}")
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        return value

    @staticmethod
    def _ordered_columns(rows: list[dict[str, Any]]) -> list[str]:
        seen: dict[str, None] = {}
        for row in rows:
            for column in row:
                seen.setdefault(column, None)
        return list(seen)

    @classmethod
    def _convert_column(cls, series: pd.Series) -> list[Any]:
        dtype = series.dtype

        if pd.api.types.is_bool_dtype(dtype):
            if isinstance(dtype, pd.BooleanDtype):
                if series.isna().any():
                    return [None if pd.isna(v) else bool(v) for v in series]
                return series.to_numpy(dtype=bool).tolist()
            return series.to_numpy(dtype=bool).tolist()

        if pd.api.types.is_integer_dtype(dtype):
            if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                if series.isna().any():
                    return [None if pd.isna(v) else int(v) for v in series]
            return series.to_numpy().tolist()

        if pd.api.types.is_float_dtype(dtype):
            arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
            isfinite = math.isfinite
            return [
                None if not isfinite(v) else (0.0 if v == 0.0 else float(f"{v:.6g}"))
                for v in arr.tolist()
            ]

        if isinstance(
            dtype, pd.DatetimeTZDtype
        ) or pd.api.types.is_datetime64_any_dtype(dtype):
            return [None if pd.isna(v) else v.isoformat() for v in series]

        if isinstance(dtype, pd.StringDtype):
            if not series.isna().any():
                return series.tolist()
            return [None if pd.isna(v) else str(v) for v in series]

        round_measure = cls.round_measure
        return [round_measure(v) for v in series.tolist()]

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        model_id: str,
        output_type: str | None = None,
        dataset: str | None = None,
        datasets: list[str] | None = None,
    ) -> dict[str, Any]:
        """Convert a DataFrame directly to a columnar response without row dicts."""
        if df.empty:
            return cls._envelope(
                model_id=model_id,
                output_type=output_type,
                dataset=dataset,
                datasets=datasets,
                columns=[],
                rows=[],
            )
        columns = [str(col) for col in df.columns]
        col_lists = [
            cls._convert_column(df.iloc[:, idx]) for idx in range(len(columns))
        ]
        rows = [list(r) for r in zip(*col_lists, strict=False)]
        return cls._envelope(
            model_id=model_id,
            output_type=output_type,
            dataset=dataset,
            datasets=datasets,
            columns=columns,
            rows=rows,
        )

    @classmethod
    def from_records(
        cls,
        rows: list[dict[str, Any]],
        *,
        model_id: str,
        output_type: str | None = None,
        dataset: str | None = None,
        datasets: list[str] | None = None,
    ) -> dict[str, Any]:
        """Convert a list of record dicts to a columnar response."""
        columns = cls._ordered_columns(rows)
        round_measure = cls.round_measure
        shaped_rows = [
            [round_measure(row.get(column)) for column in columns] for row in rows
        ]
        return cls._envelope(
            model_id=model_id,
            output_type=output_type,
            dataset=dataset,
            datasets=datasets,
            columns=columns,
            rows=shaped_rows,
        )


class SpendScenarioFormatter:
    """Formats ``get_spend_scenario`` summary payloads with 6-sig-fig rounding."""

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float | None:
        if not denominator:
            return None
        ratio = numerator / denominator
        return ratio if math.isfinite(ratio) else None

    @classmethod
    def _round_value(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: cls._round_value(inner) for key, inner in value.items()}
        return TableResultBuilder.round_measure(value)

    @classmethod
    def build(
        cls,
        *,
        model_id: str,
        channel: str,
        channel_type: str,
        outcome_mode: str,
        base_spend: float,
        spend_increase: float,
        new_spend: float,
        base_outcome: dict[str, Any],
        new_outcome: dict[str, Any],
    ) -> dict[str, Any]:
        b = base_outcome["mean"]
        n = new_outcome["mean"]
        delta = n - b
        if outcome_mode == "revenue":
            efficiency = cls._safe_ratio(b, base_spend)
            marginal_efficiency = cls._safe_ratio(delta, spend_increase)
            efficiency_at_new = cls._safe_ratio(n, new_spend)
        else:
            efficiency = cls._safe_ratio(base_spend, b)
            marginal_efficiency = cls._safe_ratio(spend_increase, delta)
            efficiency_at_new = cls._safe_ratio(new_spend, n)

        summary = {
            "model_id": model_id,
            "channel": channel,
            "channel_type": channel_type,
            "outcome_mode": outcome_mode,
            "base_spend": base_spend,
            "spend_increase": spend_increase,
            "new_spend": new_spend,
            "spend_increase_pct": cls._safe_ratio(100.0 * spend_increase, base_spend),
            "base_outcome": base_outcome,
            "new_outcome": new_outcome,
            "expected_outcome_increase": delta,
            "expected_outcome_increase_pct": cls._safe_ratio(100.0 * delta, b),
            "efficiency": efficiency,
            "marginal_efficiency": marginal_efficiency,
            "efficiency_at_new": efficiency_at_new,
        }
        return {key: cls._round_value(value) for key, value in summary.items()}
