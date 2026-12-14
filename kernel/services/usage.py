"""Token usage, cache hit rate, estimated cost, and background budget statistics."""

from __future__ import annotations

from typing import Any, Optional

from kernel import time_utils
from kernel.config import KernelConfig
from kernel.services.budget import BackgroundBudgetGuard
from kernel.storage.repositories import KernelRepository


class UsageService:
    """Compute usage totals, cache hit rates, and cost estimates from usage_records."""

    def __init__(
        self,
        repo: KernelRepository,
        config: KernelConfig,
        budget: BackgroundBudgetGuard,
    ) -> None:
        self._repo = repo
        self._config = config
        self._budget = budget

    def get_stats(
        self,
        *,
        scope: str = "day",
        user_id: Optional[str] = None,
        now_date: Optional[str] = None,
    ) -> dict[str, Any]:
        date_str = now_date or time_utils.local_date_str(self._config.timezone)
        totals = self._repo.get_usage_stats(
            scope=scope, user_id=user_id, now_date=date_str
        )

        input_rate = self._config.pricing_input_per_1m
        output_rate = self._config.pricing_output_per_1m
        cached_rate = self._config.pricing_cached_input_per_1m
        exchange_rate = self._config.pricing_usd_to_cny or 7.2
        currency = "USD" if self._config.pricing_currency.upper() == "USD" else "CNY"
        budget_amt = self._config.monthly_budget

        def _cost(counts: dict[str, Any]) -> float:
            cached = int(counts.get("cached_tokens", 0))
            uncached = max(0, int(counts.get("prompt_tokens", 0)) - cached)
            completion = int(counts.get("completion_tokens", 0))
            return (
                uncached * input_rate + cached * cached_rate + completion * output_rate
            ) / 1_000_000

        estimated = _cost(totals)
        month_totals = (
            totals
            if scope == "month"
            else self._repo.get_usage_stats(scope="month", user_id=user_id, now_date=date_str)
        )
        month_cost = _cost(month_totals)

        return {
            **totals,
            "estimated_cost": estimated,
            "estimated_cost_cny": estimated * exchange_rate if currency == "USD" else estimated,
            "estimated_cost_usd": estimated if currency == "USD" else estimated / exchange_rate,
            "currency": currency,
            "monthly_budget": budget_amt,
            "budget_percent": (100.0 * month_cost / budget_amt) if budget_amt else 0.0,
            "background_circuit_breaker": self._budget.status_snapshot(date_str),
        }
