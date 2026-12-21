"""Replay daily demand through an inventory policy with stochastic lead times.

Daily sequence for day ``t``:

1. Orders due on ``t`` arrive and go on hand (start of day).
2. Demand is served from stock on hand. Unserved demand is lost (``Demand Unmet``),
   not backordered.
3. ``Inventory`` is the stock on hand at the end of the day.
4. The policy reviews the inventory position (on hand + on order) and may place an
   order. An order placed at the end of day ``t`` with lead time ``L`` arrives at the
   start of day ``t + L``.

Policies (unused parameters are ``None``):

* ``(s,Q)``: review daily; when the position is at or below ``s``, order ``Q``. If one
  ``Q`` does not lift the position above ``s`` (a very large demand day), the order is
  the smallest multiple of ``Q`` that does. That still counts as one order.
* ``(s,S)``: review daily; when the position is at or below ``s``, order up to ``S``.
* ``(R,S)``: review every ``R`` days (first review on the first simulated day); order
  up to ``S`` if the position is below it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POLICIES = ("(s,Q)", "(s,S)", "(R,S)")


@dataclass(frozen=True)
class Policy:
    name: str
    s: float | None = None
    Q: float | None = None
    S: float | None = None
    R: int | None = None

    def __post_init__(self):
        need = {"(s,Q)": ("s", "Q"), "(s,S)": ("s", "S"), "(R,S)": ("R", "S")}
        if self.name not in need:
            raise ValueError(f"unknown policy {self.name!r}; choose from {POLICIES}")
        for p in need[self.name]:
            if getattr(self, p) is None:
                raise ValueError(f"{self.name} needs parameter {p}")
        if self.Q is not None and self.Q <= 0:
            raise ValueError("Q must be > 0")
        if self.R is not None and self.R < 1:
            raise ValueError("R must be >= 1 day")
        if self.name == "(s,S)" and self.S < self.s:
            raise ValueError("(s,S) needs S >= s")

    @property
    def start_inventory(self) -> float:
        """Opening stock: the order-up-to level (s + Q for (s,Q))."""
        return self.s + self.Q if self.name == "(s,Q)" else self.S

    def order_quantity(self, day: int, position: float) -> float:
        if self.name == "(s,Q)":
            if position > self.s:
                return 0.0
            return self.Q * (np.floor((self.s - position) / self.Q) + 1)
        if self.name == "(s,S)":
            return self.S - position if position <= self.s else 0.0
        # (R,S)
        if day % self.R != 0:
            return 0.0
        return max(self.S - position, 0.0)


@dataclass
class SimResult:
    demand: np.ndarray
    met: np.ndarray
    unmet: np.ndarray
    inventory: np.ndarray  # end-of-day on hand
    orders: np.ndarray  # quantity ordered at the end of each day (0 = no order)
    receipts: np.ndarray  # quantity received at the start of each day


def simulate(policy: Policy, demand: np.ndarray, lead_times: np.ndarray, start_inventory: float | None = None) -> SimResult:
    """Run ``policy`` over ``demand``. ``lead_times[t]`` is used if an order is placed on day ``t``.

    Drawing the lead times up front gives every policy the same lead time on the same
    day (common random numbers), so policy differences are not lead-time luck.
    """
    demand = np.asarray(demand, dtype=float)
    lead_times = np.asarray(lead_times, dtype=int)
    n = len(demand)
    if len(lead_times) < n or (lead_times[:n] < 1).any():
        raise ValueError("need one lead time >= 1 day per simulated day")
    met, unmet, inv, orders, receipts = (np.zeros(n) for _ in range(5))
    pipeline = np.zeros(n + int(lead_times[:n].max()) + 1)  # arrivals by day
    on_hand = policy.start_inventory if start_inventory is None else float(start_inventory)
    on_order = 0.0
    for t in range(n):
        receipts[t] = pipeline[t]
        on_hand += pipeline[t]
        on_order -= pipeline[t]
        met[t] = min(on_hand, demand[t])
        unmet[t] = demand[t] - met[t]
        on_hand -= met[t]
        inv[t] = on_hand
        q = policy.order_quantity(t, on_hand + on_order)
        if q > 0:
            orders[t] = q
            on_order += q
            pipeline[t + lead_times[t]] += q
    return SimResult(demand, met, unmet, inv, orders, receipts)
