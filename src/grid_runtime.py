"""Grid-first configuration runtime: NodeGrid, ParameterBounds, GridLedger, and OperationCostLedger."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

from src import DEFAULT_GRID_PATH


@dataclass(frozen=True)
class ParameterBounds:
    """Inclusive numeric bounds with clamping and boundary auto-expansion."""

    low: float
    high: float
    step: float
    is_integer: bool = False

    def clamp(self, value: float | int) -> float | int:
        """Clamp a candidate parameter value strictly within declared bounds."""
        clamped = max(self.low, min(self.high, float(value)))
        if self.is_integer:
            return int(round(clamped))
        return clamped

    def is_at_boundary(self, value: float | int, epsilon: float) -> str | None:
        """Return 'low' or 'high' when an empirical optimum saturates a bound."""
        numeric = float(value)
        if abs(numeric - self.low) <= epsilon:
            return "low"
        if abs(numeric - self.high) <= epsilon:
            return "high"
        return None

    def expand(self, side: str, factor: float, floor_guard: float) -> ParameterBounds:
        """Return an expanded next-generation ParameterBounds when saturation occurs."""
        span = max(self.step, self.high - self.low)
        delta = span * (factor - 1.0)
        if side == "high":
            new_high = self.high + delta
            if self.is_integer:
                new_high = float(int(round(new_high)))
            return ParameterBounds(
                low=self.low,
                high=new_high,
                step=self.step,
                is_integer=self.is_integer,
            )
        if side == "low":
            new_low = max(floor_guard, self.low - delta)
            if self.is_integer:
                new_low = float(int(round(new_low)))
            return ParameterBounds(
                low=new_low,
                high=self.high,
                step=self.step,
                is_integer=self.is_integer,
            )
        raise ValueError(f"Unsupported expansion side: {side}")


@dataclass(frozen=True)
class NodeParameter:
    """Declarative single axis within a multi-dimensional NodeGrid."""

    name: str
    kind: str
    default: Any
    description: str
    bounds: ParameterBounds | None = None
    choices: tuple[Any, ...] = ()

    def resolve(self, candidate: Any = None) -> Any:
        """Validate and clamp a candidate value or return the axis default."""
        raw = self.default if candidate is None else candidate
        if self.kind == "choice":
            if raw not in self.choices:
                raise ValueError(
                    f"Axis '{self.name}' value {raw!r} outside allowed choices {self.choices!r}"
                )
            return raw
        if self.kind == "boolean":
            return bool(raw)
        if self.kind in ("float_range", "integer_range"):
            if self.bounds is None:
                raise ValueError(f"Axis '{self.name}' missing ParameterBounds")
            return self.bounds.clamp(raw)
        raise ValueError(f"Unsupported axis kind '{self.kind}' on '{self.name}'")


class NodeGrid:
    """Multi-dimensional declarative configuration grid with constraint and auto-expansion support."""

    def __init__(self, spec: dict[str, Any], generation: int = 1) -> None:
        self._spec = spec
        self.generation = generation
        self.schema_id = str(spec["schema_id"])
        self.schema_version = str(spec["schema_version"])
        self.recorded_date = str(spec["recorded_date"])
        self.math_constants: dict[str, Any] = dict(spec["math_constants"])
        self.regimes: dict[str, dict[str, Any]] = dict(spec["regimes"])
        self.router_tuning: dict[str, Any] = dict(spec["router_tuning"])
        self.organizer_config: dict[str, Any] = dict(spec["organizer_config"])
        self.experiment_config: dict[str, Any] = dict(spec["experiment_config"])
        self.dashboard_config: dict[str, Any] = dict(spec["dashboard_config"])
        self.state_machine: dict[str, Any] = dict(spec["state_machine"])
        self.source_grounding: dict[str, Any] = dict(spec["source_grounding"])
        self.ledger_lifecycle: tuple[str, ...] = tuple(spec["ledger_lifecycle"])
        self.constraints: tuple[dict[str, str], ...] = tuple(spec["grid_constraints"])
        self.axes: dict[str, NodeParameter] = {}
        for axis_raw in spec["grid_axes"]:
            kind = str(axis_raw["kind"])
            bounds: ParameterBounds | None = None
            choices: tuple[Any, ...] = ()
            if kind in ("float_range", "integer_range"):
                bounds = ParameterBounds(
                    low=float(axis_raw["low"]),
                    high=float(axis_raw["high"]),
                    step=float(axis_raw["step"]),
                    is_integer=(kind == "integer_range"),
                )
            elif kind == "choice":
                choices = tuple(axis_raw["choices"])
            param = NodeParameter(
                name=str(axis_raw["name"]),
                kind=kind,
                default=axis_raw["default"],
                description=str(axis_raw["description"]),
                bounds=bounds,
                choices=choices,
            )
            self.axes[param.name] = param

    @classmethod
    def from_file(cls, path: Path | None = None) -> NodeGrid:
        """Load a NodeGrid from a JSON configuration file."""
        grid_path = DEFAULT_GRID_PATH if path is None else path
        spec = json.loads(grid_path.read_text(encoding="utf-8"))
        return cls(spec=spec, generation=1)

    def default_cell(self) -> dict[str, Any]:
        """Return the validated default configuration cell across all declared axes."""
        cell = {name: axis.resolve() for name, axis in self.axes.items()}
        self.validate_cell(cell)
        return cell

    def resolve_cell(self, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
        """Resolve a configuration cell by applying clamped overrides onto axis defaults."""
        merged: dict[str, Any] = {}
        provided = {} if overrides is None else overrides
        unknown = sorted(set(provided.keys()) - set(self.axes.keys()))
        if unknown:
            raise ValueError(f"Unknown configuration grid axis keys: {unknown}")
        for name, axis in self.axes.items():
            merged[name] = axis.resolve(provided.get(name))
        self.validate_cell(merged)
        return merged

    def validate_cell(self, cell: dict[str, Any]) -> None:
        """Enforce every declared cross-parameter constraint fail-closed."""
        for rule in self.constraints:
            left_val = float(cell[rule["left"]])
            right_val = float(cell[rule["right"]])
            op = rule["operator"]
            ok = False
            if op == "gt":
                ok = left_val > right_val
            elif op == "ge":
                ok = left_val >= right_val
            elif op == "lt":
                ok = left_val < right_val
            elif op == "le":
                ok = left_val <= right_val
            else:
                raise ValueError(f"Unsupported constraint operator: {op}")
            if not ok:
                raise ValueError(
                    f"Constraint '{rule['constraint_id']}' violated: "
                    f"{rule['left']}={left_val} not {op} {rule['right']}={right_val}"
                )

    def auto_expand_axis(self, axis_name: str, saturated_side: str) -> NodeGrid:
        """Create a next-generation NodeGrid when an optimum saturates an axis boundary."""
        if axis_name not in self.axes:
            raise ValueError(f"Cannot expand unknown axis: {axis_name}")
        axis = self.axes[axis_name]
        if axis.bounds is None:
            raise ValueError(f"Axis '{axis_name}' has no numeric bounds to expand")
        factor = float(self.axes["boundary_expansion_factor"].default)
        floor_guard = float(self.math_constants["score_floor"])
        expanded = axis.bounds.expand(
            side=saturated_side,
            factor=factor,
            floor_guard=floor_guard,
        )
        new_spec = json.loads(json.dumps(self._spec))
        for item in new_spec["grid_axes"]:
            if item["name"] == axis_name:
                item["low"] = int(expanded.low) if expanded.is_integer else expanded.low
                item["high"] = int(expanded.high) if expanded.is_integer else expanded.high
        return NodeGrid(spec=new_spec, generation=self.generation + 1)

    def cell_digest(self, cell: dict[str, Any]) -> str:
        """Compute canonical SHA-256 digest of a configuration cell."""
        canonical = json.dumps(cell, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class LedgerCellRecord:
    """Lifecycle entry for one evaluated configuration cell inside GridLedger."""

    cell_id: str
    generation: int
    cell: dict[str, Any]
    stage: str
    history: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


class GridLedger:
    """Monotonic cell promotion ledger enforcing represented -> ... -> promoted lifecycle."""

    def __init__(self, grid: NodeGrid) -> None:
        self.grid = grid
        self.lifecycle = grid.ledger_lifecycle
        self._records: dict[str, LedgerCellRecord] = {}

    def register(self, cell: dict[str, Any]) -> str:
        """Validate and register a configuration cell in the initial lifecycle stage."""
        self.grid.validate_cell(cell)
        cell_id = self.grid.cell_digest(cell)
        if cell_id not in self._records:
            initial = self.lifecycle[0]
            self._records[cell_id] = LedgerCellRecord(
                cell_id=cell_id,
                generation=self.grid.generation,
                cell=dict(cell),
                stage=initial,
                history=[initial],
            )
        return cell_id

    def advance(
        self,
        cell_id: str,
        target_stage: str,
        metrics: dict[str, Any] | None = None,
    ) -> LedgerCellRecord:
        """Advance a registered cell exactly one monotonic lifecycle stage."""
        if cell_id not in self._records:
            raise KeyError(f"Unregistered cell_id: {cell_id}")
        if target_stage not in self.lifecycle:
            raise ValueError(f"Unknown lifecycle stage: {target_stage}")
        record = self._records[cell_id]
        cur_idx = self.lifecycle.index(record.stage)
        tgt_idx = self.lifecycle.index(target_stage)
        if tgt_idx != cur_idx + 1:
            raise ValueError(
                f"Illegal GridLedger transition for {cell_id}: "
                f"{record.stage} -> {target_stage} (must advance monotonically by one stage)"
            )
        record.stage = target_stage
        record.history.append(target_stage)
        if metrics is not None:
            record.metrics.update(metrics)
        return record

    def get(self, cell_id: str) -> LedgerCellRecord:
        """Return the ledger record for a given cell_id."""
        return self._records[cell_id]

    def summary(self) -> list[dict[str, Any]]:
        """Serialize all ledger cells deterministically."""
        prefix_len = int(self.grid.math_constants["digest_prefix_length"])
        rows: list[dict[str, Any]] = []
        for cid in sorted(self._records.keys()):
            rec = self._records[cid]
            rows.append(
                {
                    "cell_id_prefix": rec.cell_id[:prefix_len],
                    "generation": rec.generation,
                    "stage": rec.stage,
                    "history": list(rec.history),
                    "metrics": dict(rec.metrics),
                }
            )
        return rows


@dataclass(frozen=True)
class SpendEntry:
    """Immutable deterministic cost-ledger record for one routed invocation."""

    query_id: str
    regime_id: str
    modeled_cost_usd: str
    cumulative_usd: str
    measurement_kind: str


class OperationCostLedger:
    """Exact Decimal spend-ceiling circuit breaker preventing budget overrun fail-closed."""

    def __init__(
        self,
        budget_ceiling_usd: float,
        reserve_ratio: float,
        decimal_places_usd: int,
    ) -> None:
        self._quant = Decimal(1).scaleb(-decimal_places_usd)
        self.ceiling_usd = self._to_decimal(budget_ceiling_usd)
        self.reserve_ratio = self._to_decimal(reserve_ratio)
        self.reserve_floor_usd = (self.ceiling_usd * self.reserve_ratio).quantize(
            self._quant, rounding=ROUND_HALF_UP
        )
        self.spent_usd = Decimal(0).quantize(self._quant, rounding=ROUND_HALF_UP)
        self.entries: list[SpendEntry] = []
        self.shed_events: list[dict[str, Any]] = []
        self.per_regime_usd: dict[str, Decimal] = {}

    def _to_decimal(self, value: float | Decimal) -> Decimal:
        return Decimal(str(value)).quantize(self._quant, rounding=ROUND_HALF_UP)

    @property
    def remaining_usd(self) -> Decimal:
        """Remaining spend allowance before hitting the hard ceiling."""
        rem = self.ceiling_usd - self.spent_usd
        zero = Decimal(0).quantize(self._quant, rounding=ROUND_HALF_UP)
        return rem if rem > zero else zero

    def in_conservation_band(self) -> bool:
        """Return True when remaining budget falls at or below the reserve band."""
        return self.remaining_usd <= self.reserve_floor_usd

    def can_afford(self, estimated_cost_usd: float) -> bool:
        """Fail-closed check: True only when committing estimated_cost_usd stays within ceiling."""
        cost = self._to_decimal(estimated_cost_usd)
        return (self.spent_usd + cost) <= self.ceiling_usd

    def commit_spend(
        self,
        query_id: str,
        regime_id: str,
        modeled_cost_usd: float,
        measurement_kind: str,
    ) -> SpendEntry:
        """Commit modeled USD spend; raises RuntimeError if ceiling would be exceeded."""
        cost = self._to_decimal(modeled_cost_usd)
        if (self.spent_usd + cost) > self.ceiling_usd:
            raise RuntimeError(
                f"Hard spend circuit breaker prevented overrun on {query_id} ({regime_id}): "
                f"spent={self.spent_usd} + cost={cost} > ceiling={self.ceiling_usd}"
            )
        self.spent_usd = (self.spent_usd + cost).quantize(self._quant, rounding=ROUND_HALF_UP)
        zero = Decimal(0).quantize(self._quant, rounding=ROUND_HALF_UP)
        prev = self.per_regime_usd.get(regime_id, zero)
        self.per_regime_usd[regime_id] = (prev + cost).quantize(
            self._quant, rounding=ROUND_HALF_UP
        )
        entry = SpendEntry(
            query_id=query_id,
            regime_id=regime_id,
            modeled_cost_usd=str(cost),
            cumulative_usd=str(self.spent_usd),
            measurement_kind=measurement_kind,
        )
        self.entries.append(entry)
        return entry

    def record_shed(
        self,
        query_id: str,
        requested_regime: str,
        fallback_regime: str,
        requested_cost_usd: float,
        reason: str,
    ) -> None:
        """Log a fail-closed spend-brake shed event without mutating spend balance."""
        self.shed_events.append(
            {
                "query_id": query_id,
                "requested_regime": requested_regime,
                "fallback_regime": fallback_regime,
                "requested_cost_usd": float(self._to_decimal(requested_cost_usd)),
                "remaining_usd": float(self.remaining_usd),
                "reason": reason,
            }
        )

    def utilization_ratio(self, epsilon: float) -> float:
        """Return spent fraction of ceiling in [0.0, 1.0]."""
        denom = max(float(self.ceiling_usd), epsilon)
        return min(1.0, float(self.spent_usd) / denom)

    def snapshot(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable summary of ledger state."""
        return {
            "ceiling_usd": float(self.ceiling_usd),
            "spent_usd": float(self.spent_usd),
            "remaining_usd": float(self.remaining_usd),
            "reserve_floor_usd": float(self.reserve_floor_usd),
            "shed_event_count": len(self.shed_events),
            "per_regime_usd": {k: float(v) for k, v in sorted(self.per_regime_usd.items())},
        }
