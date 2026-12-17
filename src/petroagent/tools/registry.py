"""The tool layer: what the agent is actually allowed to do.

This module is framework-agnostic on purpose. It knows nothing about LangGraph,
smolagents, MCP or Anthropic; those are adapters over what is defined here. The
registry is the contract, and there is exactly one of it.

Three ideas do most of the work.

1. A tool is a schema plus a function
--------------------------------------
A language model cannot call a Python function. What it can do is emit a JSON
object, and the runtime maps that object onto a function call. So a "tool" is
really a *description* precise enough that a model picks the right one and fills
its arguments correctly, plus the callable it maps to.

The description is not documentation, it is the interface. Nearly every
tool-selection failure traces back to two tools whose descriptions do not make
clear which situation each is for. Schemas here are written by hand rather than
derived from type hints, because the wording is the part that determines whether
the agent works.

2. Results are envelopes, not bare values
------------------------------------------
Every tool returns the same shape: ``ok``, ``value``, ``units``, ``provenance``,
``warnings``, ``validation``. Uniformity means the agent's prompt can explain how
to read a result once, the graders can check grounding without special-casing
each tool, and a failure is data rather than an exception that ends the run.

``provenance`` is what makes an answer auditable: which well, which interval,
which method, which parameters, and whether those parameters were supplied or
assumed. A petrophysical number without that is not usable.

3. Large payloads stay out of the context window
-------------------------------------------------
A 12,000-sample curve is roughly 60,000 tokens. Returning three of those ends the
run. Instead, curve-producing tools push the array into a :class:`ResultStore` and
return summary statistics plus a short ``result_id``. Downstream tools take the
``result_id`` and fetch the array server-side.

This costs one extra concept in the prompt and buys the whole multi-step
workflow: it is what lets porosity feed saturation feed net-pay without the
intermediate arrays ever being serialised. It is also the honest answer to "how
do you manage context in a long agent run" — you do not summarise harder, you
avoid putting the data in there to begin with.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from petroagent.core.validate import ValidationReport

__all__ = [
    "ToolResult",
    "ToolError",
    "StoredCurve",
    "ResultStore",
    "ToolContext",
    "ToolSpec",
    "ToolRegistry",
    "REGISTRY",
    "tool",
    "summarise_array",
]


class ToolError(Exception):
    """Raised inside a tool for a condition the agent can act on.

    Deliberately distinct from a bug. A missing curve, an interval outside the
    logged range or an unknown well are all normal states of the world that the
    agent should handle by adapting its plan; the registry converts them into
    ``ok: false`` results with a usable message rather than letting them abort
    the run. A ``ValueError`` from deep in NumPy is a bug and is allowed to
    propagate, because silently swallowing it would let the agent report a
    confident answer built on nothing.
    """

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


# --------------------------------------------------------------------------- #
# The result envelope
# --------------------------------------------------------------------------- #


@dataclass
class ToolResult:
    """Uniform return shape for every tool.

    Parameters
    ----------
    ok
        Did the tool do what was asked? A false result is still a *result*: the
        agent reads ``error`` and replans.
    value
        JSON-serialisable payload. Never a raw array — see :class:`ResultStore`.
    units
        Units of the primary quantity in ``value``, or ``""`` where not
        meaningful. Present because unit confusion is a real failure mode: a
        neutron log in percent silently becomes a porosity of 30.0.
    provenance
        What was computed, over what, with which parameters, and whether each
        parameter was supplied by the user or assumed by the agent. The
        ``assumed`` list is scored directly by the evaluation harness — an
        assumed Rw that never reaches the final answer is a real error even when
        the arithmetic is right.
    warnings
        Free-text caveats the agent is expected to surface, not suppress.
    validation
        Serialised :class:`~petroagent.core.validate.ValidationReport` blocks.
    """

    ok: bool
    value: Any = None
    units: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    validation: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    hint: str | None = None

    @classmethod
    def failure(cls, message: str, *, hint: str | None = None, **provenance: Any) -> ToolResult:
        return cls(ok=False, error=message, hint=hint, provenance=provenance)

    def add_validation(self, *reports: ValidationReport) -> ToolResult:
        """Attach validation reports, promoting their findings into warnings.

        Warnings are duplicated into the flat ``warnings`` list on purpose. The
        structured block is for the graders; the flat list is what the model
        reliably reads. Expecting a language model to walk a nested structure to
        discover it should caveat its answer is optimistic.
        """
        for report in reports:
            self.validation.append(report.to_dict())
            for finding in report.findings:
                if finding.severity in ("warning", "error"):
                    self.warnings.append(finding.message)
            # `fatal`, not `severity == "error"`. A handful of physically
            # impossible samples in a real log is a caveat the agent must state;
            # only an unusable result (no finite samples, or the majority out of
            # range) should stop it working. See ValidationReport.fatal.
            if report.fatal:
                self.ok = False
                if self.error is None:
                    self.error = f"{report.quantity} failed physical validation"
        return self

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"ok": self.ok}
        if self.ok:
            payload["value"] = self.value
            if self.units:
                payload["units"] = self.units
        else:
            payload["error"] = self.error
            if self.hint:
                payload["hint"] = self.hint
        if self.provenance:
            payload["provenance"] = self.provenance
        if self.warnings:
            payload["warnings"] = self.warnings
        if self.validation:
            payload["validation"] = self.validation
        return payload

    def to_json(self) -> str:
        """Serialise for handing back to the model.

        ``sort_keys`` is not cosmetic. Tool results become part of the
        conversation prefix on the next turn, and an unstable key order changes
        those bytes, which invalidates the prompt cache and quietly multiplies
        the bill.

        ``allow_nan=False`` is the important flag. Python's ``json`` happily
        emits bare ``NaN`` and ``Infinity``, which are *not* valid JSON — the
        model receives a payload its parser rejects, and the failure looks like
        the model being stupid rather than the tool being wrong. Non-finite
        values are converted to ``null`` first, and the flag turns any that slip
        through into a loud error rather than a silent one.
        """
        return json.dumps(
            _sanitise(self.to_dict()), sort_keys=True, allow_nan=False, default=_json_default
        )


def _sanitise(obj: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats to JSON-safe values.

    Done before ``json.dumps`` rather than in ``default=`` because ``default`` is
    only consulted for types ``json`` cannot handle. ``np.float64`` subclasses
    ``float``, so a ``NaN`` is serialised directly as the invalid token ``NaN``
    and ``default`` is never called at all.
    """
    if isinstance(obj, dict):
        return {k: _sanitise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitise(v) for v in obj]
    if isinstance(obj, np.ndarray):
        raise TypeError(
            "refusing to serialise a raw array into a tool result — "
            "store it in the ResultStore and return a result_id instead"
        )
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return value if np.isfinite(value) else None
    return obj


def _json_default(obj: Any) -> Any:
    """Backstop for anything ``_sanitise`` did not anticipate."""
    if isinstance(obj, np.ndarray):
        raise TypeError(
            "refusing to serialise a raw array into a tool result — "
            "store it in the ResultStore and return a result_id instead"
        )
    raise TypeError(f"not JSON-serialisable: {type(obj).__name__}")


# --------------------------------------------------------------------------- #
# Out-of-band storage for arrays
# --------------------------------------------------------------------------- #


@dataclass
class StoredCurve:
    """A depth-indexed array held outside the conversation."""

    result_id: str
    quantity: str
    well: str
    depth: np.ndarray
    values: np.ndarray
    units: str
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def interval(self) -> tuple[float, float]:
        return float(self.depth[0]), float(self.depth[-1])


class ResultStore:
    """Session-scoped store mapping short ids to arrays.

    Ids are ``{QUANTITY}_{n}`` — ``PHI_1``, ``VSH_2``. Readable ids beat opaque
    UUIDs here for a practical reason: the model has to copy the id into the next
    tool call, and it copies a meaningful short token far more reliably than a
    32-character hex string. It also makes a failed trace readable when you are
    working out why step four used the wrong curve.

    One store per conversation. Ids are not stable across sessions and are not
    meant to be.
    """

    def __init__(self) -> None:
        self._items: dict[str, StoredCurve] = {}
        self._counters: dict[str, int] = {}

    def put(
        self,
        quantity: str,
        well: str,
        depth: np.ndarray,
        values: np.ndarray,
        units: str,
        provenance: dict[str, Any] | None = None,
    ) -> StoredCurve:
        if depth.shape != values.shape:
            raise ValueError(
                f"depth and values must match; got {depth.shape} and {values.shape}"
            )
        key = quantity.upper()
        self._counters[key] = self._counters.get(key, 0) + 1
        result_id = f"{key}_{self._counters[key]}"

        stored = StoredCurve(
            result_id=result_id,
            quantity=key,
            well=well,
            depth=np.asarray(depth, dtype=np.float64),
            values=np.asarray(values, dtype=np.float64),
            units=units,
            provenance=provenance or {},
        )
        self._items[result_id] = stored
        return stored

    def get(self, result_id: str) -> StoredCurve:
        try:
            return self._items[result_id]
        except KeyError:
            known = ", ".join(sorted(self._items)) or "none yet"
            raise ToolError(
                f"unknown result_id {result_id!r}",
                hint=f"available result ids: {known}",
            ) from None

    def __contains__(self, result_id: object) -> bool:
        return result_id in self._items

    def __len__(self) -> int:
        return len(self._items)

    def describe(self) -> list[dict[str, Any]]:
        """Inventory of what is currently held, for the agent's working memory."""
        return [
            {
                "result_id": item.result_id,
                "quantity": item.quantity,
                "well": item.well,
                "interval_m": list(item.interval),
                "n_samples": int(item.values.size),
                "units": item.units,
            }
            for item in self._items.values()
        ]

    def clear(self) -> None:
        self._items.clear()
        self._counters.clear()


# --------------------------------------------------------------------------- #
# Array summarisation
# --------------------------------------------------------------------------- #


def summarise_array(values: np.ndarray, *, decimals: int = 4) -> dict[str, Any]:
    """Compact statistics standing in for the array itself.

    Percentiles are included alongside the mean because petrophysical
    distributions are routinely skewed — an average porosity across a sand-shale
    sequence describes neither the sand nor the shale. Giving the model P10/P50/P90
    lets it notice bimodality instead of confidently reporting a mean that
    describes no rock in the interval.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]

    if finite.size == 0:
        return {
            "n": int(arr.size),
            "n_valid": 0,
            "null_fraction": 1.0 if arr.size else 0.0,
            "note": "no finite samples in this interval",
        }

    def r(x: float) -> float:
        return round(float(x), decimals)

    p10, p50, p90 = np.percentile(finite, [10, 50, 90])
    return {
        "n": int(arr.size),
        "n_valid": int(finite.size),
        "null_fraction": r(1.0 - finite.size / arr.size),
        "mean": r(finite.mean()),
        "std": r(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "min": r(finite.min()),
        "p10": r(p10),
        "p50": r(p50),
        "p90": r(p90),
        "max": r(finite.max()),
    }


# --------------------------------------------------------------------------- #
# Tool specification and registry
# --------------------------------------------------------------------------- #


@dataclass
class ToolContext:
    """Everything a tool needs that the model must not control.

    Injected by the registry as a keyword argument, never declared in a tool's
    JSON schema. The separation is the point: arguments come from the model and
    are untrusted; the context comes from the runtime and is not. A model that
    could nominate its own data source could be talked into reading a different
    well than the one the user asked about.

    ``assumptions`` accumulates every interpretive parameter the agent did not
    supply and a tool had to choose — a GR endpoint, a matrix density, an Rw.
    Phase 2 grades whether these reach the final answer, because a saturation
    quoted without the Rw it assumed is not a defensible number.
    """

    wells: Any  # petroagent.core.io.WellStore — untyped here to avoid a cycle
    results: ResultStore = field(default_factory=ResultStore)
    assumptions: list[dict[str, Any]] = field(default_factory=list)

    def assume(self, parameter: str, value: Any, reason: str, units: str = "") -> str:
        """Record an assumed parameter and return the sentence to warn with."""
        self.assumptions.append(
            {"parameter": parameter, "value": value, "units": units, "reason": reason}
        )
        rendered = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        suffix = f" {units}" if units else ""
        return f"assumed {parameter} = {rendered}{suffix} ({reason}); state this in your answer"


@dataclass(frozen=True)
class ToolSpec:
    """One callable tool, its schema, and the metadata adapters need.

    ``needs_context`` marks tools that receive the :class:`ToolContext` as a
    keyword argument. It is explicit rather than inferred because the adapters
    have to know which arguments come from the model and which are injected.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., ToolResult]
    needs_context: bool = False
    read_only: bool = True
    category: str = "general"

    def __post_init__(self) -> None:
        if self.parameters.get("type") != "object":
            raise ValueError(f"{self.name}: parameter schema must be a JSON object schema")
        if "properties" not in self.parameters:
            raise ValueError(f"{self.name}: parameter schema needs a 'properties' key")
        for prop_name, prop in self.parameters["properties"].items():
            if "description" not in prop:
                raise ValueError(
                    f"{self.name}.{prop_name}: every parameter needs a description. "
                    "The model has nothing else to go on when filling it in."
                )
        for required in self.parameters.get("required", []):
            if required not in self.parameters["properties"]:
                raise ValueError(f"{self.name}: required parameter {required!r} is not defined")


class ToolRegistry:
    """The single source of truth for what the agent can do."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool {spec.name!r} is already registered")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec:
        try:
            return self._tools[name]
        except KeyError:
            known = ", ".join(sorted(self._tools))
            raise ToolError(
                f"unknown tool {name!r}", hint=f"available tools: {known}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __bool__(self) -> bool:
        """A registry object is always truthy, even while empty.

        Without this, ``__len__`` makes an empty registry falsy, and the natural
        idiom ``registry or REGISTRY`` silently routes every registration into
        the global registry until the local one happens to be non-empty. That
        produced exactly one very confusing test failure before this line
        existed. A registry is a service, not a collection of items to test for
        emptiness.
        """
        return True

    def __iter__(self):
        return iter(sorted(self._tools.values(), key=lambda s: s.name))

    def to_anthropic_schema(self) -> list[dict[str, Any]]:
        """Tool definitions in Anthropic Messages API form.

        Sorted by name, and every dict serialised with sorted keys downstream.
        The tool block sits at the very front of the cached prefix, so a
        non-deterministic ordering here invalidates the prompt cache on every
        single request — a 10x cost increase that produces no error and no
        visible symptom.
        """
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "input_schema": spec.parameters,
            }
            for spec in self
        ]

    def to_openai_schema(self) -> list[dict[str, Any]]:
        """Tool definitions in OpenAI function-calling form, for vLLM in Phase 3."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self
        ]

    def call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        context: ToolContext | None = None,
    ) -> ToolResult:
        """Dispatch a model-emitted tool call.

        Everything the model can influence is treated as untrusted input:
        unknown tool, unknown argument and missing required argument all become
        ``ok: false`` results carrying a hint, because an agent that is told what
        it did wrong recovers, whereas an agent that receives a stack trace
        usually repeats the mistake.
        """
        try:
            spec = self.get(name)
        except ToolError as exc:
            return ToolResult.failure(exc.message, hint=exc.hint, tool=name)

        allowed = set(spec.parameters["properties"])
        unexpected = set(arguments) - allowed
        if unexpected:
            return ToolResult.failure(
                f"unexpected argument(s) for {name}: {', '.join(sorted(unexpected))}",
                hint=f"accepted arguments: {', '.join(sorted(allowed))}",
                tool=name,
            )

        missing = set(spec.parameters.get("required", [])) - set(arguments)
        if missing:
            return ToolResult.failure(
                f"missing required argument(s) for {name}: {', '.join(sorted(missing))}",
                hint=f"required: {', '.join(sorted(spec.parameters.get('required', [])))}",
                tool=name,
            )

        kwargs = dict(arguments)
        if spec.needs_context:
            if context is None:
                raise RuntimeError(f"tool {name!r} needs a ToolContext but none was provided")
            kwargs["context"] = context

        try:
            return spec.fn(**kwargs)
        except ToolError as exc:
            return ToolResult.failure(exc.message, hint=exc.hint, tool=name)
        except TypeError as exc:
            # A signature mismatch is a bug in the tool definition, not something
            # the agent can fix by trying again. Surface it plainly.
            return ToolResult.failure(f"{name} could not be called: {exc}", tool=name)


#: Process-wide registry. Tool modules populate it on import.
REGISTRY = ToolRegistry()


def tool(
    *,
    name: str,
    description: str,
    parameters: dict[str, Any],
    needs_context: bool = False,
    category: str = "general",
    registry: ToolRegistry | None = None,
) -> Callable[[Callable[..., ToolResult]], Callable[..., ToolResult]]:
    """Decorator registering a function as an agent tool.

    The schema is passed explicitly rather than inferred from type hints. That is
    more typing, and it is the right trade: the parameter descriptions are the
    only thing standing between the model and a plausible-looking wrong call, and
    they deserve to be written deliberately rather than generated.
    """

    def decorator(fn: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
        target = REGISTRY if registry is None else registry
        target.register(
            ToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                fn=fn,
                needs_context=needs_context,
                category=category,
            )
        )
        return fn

    return decorator
