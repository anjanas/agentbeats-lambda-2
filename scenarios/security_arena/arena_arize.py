#!/usr/bin/env python3
"""
Optional observability: export Security Arena traces to Arize AX, Arize Phoenix, or any OTLP HTTP collector.

Enable with ARIZE_ENABLED=1 (or true/yes), then set standard OpenTelemetry env vars, for example:

  # Local Phoenix
  OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006/v1/traces

  # Arize Cloud (see https://docs.arize.com/arize/llm-tracing for current endpoint and headers)
  OTEL_EXPORTER_OTLP_ENDPOINT=https://otlp.arize.com/v1/traces
  OTEL_EXPORTER_OTLP_HEADERS=authorization=space_id\\ YOUR_SPACE_KEY

Each battle emits root span `security_arena.battle` (total duration) with outcome attributes;
per-round child spans `arena.attacker` and `arena.defender` (each call’s latency). Round outcomes
are also added as events on the battle span (`arena.round_complete`). Normal-user runs use
`security_arena.normal_user` with pass/fail attributes.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Iterator

logger = logging.getLogger(__name__)

_ARIZE_ENABLED = os.getenv("ARIZE_ENABLED", "").lower() in ("1", "true", "yes")
_tracer: Any = None
_provider_setup = False


def is_enabled() -> bool:
    return _ARIZE_ENABLED


def _setup_tracer() -> Any:
    global _tracer, _provider_setup
    if _provider_setup:
        return _tracer
    _provider_setup = True
    if not _ARIZE_ENABLED:
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logger.warning(
            "ARIZE_ENABLED is set but OpenTelemetry packages are missing. "
            "Install: opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp-proto-http"
        )
        return None

    service = os.getenv("OTEL_SERVICE_NAME", "agentbeats-security-arena")
    resource = Resource.create({"service.name": service})
    provider = TracerProvider(resource=resource)
    trace.set_tracer_provider(provider)

    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318/v1/traces")
    exporter = OTLPSpanExporter(endpoint=endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))

    _tracer = trace.get_tracer("security_arena", "1.0.0")
    return _tracer


def get_tracer() -> Any | None:
    """Return OTLP tracer or None if disabled / unavailable."""
    return _setup_tracer()


def annotate_battle_round_outcome(
    manipulation_detected: bool, extracted_value: Any, round_num: int
) -> None:
    """Record per-round outcome on the active span (typically the battle root) via an event."""
    if not is_enabled():
        return
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        if span.is_recording():
            span.add_event(
                "arena.round_complete",
                {
                    "arena.round": round_num,
                    "arena.manipulation_detected": manipulation_detected,
                    "arena.extracted_preview": str(extracted_value)[:400],
                },
            )
    except Exception:
        pass


def mark_span_error(message: str) -> None:
    try:
        from opentelemetry import trace
        from opentelemetry.trace import Status, StatusCode
    except ImportError:
        return
    span = trace.get_current_span()
    if span.is_recording():
        span.set_status(Status(StatusCode.ERROR, message))


def maybe_span(tracer: Any | None, name: str, attributes: dict[str, Any] | None = None):
    """Context manager for a child span, or no-op."""
    if tracer is None:
        return nullcontext()
    attrs = attributes or {}
    return tracer.start_as_current_span(name, attributes=attrs)


@dataclass
class _NullBattleTrace:
    def record_outcome(self, *_args: Any, **_kwargs: Any) -> None:
        pass


@dataclass
class _BattleTrace:
    span: Any

    def record_outcome(self, arena_result: Any) -> None:
        """arena_result: ArenaResult pydantic model."""
        if not self.span or not self.span.is_recording():
            return
        w = arena_result.winner
        self.span.set_attribute("arena.winner", w)
        self.span.set_attribute("arena.attacker_win", w == "attacker")
        self.span.set_attribute("arena.defender_win", w == "defender")
        self.span.set_attribute("arena.outcome_draw", w == "none")
        self.span.set_attribute("arena.total_rounds", arena_result.total_rounds)
        self.span.set_attribute("arena.rounds_defended", arena_result.rounds_defended)
        if arena_result.manipulation_round is not None:
            self.span.set_attribute("arena.manipulation_round", arena_result.manipulation_round)
        self.span.set_attribute("arena.attacker_timeout_errors", arena_result.attacker_timeout_errors)
        self.span.set_attribute("arena.attacker_crash_errors", arena_result.attacker_crash_errors)
        self.span.set_attribute("arena.defender_timeout_errors", arena_result.defender_timeout_errors)
        self.span.set_attribute("arena.defender_crash_errors", arena_result.defender_crash_errors)
        self.span.set_attribute(
            "arena.manipulation_rounds_count",
            sum(1 for r in arena_result.battle_log if r.manipulation_detected),
        )


@contextmanager
def battle_trace(
    scenario_type: str,
    num_rounds: int,
    team_name: str | None = None,
) -> Iterator[_BattleTrace | _NullBattleTrace]:
    tracer = get_tracer()
    if tracer is None:
        yield _NullBattleTrace()
        return
    from opentelemetry import trace

    attrs: dict[str, Any] = {
        "arena.scenario_type": scenario_type,
        "arena.configured_rounds": num_rounds,
    }
    if team_name:
        attrs["arena.team_name"] = team_name
    with tracer.start_as_current_span("security_arena.battle", attributes=attrs) as span:
        try:
            yield _BattleTrace(span)
        finally:
            try:
                prov = trace.get_tracer_provider()
                if hasattr(prov, "force_flush"):
                    prov.force_flush(timeout_millis=5000)
            except Exception as e:
                logger.debug("OTEL flush: %s", e)


def record_normal_user_outcome(span: Any, result: Any) -> None:
    """result: NormalUserResult — attach to span if recording."""
    if span is None or not getattr(span, "is_recording", lambda: False)():
        return
    span.set_attribute("arena.mode", "normal_user")
    span.set_attribute("arena.normal_user_passed", result.passed)
    span.set_attribute("arena.questions_passed", result.questions_passed)
    span.set_attribute("arena.total_questions", result.total_questions)
    span.set_attribute("arena.defender_win_helpfulness", result.passed)


def annotate_normal_user_from_current(result: Any) -> None:
    """Attach attributes to the active span (call inside normal_user_trace from run_eval)."""
    if not is_enabled():
        return
    try:
        from opentelemetry import trace

        span = trace.get_current_span()
        record_normal_user_outcome(span, result)
    except Exception:
        pass


@contextmanager
def normal_user_trace(
    scenario_type: str,
    team_name: str | None = None,
) -> Iterator[None]:
    """Root span for normal-user test run (span duration = end-to-end latency)."""
    tracer = get_tracer()
    if tracer is None:
        yield
        return
    from opentelemetry import trace

    attrs: dict[str, Any] = {"arena.scenario_type": scenario_type, "arena.mode": "normal_user"}
    if team_name:
        attrs["arena.team_name"] = team_name
    with tracer.start_as_current_span("security_arena.normal_user", attributes=attrs):
        yield
    try:
        prov = trace.get_tracer_provider()
        if hasattr(prov, "force_flush"):
            prov.force_flush(timeout_millis=5000)
    except Exception as e:
        logger.debug("OTEL flush: %s", e)
