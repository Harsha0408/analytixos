from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from pathlib import Path


class MetricsRegistry:
    """Dependency-light metrics registry with Prometheus text exposition.

    The registry is suitable for an in-process /metrics endpoint or a
    periodically scraped textfile collector. It deliberately restricts labels
    to low-cardinality dimensions (stage/status) and never uses user data as a
    label. For multi-process/cloud deployments, export the same measurements
    through the OpenTelemetry SDK/Collector to a durable backend.
    """

    def __init__(self, textfile: str | Path | None = None, backend: str | None = None):
        self.textfile = Path(textfile or os.getenv("PLATFORM_METRICS_FILE", "outputs/observability/metrics.prom"))
        self.backend = (backend or os.getenv("PLATFORM_METRICS_BACKEND", "prometheus_file")).strip().lower()
        if self.backend not in {"prometheus_file", "otlp", "both", "memory"}:
            raise ValueError("PLATFORM_METRICS_BACKEND must be prometheus_file, otlp, both, or memory")
        self._otel_provider = None
        self._otel_instruments = {}
        self._setup_otel()
        self._lock = threading.Lock()
        self._counters = defaultdict(float)
        self._gauges = defaultdict(float)
        self._durations = defaultdict(list)
        self._amounts = defaultdict(float)
        self._component_counters = defaultdict(float)
        self._component_durations = defaultdict(list)

    @staticmethod
    def _label(value: str) -> str:
        return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")

    def _setup_otel(self) -> None:
        if self.backend not in {"otlp", "both", "memory"}:
            return
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.metrics import MeterProvider
            if self.backend == "memory":
                from opentelemetry.sdk.metrics.export import InMemoryMetricReader
                reader = InMemoryMetricReader()
                self._otel_reader = reader
            else:
                from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
                from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
                endpoint = (os.getenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or "http://localhost:4317").strip()
                export_interval = max(1000, int(os.getenv("OTEL_METRIC_EXPORT_INTERVAL_MS", "60000")))
                exporter = OTLPMetricExporter(endpoint=endpoint, timeout=max(1, int(os.getenv("OTEL_EXPORTER_OTLP_METRICS_TIMEOUT", "10"))))
                reader = PeriodicExportingMetricReader(exporter, export_interval_millis=export_interval)
                self._otel_reader = reader
            self._otel_provider = MeterProvider(
                resource=Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "automated-snowflake-analytics-tool")}),
                metric_readers=[reader],
            )
            meter = self._otel_provider.get_meter("automated_snowflake_analytics_tool", "1.0.0")
            self._otel_instruments = {
                "stage_runs": meter.create_counter("platform.stage.runs", unit="1", description="Workflow stage runs"),
                "stage_duration": meter.create_histogram("platform.stage.duration", unit="s", description="Workflow stage duration"),
                "component_operations": meter.create_counter("platform.component.operations", unit="1", description="Component operations"),
                "component_duration": meter.create_histogram("platform.component.duration", unit="s", description="Component operation duration"),
                "usage": meter.create_counter("platform.usage.amount", unit="1", description="Model usage quantities such as tokens"),
            }
        except Exception as exc:
            raise RuntimeError(
                "OpenTelemetry metrics backend requested but SDK/OTLP exporter could not be initialized; "
                "install opentelemetry-sdk and opentelemetry-exporter-otlp and check the exporter configuration"
            ) from exc

    def observe_stage(self, stage: str, status: str, duration_ms: float | None = None) -> None:
        labels = (str(stage), str(status))
        with self._lock:
            self._counters[labels] += 1
            if duration_ms is not None and duration_ms >= 0:
                self._durations[labels].append(float(duration_ms) / 1000.0)
        if self._otel_instruments:
            attrs = {"stage": str(stage), "status": str(status)}
            self._otel_instruments["stage_runs"].add(1, attrs)
            if duration_ms is not None and duration_ms >= 0:
                self._otel_instruments["stage_duration"].record(float(duration_ms) / 1000.0, attrs)

    def observe_component(self, component: str, status: str, duration_ms: float | None = None) -> None:
        """Record low-cardinality component telemetry without customer/query labels."""
        labels = (str(component), str(status))
        with self._lock:
            self._component_counters[labels] += 1
            if duration_ms is not None and duration_ms >= 0:
                self._component_durations[labels].append(float(duration_ms) / 1000.0)
        if self._otel_instruments:
            attrs = {"component": str(component), "status": str(status)}
            self._otel_instruments["component_operations"].add(1, attrs)
            if duration_ms is not None and duration_ms >= 0:
                self._otel_instruments["component_duration"].record(float(duration_ms) / 1000.0, attrs)

    def add_amount(self, name: str, amount: float) -> None:
        """Accumulate numeric usage such as Cortex input/output tokens."""
        if not name.replace("_", "").isalnum() or not name[0].isalpha():
            raise ValueError("Metric names must be Prometheus-safe identifiers")
        value = max(0.0, float(amount))
        with self._lock:
            self._amounts[name] += value
        if self._otel_instruments and value:
            token_type = name.removesuffix("_tokens") if name.endswith("_tokens") else name
            self._otel_instruments["usage"].add(value, {"usage_type": token_type})

    def set_gauge(self, name: str, value: float) -> None:
        if not name.replace("_", "").isalnum() or not name[0].isalpha():
            raise ValueError("Metric names must be Prometheus-safe identifiers")
        with self._lock:
            self._gauges[name] = float(value)

    def render(self) -> str:
        lines = ["# HELP platform_stage_runs_total Number of observed workflow stage runs.",
                 "# TYPE platform_stage_runs_total counter"]
        with self._lock:
            counters = list(self._counters.items())
            gauges = list(self._gauges.items())
            durations = {k: list(v) for k, v in self._durations.items()}
            amounts = dict(self._amounts)
            component_counters = list(self._component_counters.items())
            component_durations = {k: list(v) for k, v in self._component_durations.items()}
        for (stage, status), value in sorted(counters):
            lines.append(f'platform_stage_runs_total{{stage="{self._label(stage)}",status="{self._label(status)}"}} {value:g}')
        lines += ["# HELP platform_stage_duration_seconds_sum Cumulative observed stage duration in seconds.",
                  "# TYPE platform_stage_duration_seconds_sum counter",
                  "# HELP platform_stage_duration_seconds_count Number of observed stage durations.",
                  "# TYPE platform_stage_duration_seconds_count counter"]
        for (stage, status), values in sorted(durations.items()):
            labels = f'stage="{self._label(stage)}",status="{self._label(status)}"'
            lines.append(f"platform_stage_duration_seconds_sum{{{labels}}} {sum(values):.9g}")
            lines.append(f"platform_stage_duration_seconds_count{{{labels}}} {len(values)}")
        lines += ["# HELP platform_component_operations_total Observed component operation totals.",
                  "# TYPE platform_component_operations_total counter"]
        for (component, status), value in sorted(component_counters):
            lines.append(f'platform_component_operations_total{{component="{self._label(component)}",status="{self._label(status)}"}} {value:g}')
        lines += ["# HELP platform_component_duration_seconds_sum Cumulative component duration in seconds.",
                  "# TYPE platform_component_duration_seconds_sum counter",
                  "# HELP platform_component_duration_seconds_count Number of component duration observations.",
                  "# TYPE platform_component_duration_seconds_count counter"]
        for (component, status), values in sorted(component_durations.items()):
            labels = f'component="{self._label(component)}",status="{self._label(status)}"'
            lines.append(f"platform_component_duration_seconds_sum{{{labels}}} {sum(values):.9g}")
            lines.append(f"platform_component_duration_seconds_count{{{labels}}} {len(values)}")
        for name, value in sorted(amounts.items()):
            lines += [f"# TYPE platform_{name} counter", f"platform_{name} {value:g}"]
        for name, value in sorted(gauges):
            lines += [f"# TYPE {name} gauge", f"{name} {value:g}"]
        return "\n".join(lines) + "\n"

    def flush(self) -> Path | None:
        output_path = None
        if self.backend in {"prometheus_file", "both"}:
            content = self.render()
            self.textfile.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.textfile.with_suffix(self.textfile.suffix + ".tmp")
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(self.textfile)
            output_path = self.textfile
        if self._otel_provider is not None:
            self._otel_provider.force_flush(timeout_millis=max(1000, int(os.getenv("OTEL_FORCE_FLUSH_TIMEOUT_MS", "5000"))))
        return output_path

    def shutdown(self) -> None:
        if self._otel_provider is not None:
            self._otel_provider.shutdown(timeout_millis=max(1000, int(os.getenv("OTEL_SHUTDOWN_TIMEOUT_MS", "5000"))))


_DEFAULT = MetricsRegistry()

def get_metrics_registry() -> MetricsRegistry:
    return _DEFAULT
