from app.services.observability.metrics import MetricsRegistry


def test_metrics_registry_renders_scrapeable_stage_metrics(tmp_path):
    registry = MetricsRegistry(tmp_path / "metrics.prom")
    registry.observe_stage("ingestion", "success", 125.0)
    registry.observe_stage("ingestion", "success", 75.0)
    registry.observe_stage("cleaning", "failed", 10.0)
    text = registry.render()
    assert 'platform_stage_runs_total{stage="ingestion",status="success"} 2' in text
    assert 'platform_stage_duration_seconds_sum{stage="ingestion",status="success"} 0.2' in text
    assert registry.flush().exists()


def test_opentelemetry_memory_backend_records_stage_and_component_metrics():
    registry = MetricsRegistry(backend="memory")
    registry.observe_stage("cleaning", "success", 40.0)
    registry.observe_component("cortex", "success", 15.0)
    registry.add_amount("input_tokens", 12)
    registry.flush()
    data = registry._otel_reader.get_metrics_data()
    assert data is not None
    metric_names = {
        metric.name
        for resource_metrics in data.resource_metrics
        for scope_metrics in resource_metrics.scope_metrics
        for metric in scope_metrics.metrics
    }
    assert "platform.stage.runs" in metric_names
    assert "platform.stage.duration" in metric_names
    assert "platform.component.operations" in metric_names
    assert "platform.usage.amount" in metric_names
    registry.shutdown()
