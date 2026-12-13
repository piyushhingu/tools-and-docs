"""HTML reporter for benchmark results with interactive charts."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
from dataclasses import asdict
import logging

logger = logging.getLogger(__name__)


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Inference Benchmark Report</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <style>
        :root {
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-tertiary: #21262d;
            --fg-primary: #e6edf3;
            --fg-secondary: #8b949e;
            --accent: #58a6ff;
            --accent-hover: #79c0ff;
            --success: #3fb950;
            --warning: #d29922;
            --danger: #f85149;
            --border: #30363d;
            --card-bg: #161b22;
        }
        @media (prefers-color-scheme: light) {
            :root {
                --bg-primary: #ffffff;
                --bg-secondary: #f6f8fa;
                --bg-tertiary: #ffffff;
                --fg-primary: #24292f;
                --fg-secondary: #57606a;
                --accent: #0969da;
                --accent-hover: #0550ae;
                --success: #1a7f37;
                --warning: #9a6700;
                --danger: #cf222e;
                --border: #d0d7de;
                --card-bg: #ffffff;
            }
        }
        * { box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;
            background: var(--bg-primary);
            color: var(--fg-primary);
            margin: 0;
            padding: 24px;
            line-height: 1.6;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        header { margin-bottom: 32px; padding-bottom: 16px; border-bottom: 1px solid var(--border); }
        h1 { font-size: 28px; margin: 0 0 8px; }
        .meta { color: var(--fg-secondary); font-size: 14px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 24px; }
        .card {
            background: var(--card-bg);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 20px;
        }
        .card h2 { font-size: 16px; margin: 0 0 16px; color: var(--fg-secondary); text-transform: uppercase; letter-spacing: 0.5px; }
        .stat { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid var(--border); }
        .stat:last-child { border-bottom: none; }
        .stat-label { color: var(--fg-secondary); }
        .stat-value { font-weight: 600; }
        .chart-container { height: 300px; position: relative; }
        .backend-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 600;
            margin-right: 8px;
        }
        .backend-vllm { background: #1f6feb22; color: #58a6ff; }
        .backend-tensorrt-llm { background: #764abc22; color: #bc8cff; }
        .backend-llamacpp { background: #23863622; color: #3fb950; }
        .backend-mlc-llm { background: #f7816622; color: #f78166; }
        .backend-tgi { background: #d2992222; color: #d29922; }
        .backend-ollama { background: #a371f722; color: #a371f7; }
        table { width: 100%; border-collapse: collapse; margin-top: 16px; }
        th, td { padding: 12px; text-align: left; border-bottom: 1px solid var(--border); }
        th { color: var(--fg-secondary); font-weight: 600; font-size: 12px; text-transform: uppercase; }
        tr:hover { background: var(--bg-secondary); }
        .tabs { display: flex; gap: 8px; margin-bottom: 24px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
        .tab { padding: 8px 16px; cursor: pointer; border-radius: 6px; color: var(--fg-secondary); }
        .tab.active { background: var(--bg-secondary); color: var(--fg-primary); }
        .tab-panel { display: none; }
        .tab-panel.active { display: block; }
        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }
        .summary-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }
        .summary-value { font-size: 32px; font-weight: 700; color: var(--accent); }
        .summary-label { color: var(--fg-secondary); font-size: 14px; margin-top: 4px; }
        .error { color: var(--danger); }
        .success { color: var(--success); }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Inference Benchmark Report</h1>
            <div class="meta">Generated: {{generated_at}} | Total Benchmarks: {{total_benchmarks}}</div>
        </header>

        <div class="tabs">
            <button class="tab active" onclick="showTab('overview')">Overview</button>
            <button class="tab" onclick="showTab('latency')">Latency</button>
            <button class="tab" onclick="showTab('throughput')">Throughput</button>
            <button class="tab" onclick="showTab('memory')">Memory</button>
            <button class="tab" onclick="showTab('details')">Details</button>
        </div>

        <div id="overview" class="tab-panel active">
            <div class="grid">
                <div class="card">
                    <h2>Summary</h2>
                    <div class="summary-grid" id="summary-cards"></div>
                </div>
                <div class="card">
                    <h2>Hardware</h2>
                    <div id="hardware-info"></div>
                </div>
            </div>

            <div class="card" style="margin-top: 24px;">
                <h2>Backend Comparison</h2>
                <div class="chart-container">
                    <canvas id="backend-comparison-chart"></canvas>
                </div>
            </div>
        </div>

        <div id="latency" class="tab-panel">
            <div class="grid">
                <div class="card">
                    <h2>TTFT (Time to First Token)</h2>
                    <div class="chart-container"><canvas id="ttft-chart"></canvas></div>
                </div>
                <div class="card">
                    <h2>TPOT (Time Per Output Token)</h2>
                    <div class="chart-container"><canvas id="tpot-chart"></canvas></div>
                </div>
                <div class="card">
                    <h2>E2E Latency</h2>
                    <div class="chart-container"><canvas id="e2e-chart"></canvas></div>
                </div>
            </div>
        </div>

        <div id="throughput" class="tab-panel">
            <div class="grid">
                <div class="card">
                    <h2>Requests per Second</h2>
                    <div class="chart-container"><canvas id="rps-chart"></canvas></div>
                </div>
                <div class="card">
                    <h2>Tokens per Second</h2>
                    <div class="chart-container"><canvas id="tps-chart"></canvas></div>
                </div>
            </div>
        </div>

        <div id="memory" class="tab-panel">
            <div class="grid">
                <div class="card">
                    <h2>GPU Memory Usage</h2>
                    <div class="chart-container"><canvas id="memory-chart"></canvas></div>
                </div>
                <div class="card">
                    <h2>KV Cache</h2>
                    <div class="chart-container"><canvas id="kv-cache-chart"></canvas></div>
                </div>
            </div>
        </div>

        <div id="details" class="tab-panel">
            <div class="card">
                <h2>All Benchmark Results</h2>
                <table id="results-table">
                    <thead>
                        <tr>
                            <th>Backend</th>
                            <th>Model</th>
                            <th>Dataset</th>
                            <th>TTFT P50 (ms)</th>
                            <th>TPOT P50 (ms)</th>
                            <th>E2E Latency (ms)</th>
                            <th>Throughput (req/s)</th>
                            <th>Tokens/s</th>
                            <th>GPU Mem (GB)</th>
                            <th>Status</th>
                        </tr>
                    </thead>
                    <tbody id="results-body"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        const reportData = {{report_json}};

        function showTab(tabId) {
            document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            event.target.classList.add('active');
        }

        function formatNumber(n, decimals = 2) {
            if (n === null || n === undefined) return 'N/A';
            return Number(n).toFixed(decimals);
        }

        function getBackendClass(backend) {
            return 'backend-' + backend.toLowerCase().replace('_', '-').replace('.', '-');
        }

        // Summary cards
        function renderSummary() {
            const summary = reportData.summary;
            const overall = summary.overall || {};
            const container = document.getElementById('summary-cards');

            const cards = [
                { label: 'Total Benchmarks', value: reportData.metadata.total_benchmarks },
                { label: 'Total Requests', value: overall.total_requests || 0 },
                { label: 'Successful', value: overall.successful_requests || 0 },
                { label: 'Failed', value: overall.failed_requests || 0 },
                { label: 'Avg Latency (ms)', value: formatNumber(overall.avg_latency_ms) },
            ];

            container.innerHTML = cards.map(c => `
                <div class="summary-card">
                    <div class="summary-value">${c.value}</div>
                    <div class="summary-label">${c.label}</div>
                </div>
            `).join('');
        }

        // Hardware info
        function renderHardware() {
            const hw = reportData.hardware_info;
            const container = document.getElementById('hardware-info');
            if (!hw || Object.keys(hw).length === 0) {
                container.innerHTML = '<p class="fg-secondary">No hardware info available</p>';
                return;
            }
            container.innerHTML = Object.entries(hw).map(([k, v]) => `
                <div class="stat">
                    <span class="stat-label">${k.replace(/_/g, ' ')}</span>
                    <span class="stat-value">${JSON.stringify(v)}</span>
                </div>
            `).join('');
        }

        // Charts
        const colorPalette = [
            '#58a6ff', '#bc8cff', '#3fb950', '#f78166', '#d29922', '#a371f7',
            '#79c0ff', '#d2a8ff', '#5cd171', '#ffa657', '#e3b341', '#c4a5ff'
        ];

        function getBackendData(metricKey, valueKey = 'metrics') {
            const byBackend = {};
            reportData.results.forEach(r => {
                const backend = r.backend || 'unknown';
                const metrics = r[valueKey] || {};
                const val = metrics[metricKey];
                if (val !== null && val !== undefined) {
                    if (!byBackend[backend]) byBackend[backend] = [];
                    byBackend[backend].push(val);
                }
            });
            return byBackend;
        }

        function createBarChart(ctx, data, options = {}) {
            const labels = Object.keys(data);
            const values = labels.map(l => data[l].reduce((a,b)=>a+b,0)/data[l].length);
            return new Chart(ctx, {
                type: 'bar',
                data: {
                    labels,
                    datasets: [{
                        label: options.label || 'Value',
                        data: values,
                        backgroundColor: labels.map((_, i) => colorPalette[i % colorPalette.length] + '80'),
                        borderColor: labels.map((_, i) => colorPalette[i % colorPalette.length]),
                        borderWidth: 2,
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: {
                        y: { beginAtZero: true, grid: { color: 'var(--border)' } },
                        x: { grid: { display: false } }
                    },
                    ...options
                }
            });
        }

        function createGroupedBarChart(ctx, backends, metricKey, datasetKey = 'metrics') {
            const datasets = backends.map((backend, i) => {
                const vals = reportData.results
                    .filter(r => r.backend === backend)
                    .map(r => r[datasetKey]?.[metricKey])
                    .filter(v => v !== null && v !== undefined);
                return {
                    label: backend,
                    data: vals,
                    backgroundColor: colorPalette[i % colorPalette.length] + '80',
                    borderColor: colorPalette[i % colorPalette.length],
                    borderWidth: 2,
                };
            }).filter(d => d.data.length > 0);

            return new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: datasets[0]?.data.map((_, i) => `Run ${i+1}`) || [],
                    datasets
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { position: 'top' } },
                    scales: {
                        y: { beginAtZero: true, grid: { color: 'var(--border)' } },
                        x: { grid: { display: false } }
                    }
                }
            });
        }

        function renderCharts() {
            const backends = [...new Set(reportData.results.map(r => r.backend))];

            // Backend comparison (latency)
            const comparisonCtx = document.getElementById('backend-comparison-chart').getContext('2d');
            const latencyData = {};
            backends.forEach(b => {
                const vals = reportData.results
                    .filter(r => r.backend === b)
                    .map(r => r.metrics?.mean_latency)
                    .filter(v => v !== null && v !== undefined);
                if (vals.length) latencyData[b] = vals.reduce((a,b)=>a+b,0)/vals.length;
            });
            new Chart(comparisonCtx, {
                type: 'bar',
                data: {
                    labels: Object.keys(latencyData),
                    datasets: [{
                        label: 'Avg Latency (ms)',
                        data: Object.values(latencyData),
                        backgroundColor: Object.keys(latencyData).map((_, i) => colorPalette[i % colorPalette.length] + '80'),
                        borderColor: Object.keys(latencyData).map((_, i) => colorPalette[i % colorPalette.length]),
                        borderWidth: 2,
                    }]
                },
                options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true } } }
            });

            // TTFT
            const ttftCtx = document.getElementById('ttft-chart').getContext('2d');
            createGroupedBarChart(ttftCtx, backends, 'ttft_p50');

            // TPOT
            const tpotCtx = document.getElementById('tpot-chart').getContext('2d');
            createGroupedBarChart(tpotCtx, backends, 'tpot_p50');

            // E2E
            const e2eCtx = document.getElementById('e2e-chart').getContext('2d');
            createGroupedBarChart(e2eCtx, backends, 'mean_latency');

            // RPS
            const rpsCtx = document.getElementById('rps-chart').getContext('2d');
            createGroupedBarChart(rpsCtx, backends, 'requests_per_second');

            // TPS
            const tpsCtx = document.getElementById('tps-chart').getContext('2d');
            createGroupedBarChart(tpsCtx, backends, 'tokens_per_second');

            // Memory
            const memCtx = document.getElementById('memory-chart').getContext('2d');
            createGroupedBarChart(memCtx, backends, 'peak_gpu_memory_gb');

            // KV Cache
            const kvCtx = document.getElementById('kv-cache-chart').getContext('2d');
            createGroupedBarChart(kvCtx, backends, 'kv_cache_usage_gb');
        }

        function renderTable() {
            const tbody = document.getElementById('results-body');
            tbody.innerHTML = reportData.results.map(r => {
                const m = r.metrics || {};
                const backendClass = getBackendClass(r.backend);
                return `
                    <tr>
                        <td><span class="backend-badge ${backendClass}">${r.backend}</span></td>
                        <td>${r.model || 'N/A'}</td>
                        <td>${r.dataset || 'N/A'}</td>
                        <td>${formatNumber(m.ttft_p50)}</td>
                        <td>${formatNumber(m.tpot_p50)}</td>
                        <td>${formatNumber(m.mean_latency)}</td>
                        <td>${formatNumber(m.requests_per_second)}</td>
                        <td>${formatNumber(m.tokens_per_second)}</td>
                        <td>${formatNumber(m.peak_gpu_memory_gb)}</td>
                        <td class="${r.error ? 'error' : 'success'}">${r.error ? 'Failed' : 'Success'}</td>
                    </tr>
                `;
            }).join('');
        }

        // Initialize
        renderSummary();
        renderHardware();
        renderCharts();
        renderTable();
    </script>
</body>
</html>
"""


class HTMLReporter:
    """Generates interactive HTML reports with Chart.js visualizations."""

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path.cwd() / "benchmark_results"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        results: List[Dict[str, Any]],
        metadata: Dict[str, Any] = None,
        hardware_info: Dict[str, Any] = None,
        software_info: Dict[str, Any] = None,
        output_name: str = None
    ) -> Path:
        """Generate HTML report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_name = output_name or f"benchmark_{timestamp}"
        output_path = self.output_dir / f"{output_name}.html"

        # Prepare metadata
        meta = metadata or {}
        meta.update({
            "generated_at": datetime.now().isoformat(),
            "total_benchmarks": len(results),
        })

        # Compute summary
        summary = self._compute_summary(results)

        # Prepare data for template
        template_data = {
            "generated_at": meta["generated_at"],
            "total_benchmarks": meta["total_benchmarks"],
            "summary": summary,
            "hardware_info": hardware_info or {},
            "software_info": software_info or {},
            "results": results,
        }

        # Render template
        html = HTML_TEMPLATE.replace("{{report_json}}", json.dumps(template_data, default=str))
        html = html.replace("{{generated_at}}", meta["generated_at"])
        html = html.replace("{{total_benchmarks}}", str(meta["total_benchmarks"]))

        with open(output_path, 'w') as f:
            f.write(html)

        logger.info(f"HTML report saved to {output_path}")
        return output_path

    def _compute_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute aggregate summary statistics."""
        if not results:
            return {}

        by_backend = {}
        for r in results:
            backend = r.get("backend", "unknown")
            if backend not in by_backend:
                by_backend[backend] = []
            by_backend[backend].append(r)

        summary = {
            "by_backend": {},
            "overall": {
                "total_requests": sum(r.get("total_requests", 0) for r in results),
                "successful_requests": sum(r.get("successful_requests", 0) for r in results),
                "failed_requests": sum(r.get("failed_requests", 0) for r in results),
            }
        }

        for backend, benchmarks in by_backend.items():
            latencies = []
            throughputs = []
            ttfts = []
            tpots = []
            memories = []

            for b in benchmarks:
                metrics = b.get("metrics", {})
                if "mean_latency" in metrics:
                    latencies.append(metrics["mean_latency"])
                if "requests_per_second" in metrics:
                    throughputs.append(metrics["requests_per_second"])
                if "ttft_p50" in metrics:
                    ttfts.append(metrics["ttft_p50"])
                if "tpot_p50" in metrics:
                    tpots.append(metrics["tpot_p50"])
                if "peak_gpu_memory_gb" in metrics:
                    memories.append(metrics["peak_gpu_memory_gb"])

            summary["by_backend"][backend] = {
                "benchmarks_count": len(benchmarks),
                "avg_latency_ms": sum(latencies) / len(latencies) if latencies else None,
                "avg_throughput_rps": sum(throughputs) / len(throughputs) if throughputs else None,
                "avg_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None,
                "avg_tpot_ms": sum(tpots) / len(tpots) if tpots else None,
                "avg_memory_gb": sum(memories) / len(memories) if memories else None,
                "models_tested": list(set(b.get("model") for b in benchmarks if b.get("model"))),
            }

        all_latencies = [m for b in by_backend.values() for m in
                        [r.get("metrics", {}).get("mean_latency") for r in b if r.get("metrics", {}).get("mean_latency")]]
        summary["overall"]["avg_latency_ms"] = sum(all_latencies) / len(all_latencies) if all_latencies else None

        return summary