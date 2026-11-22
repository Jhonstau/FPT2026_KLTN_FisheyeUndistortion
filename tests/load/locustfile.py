"""Load test for the dashboard API (thesis checklist 3.2).

Each simulated user behaves like an open dashboard tab: it polls /api/state (the page polls every 250 ms),
now and then opens the saved-prediction list, changes a setting, and Prometheus scrapes /metrics.
The MJPEG video streams are not part of the test: they are one long-lived connection per tab and their cost is the
processing loop, which runs once whatever the number of viewers.

    # with the dashboard running on :8501 (python Pipeline/dashboard.py --no-browser --open sample)
    .venv/Scripts/locust -f tests/load/locustfile.py --host http://127.0.0.1:8501 \\
        --headless -u 100 -r 20 -t 60s --csv Pipeline/outputs/loadtest/u100
    # or: python tests/load/run_load_test.py   (runs 10 / 50 / 100 / 200 users and writes a summary table)
"""
import random

from locust import HttpUser, between, task


class DashboardViewer(HttpUser):
    wait_time = between(0.2, 0.3)          # the page polls /api/state every 250 ms

    @task(40)
    def poll_state(self):
        self.client.get("/api/state", name="/api/state")

    @task(2)
    def history(self):
        self.client.get("/api/history?limit=50", name="/api/history")

    @task(1)
    def health(self):
        self.client.get("/api/health", name="/api/health")

    @task(1)
    def change_setting(self):
        # harmless toggles: the status panel and the statistics window do not stop the video
        self.client.post("/api/control", json={"hud": random.random() < 0.5}, name="/api/control")


class PrometheusScraper(HttpUser):
    wait_time = between(4.5, 5.5)          # a typical 5 s scrape interval
    fixed_count = 1

    @task
    def scrape(self):
        self.client.get("/metrics", name="/metrics")
