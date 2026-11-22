# Dashboard load test (Locust)

Host http://127.0.0.1:8501, 45s per step. Users poll /api/state every ~250 ms like an open dashboard tab; 1 extra user scrapes /metrics every 5 s.

| Concurrent users | Requests | Throughput (RPS) | Failure rate | Average (ms) | Median (ms) | 95th pct (ms) | 99th pct (ms) | Max (ms) | Video processing FPS during test |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 1,469 | 33.1 | 0.00 % | 3.4 | 2 | 8 | 9 | 150 | 17.0 (before 18.3) |
| 50 | 8,050 | 181.8 | 0.00 % | 3.5 | 2 | 8 | 11 | 113 | 16.1 (before 17.6) |
| 100 | 16,277 | 368.5 | 0.00 % | 4.0 | 3 | 9 | 14 | 128 | 14.6 (before 17.5) |
| 200 | 32,604 | 738.2 | 0.00 % | 5.1 | 4 | 11 | 21 | 142 | 12.8 (before 17.6) |
| 400 | 57,277 | 1307.2 | 0.00 % | 24.6 | 20 | 53 | 100 | 367 | 8.7 (before 17.5) |
