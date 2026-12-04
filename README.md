# Project 2: Pneumonia Detection API

## Problem
Hospital settings mein X-ray images ko analyze karke pneumonia detect karna, taake doctors ki madad ho sake aur timely treatment possible ho.

## How to run
1. Activate virtual environment:
   `.venv\Scripts\activate`
2. Start the server:
   `uvicorn app:app --reload`
3. Open in browser: `http://127.0.0.1:8000/docs`

## Evaluation (Tests)
All 8 automated tests pass successfully.
Output from `pytest -q test_api.py`:
> 8 passed, 1 warning in 20.62s

*(Note: The warning is just a deprecation warning from Starlette, it does not affect functionality)*

## Latency Benchmark
Output from `python bench.py`:
- n=50 p50=222 ms p95=255 ms max=305 ms
- Throughput with 1 worker ~ 4.5 requests/s

**Hardware Used:** 
- CPU: Intel Core i5 (or your CPU model)
- RAM: 8GB (or your RAM)

## Capacity Estimation (Little's Law)
Using Little's Law (L = λW), with p50 = 222 ms:
One worker can theoretically handle: 86400 seconds / 0.222 seconds ≈ 389,189 requests per day.
*(Real-world capacity will be lower due to p95 tail latency and processing limits)*

## Bad Input Test
I tried uploading a text file (`app.py`) to the `/predict` endpoint. The API correctly rejected it with a `415 Unsupported Media Type` error, showing proper validation.