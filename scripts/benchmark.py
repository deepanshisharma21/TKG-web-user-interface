"""Latency of common traversals on FalkorDB (compare with Neo4j numbers from your old setup).

Usage:  python -m scripts.benchmark
"""
import statistics
import time

from src.tkg import queries

RUNS = 20
CASES = {
    "speaker history": lambda: queries.get_person_timeline("Person_001"),
    "candidate journey": lambda: queries.get_candidate_journey("Candidate_01"),
    "topic concerns": lambda: queries.find_cross_group_concerns("communication"),
    "compare meetings": lambda: queries.compare_meetings("HR_Round1", "HR_Round2"),
}
print(f"{'case':22} {'median ms':>10} {'p95 ms':>10}")
for name, fn in CASES.items():
    fn()                                          # warm-up
    times = []
    for _ in range(RUNS):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    print(f"{name:22} {statistics.median(times):10.1f} {times[int(RUNS * .95) - 1]:10.1f}")
