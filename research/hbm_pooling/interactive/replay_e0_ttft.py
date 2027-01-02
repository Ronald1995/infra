"""Replay E0. Run with e0_80.json.gz and align80.gz as positional arguments.

First gzip JSON: req rows [arrival_s, ttft_ms, prompt, cache_read, ...]
from profile_export.jsonl (successful non-warmup AgentX requests). Keys
0,1,2 contain nonempty scheduler rows [time_s, tokens, running, waiting]
using record type 1 indices 4 (ns),9,10,11, with last telemetry time
per node at 1500s. Second gzip JSON: cluster_metrics_1s rows
[client_time_s, [waiting0,...], [waiting1,...], [waiting2,...]].
Client origin is the first included request. No request contents needed.
"""
import bisect
import gzip
import json
import sys
from collections import deque
from statistics import mean


def align(data, metrics):
    slots = []
    for k in range(3):
        rows = sorted(data[str(k)])
        times = [x[0] for x in rows]

        def error(offset):
            return mean(abs(rows[max(0, bisect.bisect(times, x[0]-offset)-1)][3]
                            - x[k+1][0]) for x in metrics if 60 < x[0] < 900 and x[k+1])

        offset = min(range(80, 190), key=error)
        print("node, offset, queue MAE", k, offset, error(offset))
        slots.extend((x[0]+offset, x[1]) for x in rows)
    return sorted(slots)


def replay(requests, slots, weight, floor):
    queue = deque()
    index = 0
    result = []
    for t, tokens in slots:
        if t < 60:
            continue
        while index < len(requests) and requests[index][0] <= t:
            a, ttft, prompt, cached, *_ = requests[index]
            queue.append([a, ttft/1000, (prompt-cached)*weight])
            index += 1
        while queue and tokens >= queue[0][2]:
            a, actual, work = queue.popleft()
            tokens -= work
            result.append((a, max(floor, t-a), actual))
        if queue:
            queue[0][2] -= tokens
    return result


def report(data, metrics):
    slots = align(data, metrics)
    req = sorted(x for x in data["req"] if 60 <= x[0] < 1500)
    floor = mean(x[1]/1000 for x in req if x[0] < 300)
    rate = len(req)/(1440*3)
    print("floor, arrival/P", floor, rate)
    validation = replay(req, slots, 1, floor)
    assert len(validation) == len(req)
    for lo, hi in [(60, 900), (900, 1200), (1200, 1500), (900, 1500),
                   (60, 1500), (300, 360)]:
        group = [x for x in validation if lo <= x[0] < hi]
        errors = [mean(p-y for a, p, y in group if i <= a < i+60)
                  for i in range(lo, hi, 60)]
        print(lo, hi, len(group), "model, measured, minute MAE",
              mean(x[1] for x in group), mean(x[2] for x in group), mean(map(abs, errors)))

    def curve(target):
        rows = replay(req, slots, target/rate, floor)
        return mean(x[1] for x in rows) if len(rows) == len(req) else float("inf")

    low, high = 0, rate
    assert floor < 5 < curve(high)
    for _ in range(22):
        mid = (low+high)/2
        if curve(mid) <= 5:
            low = mid
        else:
            high = mid
    for x in (2, 2.5, 3, 3.25, 3.5, 3.55, 3.56, 3.57, 3.58, 3.59, 3.6, low, 3.7, 3.8, 3.9, 4, rate):
        print(x, curve(x))
    decode = (13.063 + .7817*14.7)/2200 * (106474498/98827)
    dp = 14.7/decode
    print("cycle, DP, ratio", 5+decode, dp, 2*dp/low)
    for cards in (56, 64):
        best = (0, 0, 0)
        for p in range(1, cards//8):
            n = (cards-8*p)//4
            cap = min(p*low, n*dp)
            best = max(best, (cap, p, n))
        cap, p, n = best
        demand = cap/n * (106474498/98827)
        batch = demand*13.063/(2200-demand*.7817)
        ttft = curve(cap/p)
        print("cards, P, DP, RPS, TTFT, batch, sessions, 5s envelope",
              cards, p, n, cap, ttft, batch, cap*ttft+n*batch, cap*5+n*batch)


if __name__ == "__main__":
    report(*(json.load(gzip.open(path)) for path in sys.argv[1:]))
