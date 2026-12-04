"""Undervisited Radar — logistic-regression ranker.

Reads one snapshot JSON (240-340 Roblox games) and writes the ranked list
of <=10 eligible games (<25,000 visits) predicted to pass 100,000 visits
within 30 days.

Model: logistic regression, 17 features, fitted on all 12 practice
snapshots (2,325 eligible games, 68 breakouts), L2=1.0. Features cover
level (log visits / log recent means), trend (log-slopes, acceleration),
engagement (favorites ratio, session length, days since release) and a
30-day exponential projection of recent mean daily visits.

List length adapts to the week kind (quiet 3 / normal 5 / viral 10 /
no-breakout 0); the week kind comes from the median log-slope of the
established games (>=25,000 visits) in the same snapshot.

Pure stdlib, deterministic, no network. Reads /input/<id>.in and writes
/output/<id>.out. Locally: python3 main.py [input.json [output.json]]
or env MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR.
"""

import json
import math
import os
import statistics
import sys

# Fitted weights: W[0] is the intercept, W[1:] align with MU / SD / feats.
W = [-4.439015758732757, 0.13779294837438272, 0.33614333648138217, -0.08268869234736244, 0.2611813747953752, 0.10890213325745458, -0.5809467336307326, 0.3604564709790009, 0.22931635396838632, -0.3317522108165307, -0.14439593251320204, 0.5416701251363496, -0.02302610897208228, -0.7008699365426027, 0.5185487349066734, 0.3140038659235419, 0.42043159817173603, -0.05630995276161085]
MU = [4.68177183660289, 4.696691057957086, 4.5932935808473845, 0.015251570187278414, 0.014552141787320444, 0.008236247390076508, 0.052467210006016916, 1.3879956989247302, 3.5727746340272803, 11.931612903225806, 1.369390730892297, 8.059431624644303, 0.96840317166952, 9.530782465558602, -3.121326988077782, 0.016110752397556695, 3.8602841267645207]
SD = [1.58916289108206, 1.614792365672087, 1.54622841762219, 0.08694058907768588, 0.14307307888585435, 0.1497995888260524, 0.029846974926636672, 0.7675151527226812, 1.5817431155028097, 4.0277599340967605, 1.1922852176762284, 1.3163214084674832, 0.8159081225175304, 1.9491674897867417, 1.2584651759507932, 0.07234109124405663, 1.825148793884069]
LENGTHS = {"quiet": 3, "normal": 5, "viral": 10, "none": 0}
# Median log-slope cut points for the week kind: below the first cut the
# week has no breakout, below the second it is quiet, below the third
# normal, at or above it viral.
WEEK_CUTS = (-0.016, -0.006, 0.012)


def logslope(d):
    xs = [i for i, v in enumerate(d) if v > 0]
    ys = [math.log(v) for v in d if v > 0]
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_feats(g):
    d = g["daily_visits"]
    nz = sum(1 for v in d if v > 0)
    m3 = sum(d[-3:]) / len(d[-3:]) if len(d) >= 3 else sum(d) / len(d)
    m7 = sum(d[-7:]) / len(d[-7:]) if len(d) >= 7 else sum(d) / len(d)
    last = d[-1]
    s = logslope(d)
    s7 = logslope(d[-7:])
    s1 = logslope(d[:7])
    visits = g["visits"]
    favr = g["favorites"] / max(visits, 1)
    sess = g.get("avg_session_min", 13.0)
    days = g.get("days_since_release", 14)
    pos = [v for v in d if v > 0]
    med = statistics.median(pos) if pos else 1
    mx = max(d)
    others = [v for v in d if v != mx] or [1]
    spike2 = mx / max(sum(others) / len(others), 1)
    return {
        "m3": m3,
        "m7": m7,
        "last": last,
        "slope": s,
        "s7": s7,
        "s1": s1,
        "accel": s7 - s1,
        "favr": favr,
        "sess": sess,
        "days": days,
        "nz": nz,
        "spike2": spike2,
        "med": med,
        "last_vs_m7": last / max(m7, 1),
        "visits": visits,
        "lm3": math.log(max(m3, 1)),
        "llast": math.log(max(last, 1)),
        "lvis": math.log(max(visits, 1)),
        "lm7": math.log(max(m7, 1)),
    }


def feat_vec(f):
    s = min(max(f["slope"], -0.05), 0.25)
    proj = f["visits"] + sum(f["m3"] * math.exp(s * t) for t in range(1, 31))
    need = max((100000 - f["visits"]) / 30, 1.0)
    nzf = min(f["nz"], 14) / 14
    return [
        f["lm3"],
        f["llast"],
        f["lm7"],
        f["slope"],
        f["s7"],
        f["accel"],
        min(f["favr"], 0.2),
        min(f["sess"], 40) / 10,
        math.log(max(f["days"], 1)),
        f["nz"],
        f["last_vs_m7"],
        f["lvis"],
        min(math.log(max(f["spike2"], 1)), 3.0),
        math.log(max(proj, 1)),
        math.log(max(f["m3"] / need, 0.01)),
        f["slope"] * nzf,
        f["lm3"] * nzf,
    ]


def predict(feats):
    z = W[0] + sum(
        w * (x - mu) / sd for w, mu, sd, x in zip(W[1:], MU, SD, feats)
    )
    z = min(max(z, -30), 30)
    return 1.0 / (1.0 + math.exp(-z))


def week_kind(snap):
    games = snap["games"] if isinstance(snap, dict) else snap
    est = [g for g in games if g["visits"] >= 25000]
    if not est:
        return "normal"
    ms = statistics.median([logslope(g["daily_visits"]) for g in est])
    if ms < WEEK_CUTS[0]:
        return "none"
    if ms < WEEK_CUTS[1]:
        return "quiet"
    if ms < WEEK_CUTS[2]:
        return "normal"
    return "viral"


def rank_snapshot(snap):
    games = snap["games"] if isinstance(snap, dict) else snap
    elig = [g for g in games if g["visits"] < 25000]
    kind = week_kind(snap)
    length = LENGTHS[kind]
    if length == 0 or not elig:
        return []
    scored = [
        (-predict(feat_vec(game_feats(g))), g["id"]) for g in elig
    ]
    scored.sort()
    return [gid for _, gid in scored[:length]]


def process(in_path, out_path):
    with open(in_path) as fh:
        snap = json.load(fh)
    ranked = rank_snapshot(snap)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
            stem = os.path.basename(in_path)
            if stem.endswith(".in"):
                stem = stem[:-3]
            out_path = os.path.join(out_dir, stem + ".out")
        process(in_path, out_path)
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not cases:
        snap = json.load(sys.stdin)
        sys.stdout.write(json.dumps({"ranked": rank_snapshot(snap)}) + "\n")
        return 0
    for name in cases:
        process(
            os.path.join(in_dir, name),
            os.path.join(out_dir, name[:-3] + ".out"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
