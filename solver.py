"""
Pure-logic Wordle solver that knows NO English.

To this solver the hidden word is just one of 26^5 = 11,881,376 letter
strings, all equally likely. It only uses the colour feedback (and, in
strict mode, the fact that the game rejected a guess).

Modes
  free    any 5-letter string may be guessed. Each turn it picks the guess
          that splits the remaining possibilities most evenly across the
          243 colour patterns (maximum expected information / entropy).
  strict  real Wordle rules: only real words are accepted. The solver
          does not know which strings are words, so it tries possible
          answers in random order until the game accepts one. Rejections
          cost no turn but are counted. A rejected string also cannot be
          the answer (the answer is always accepted), so it is removed.

Run
  python solver.py --mode free             all 2,309 official answers
  python solver.py --mode strict
  python solver.py --mode free --games 200 quick run on a random subset
  python solver.py --watch crane           show one game step by step

Needs: numpy (matplotlib optional, for the chart).
"""

import argparse
import json
import math
import os
import random
import time
from collections import Counter

import numpy as np

import wordle

L = 5
A = 26
N_ALL = A ** L                      # 11,881,376
POW3 = np.array([81, 27, 9, 3, 1], dtype=np.int16)
POW26 = np.array([A ** (L - 1 - i) for i in range(L)], dtype=np.int64)

_ALL = None


def all_strings():
    """(N_ALL, 5) uint8 array; row k is the string whose base-26 code is k."""
    global _ALL
    if _ALL is None:
        idx = np.arange(N_ALL, dtype=np.int64)
        _ALL = np.empty((N_ALL, L), dtype=np.uint8)
        for i in range(L):
            _ALL[:, i] = (idx // POW26[i]) % A
    return _ALL


def encode(word):
    return np.frombuffer(word.encode(), dtype=np.uint8) - ord("a")


def to_code(word):
    return int((encode(word).astype(np.int64) * POW26).sum())


def to_word(letters):
    return bytes((np.asarray(letters) + ord("a")).astype(np.uint8)).decode()


# ----------------------------------------------------------------------------
# Vectorized scoring: many guesses x many candidates at once
# ----------------------------------------------------------------------------

def patterns(G, C):
    """
    G: (M,5) guesses, C: (S,5) candidate answers (uint8 letters 0..25).
    Returns (M,S) int16 pattern codes, identical to wordle.score().

    Repeated letters: position i is yellow if it is not green and the answer
    has more copies of that letter (outside green spots) than there are
    earlier non-green copies of it in the guess.
    """
    G = np.asarray(G, dtype=np.uint8)
    C = np.asarray(C, dtype=np.uint8)
    green = G[:, None, :] == C[None, :, :]          # (M,S,5)
    notgreen = ~green
    code = np.zeros(green.shape[:2], dtype=np.int16)
    for i in range(L):
        gi = G[:, i][:, None]                       # (M,1)
        avail = np.zeros(code.shape, dtype=np.int8)
        for j in range(L):
            avail += (C[None, :, j] == gi) & notgreen[:, :, j]
        earlier = np.zeros(code.shape, dtype=np.int8)
        for k in range(i):
            same = (G[:, k] == G[:, i])[:, None]
            earlier += same & notgreen[:, :, k]
        yellow = notgreen[:, :, i] & (avail > earlier)
        code = code * 3 + (green[:, :, i] * 2 + yellow).astype(np.int16)
    return code


def filter_candidates(cand, guess_letters, pattern, chunk=2_000_000):
    """Keep the candidate codes whose pattern against `guess` matches."""
    allv = all_strings()
    g = np.asarray(guess_letters, dtype=np.uint8)
    tiles = wordle.decode(int(pattern))
    shown = {int(g[i]) for i in range(L) if tiles[i] > 0}     # letter is in the word
    absent = {int(g[i]) for i in range(L) if tiles[i] == 0} - shown
    keep = []
    for s in range(0, len(cand), chunk):
        part = cand[s:s + chunk]
        C = allv[part]
        # cheap column checks first (exact check below catches the rest)
        m = np.ones(len(part), dtype=bool)
        for i in range(L):
            m &= (C[:, i] == g[i]) if tiles[i] == 2 else (C[:, i] != g[i])
        for c in absent:
            m &= ~(C == c).any(axis=1)
        for c in shown:
            m &= (C == c).any(axis=1)
        part, C = part[m], C[m]
        if len(part):
            p = patterns(g[None, :], C)[0]
            keep.append(part[p == pattern])
    return np.concatenate(keep) if keep else cand[:0]


def entropy_rows(codes):
    """Entropy (bits) of the pattern distribution in each row of codes (M,S)."""
    M, S = codes.shape
    flat = codes.astype(np.int64) + 243 * np.arange(M)[:, None]
    counts = np.bincount(flat.ravel(), minlength=243 * M).reshape(M, 243)
    p = counts / S
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=1)
    return h


# ----------------------------------------------------------------------------
# Free mode: maximum-information guesses
# ----------------------------------------------------------------------------

class FreeSolver:
    SAMPLE = 4000      # candidates used to estimate entropy when there are many
    POOL = 250         # guesses of each kind considered per turn

    def __init__(self, seed=0):
        self.seed = seed
        self.cache = {}    # history tuple -> (candidates, next guess)

    def _rng(self, history):
        return np.random.default_rng(abs(hash((self.seed, history))) % (2 ** 32))

    def _pool(self, cand, history, rng):
        allv = all_strings()
        tested = {c for w, _ in history for c in w}
        untested = [i for i in range(A) if chr(i + 97) not in tested]
        pool = []
        # (a) possible answers - the only guesses that can win this turn
        pick = rng.choice(len(cand), size=min(self.POOL, len(cand)), replace=False)
        pool.append(allv[cand[pick]])
        # (b) letter probes: five distinct untested letters (nonsense allowed)
        if len(untested) >= 1:
            probes = np.empty((self.POOL, L), dtype=np.uint8)
            for r in range(self.POOL):
                src = untested if len(untested) >= L else untested + list(range(A))
                probes[r] = rng.choice(src, size=L, replace=len(set(src)) < L)
            pool.append(probes)
        # (c) mixes: each position drawn from letters still possible there
        sample = allv[cand[rng.choice(len(cand), size=min(2000, len(cand)), replace=False)]]
        mix = np.stack([rng.choice(sample[:, i], size=self.POOL) for i in range(L)], axis=1)
        pool.append(mix.astype(np.uint8))
        return np.unique(np.concatenate(pool), axis=0)

    def choose(self, cand, history):
        allv = all_strings()
        n = len(cand)
        if n <= 2:
            return allv[cand[0]]
        rng = self._rng(history)
        pool = self._pool(cand, history, rng)
        if n > self.SAMPLE:
            sample = allv[cand[rng.choice(n, size=self.SAMPLE, replace=False)]]
        else:
            sample = allv[cand]
        h = np.concatenate([entropy_rows(patterns(pool[s:s + 50], sample))
                            for s in range(0, len(pool), 50)])
        # small bonus for guesses that could themselves be the answer
        pool_codes = (pool.astype(np.int64) * POW26).sum(axis=1)
        is_cand = np.isin(pool_codes, cand)
        h = h + is_cand * (math.log2(n) / n)
        return pool[int(np.argmax(h))]

    def play(self, answer, verbose=False):
        game = wordle.Wordle(answer, strict=False, max_guesses=None)
        cand = np.arange(N_ALL, dtype=np.int32)
        history = ()
        while not game.over:
            if history in self.cache:
                cand, g = self.cache[history]
            else:
                g = self.choose(cand, history)
                if len(cand) > 500:
                    self.cache[history] = (cand, g)
            word = to_word(g)
            r = game.guess(word)
            if verbose:
                print(f"  {word.upper()}  {wordle.coloured(word, r.pattern)}"
                      f"   ({len(cand):,} possibilities before this guess)")
            history = history + ((word, r.pattern),)
            if not r.solved:
                key = history
                if key in self.cache:
                    cand = self.cache[key][0]
                else:
                    cand = filter_candidates(cand, g, r.pattern)
        return {"answer": answer, "guesses": game.turns, "rejections": 0,
                "words": [w for w, _ in game.history]}


# ----------------------------------------------------------------------------
# Strict mode: has to find real words by trial
# ----------------------------------------------------------------------------

ALLOWED_CODES = np.array(sorted(to_code(w) for w in wordle.ALLOWED), dtype=np.int32)


class StrictSolver:
    """
    Each turn: shuffle the remaining possible answers and submit them one
    by one until the game accepts one. Every rejection is free but is
    recorded, and the rejected string is crossed off (the real answer is
    always accepted, so a rejected string cannot be it).

    For speed, the shuffling is simulated in one step: in a random order,
    the first accepted string is a uniformly random accepted candidate, and
    the strings before it are a random sample of the rejected candidates.
    The solver's behaviour is identical; it still never looks at the word
    list itself - only the game does, as in real Wordle.
    """

    def __init__(self, seed=0, keep_rejected=0):
        self.rng = np.random.default_rng(seed)
        self.keep_rejected = keep_rejected   # store up to this many rejected strings per game

    def _sample_rejected(self, cand, acc_codes, m):
        """m distinct random candidates that the game would reject."""
        if m == 0:
            return cand[:0]
        if len(cand) == N_ALL:
            out = np.empty(0, dtype=np.int32)
            while len(out) < m:
                x = self.rng.integers(N_ALL, size=2 * m, dtype=np.int32)
                x = np.unique(np.concatenate([out, x[~np.isin(x, acc_codes)]]))
                out = x
            return self.rng.permutation(out)[:m]
        pool = np.setdiff1d(cand, acc_codes, assume_unique=True)
        return pool[self.rng.choice(len(pool), size=m, replace=False)]

    def play(self, answer, verbose=False):
        game = wordle.Wordle(answer, strict=True, max_guesses=None)
        allv = all_strings()
        cand = np.arange(N_ALL, dtype=np.int32)
        rejected_total = 0
        rejected_kept = []
        while not game.over:
            n = len(cand)
            if n == N_ALL:
                # first turn: every string is possible, so the accepted
                # candidates are exactly the accepted words (no search needed)
                acc_codes = ALLOWED_CODES
            else:
                acc_codes = cand[np.isin(cand, ALLOWED_CODES, assume_unique=True)]
            k = len(acc_codes)
            # number of rejected strings tried before the first accepted one
            # in a random shuffle of all n candidates
            n_rej = int(self.rng.choice(n, size=k, replace=False).min()) if k < n else 0
            pick = int(acc_codes[self.rng.integers(k)])
            rej = self._sample_rejected(cand, acc_codes, n_rej)
            for code in rej[: max(0, self.keep_rejected - len(rejected_kept))]:
                rejected_kept.append(to_word(allv[code]))
            rejected_total += n_rej
            word = to_word(allv[pick])
            r = game.guess(word)
            assert r.accepted
            if verbose:
                print(f"  {word.upper()}  {wordle.coloured(word, r.pattern)}"
                      f"   ({n:,} possibilities, {n_rej:,} rejected tries first)")
            if not r.solved:
                cand = filter_candidates(cand, allv[pick], r.pattern)
                if len(rej):
                    cand = np.setdiff1d(cand, rej, assume_unique=True)
        return {"answer": answer, "guesses": game.turns, "rejections": rejected_total,
                "words": [w for w, _ in game.history], "rejected_sample": rejected_kept}


# ----------------------------------------------------------------------------
# Running experiments
# ----------------------------------------------------------------------------

def summarize(results, mode, seconds):
    g = [r["guesses"] for r in results]
    hist = Counter(g)
    out = {
        "mode": mode, "games": len(g),
        "mean_guesses": sum(g) / len(g), "max_guesses": max(g),
        "solved_within_6": sum(x <= 6 for x in g) / len(g),
        "histogram": {k: hist[k] for k in sorted(hist)},
        "seconds": round(seconds, 1),
    }
    if mode == "strict":
        rj = [r["rejections"] for r in results]
        out["mean_rejections"] = sum(rj) / len(rj)
        out["max_rejections"] = max(rj)
    return out


def chart(summary, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    h = summary["histogram"]
    xs = list(range(1, max(h) + 1))
    ys = [h.get(x, 0) for x in xs]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(xs, ys, color=["#4a7fb5" if x <= 6 else "#c0504d" for x in xs])
    ax.axvline(6.5, color="#888", ls="--", lw=1)
    ax.text(6.6, max(ys) * 0.95, "real Wordle limit", color="#666", fontsize=9)
    ax.set_xlabel("guesses needed")
    ax.set_ylabel("games")
    ax.set_title(f"No-English solver, {summary['mode']} mode: "
                 f"mean {summary['mean_guesses']:.2f} guesses "
                 f"over {summary['games']} answers")
    ax.set_xticks(xs)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return True


def main():
    ap = argparse.ArgumentParser(description="No-English Wordle solver")
    ap.add_argument("--mode", choices=["free", "strict"], default="free")
    ap.add_argument("--games", type=int, help="random subset size (default: all 2,309)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--watch", help="play one game with this answer, step by step")
    ap.add_argument("--out", default="results", help="output folder")
    args = ap.parse_args()

    wordle._enable_ansi()
    solver = FreeSolver(args.seed) if args.mode == "free" else StrictSolver(args.seed)

    if args.watch:
        print(f"\n{args.mode} mode, hidden word: {args.watch.upper()}")
        r = solver.play(args.watch.lower(), verbose=True)
        extra = f", {r['rejections']:,} rejected tries" if args.mode == "strict" else ""
        print(f"Solved in {r['guesses']} guesses{extra}.\n")
        return

    answers = list(wordle.ANSWERS)
    if args.games:
        answers = random.Random(args.seed).sample(answers, args.games)
    os.makedirs(args.out, exist_ok=True)
    results = []
    t0 = time.time()
    for i, a in enumerate(answers, 1):
        results.append(solver.play(a))
        if i % 50 == 0 or i == len(answers):
            mean = sum(r["guesses"] for r in results) / len(results)
            print(f"  {i}/{len(answers)} games, mean {mean:.3f} guesses, "
                  f"{time.time() - t0:.0f}s", flush=True)
    s = summarize(results, args.mode, time.time() - t0)
    base = os.path.join(args.out, f"{args.mode}")
    with open(base + "_summary.json", "w") as f:
        json.dump(s, f, indent=2)
    with open(base + "_games.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    chart(s, base + "_histogram.png")
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
