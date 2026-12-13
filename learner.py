"""
Stage 2: a neural network that learns English spelling by playing Wordle.

The player starts knowing NO English. It plays strict-mode Wordle (real
words only). Each turn it submits possible answers in the order its network
thinks look most like real words. The game rejects non-words (no turn used).

Training data comes only from play:
  positive  every guess the game accepted (incl. the revealed answer)
  negative  every guess the game rejected
After every game, the network trains on everything seen so far.

If it is learning English spelling, rejections per game should fall from
~3,000 (random order, stage 1) toward a handful.

Run
  python learner.py                 play all 2,309 answers while learning
  python learner.py --games 300     shorter run
  python learner.py --test          real vs fake test using saved model
  python learner.py --judge blick yacht qxzrt     score your own words

Needs numpy (matplotlib optional, for charts). No deep-learning library:
the network and its training are written out by hand below.
"""

import argparse
import json
import os
import random
import time
from collections import OrderedDict

import numpy as np

import wordle
from solver import (A, L, N_ALL, POW26, all_strings, encode, filter_candidates,
                    to_word)

OUT = "results"


# ----------------------------------------------------------------------------
# The network
# ----------------------------------------------------------------------------

class WordNet:
    """
    Input: 5 letters. Output: probability the string is a real word.

    layer 1: each (position, letter) pair has a learned vector of size H1;
             the 5 vectors are added up  (same as one-hot input x weights)
    layer 2: H1 -> H2, ReLU
    output : H2 -> 1, sigmoid
    """

    # Letter pairs, including word start (^) and end ($): ^b bl li ic ck k$.
    # The same pair has the same weights wherever it appears in the word,
    # so a pattern learned in one word carries over to others.
    BOS, EOS = A, A + 1

    def __init__(self, h1=32, h2=16, seed=0, lr=3e-3, weight_decay=1e-4):
        r = np.random.default_rng(seed)
        self.wd = weight_decay
        self.p = {
            "E": (r.standard_normal((L, A, h1)) * 0.3).astype(np.float32),
            "B": (r.standard_normal(((A + 2) ** 2, h1)) * 0.3).astype(np.float32),
            "b1": np.zeros(h1, np.float32),
            "W2": (r.standard_normal((h1, h2)) * np.sqrt(2 / h1)).astype(np.float32),
            "b2": np.zeros(h2, np.float32),
            "w3": (r.standard_normal(h2) * np.sqrt(1 / h2)).astype(np.float32),
            "b3": np.zeros(1, np.float32),
        }
        self.lr = lr
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    @classmethod
    def pairs(cls, X):
        X = X.astype(np.int64)
        n = len(X)
        ext = np.concatenate([np.full((n, 1), cls.BOS), X, np.full((n, 1), cls.EOS)], 1)
        return ext[:, :-1] * (A + 2) + ext[:, 1:]          # (n, 6) pair ids

    def _forward(self, X):
        p = self.p
        z1 = p["b1"] + sum(p["E"][i][X[:, i]] for i in range(L))
        if "B" in p:
            z1 = z1 + p["B"][self.pairs(X)].sum(1)
        a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0)
        logit = a2 @ p["w3"] + p["b3"][0]
        return logit, (z1, a1, z2, a2)

    def logit(self, X, chunk=200_000):
        X = np.asarray(X, dtype=np.uint8)
        return np.concatenate([self._forward(X[s:s + chunk])[0]
                               for s in range(0, len(X), chunk)]) if len(X) else np.zeros(0)

    def prob(self, X):
        return 1 / (1 + np.exp(-np.clip(self.logit(X), -40, 40)))

    def train_step(self, X, y):
        """One step of gradient descent (Adam) on binary cross-entropy."""
        p = self.p
        n = len(y)
        logit, (z1, a1, z2, a2) = self._forward(X)
        prob = 1 / (1 + np.exp(-np.clip(logit, -40, 40)))
        loss = float(np.mean(np.logaddexp(0, logit) - y * logit))
        d = ((prob - y) / n).astype(np.float32)          # dLoss/dlogit
        g = {"w3": a2.T @ d, "b3": np.array([d.sum()], np.float32)}
        dz2 = np.outer(d, p["w3"]) * (z2 > 0)
        g["W2"] = a1.T @ dz2
        g["b2"] = dz2.sum(0)
        dz1 = (dz2 @ p["W2"].T) * (z1 > 0)
        g["b1"] = dz1.sum(0)
        dE = np.zeros_like(p["E"])
        eye = np.eye(A, dtype=np.float32)
        for i in range(L):
            dE[i] = eye[X[:, i]].T @ dz1
        g["E"] = dE
        if "B" in p:
            dB = np.zeros_like(p["B"])
            ids = self.pairs(X)
            for j in range(ids.shape[1]):
                np.add.at(dB, ids[:, j], dz1)
            g["B"] = dB
        for k in ("E", "B", "W2", "w3"):          # weight decay: discourages memorizing
            if k in g:
                g[k] = g[k] + self.wd * p[k]
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in p:
            self.m[k] = b1 * self.m[k] + (1 - b1) * g[k]
            self.v[k] = b2 * self.v[k] + (1 - b2) * g[k] ** 2
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            p[k] -= self.lr * mh / (np.sqrt(vh) + eps)
        return loss

    def save(self, path):
        np.savez(path, **self.p)

    @classmethod
    def load(cls, path):
        net = cls()
        d = np.load(path)
        net.p = {k: d[k] for k in d.files}
        net.m = {k: np.zeros_like(v) for k, v in net.p.items()}
        net.v = {k: np.zeros_like(v) for k, v in net.p.items()}
        return net


# ----------------------------------------------------------------------------
# What the player has experienced
# ----------------------------------------------------------------------------

class Memory:
    def __init__(self, max_neg=300_000, seed=0):
        self.pos = {}                  # word code -> letters (unique accepted words)
        self.neg = np.zeros((max_neg, L), np.uint8)
        self.n_neg = 0                 # total rejections ever seen
        self.max_neg = max_neg
        self.rng = np.random.default_rng(seed)
        self._pos_arr = None

    def add_pos(self, word):
        c = int((encode(word).astype(np.int64) * POW26).sum())
        if c not in self.pos:
            self.pos[c] = encode(word)
            self._pos_arr = None

    def add_neg(self, letters_rows):
        # reservoir sampling: keeps a uniform sample of all rejections seen
        for row in letters_rows:
            if self.n_neg < self.max_neg:
                self.neg[self.n_neg] = row
            else:
                j = self.rng.integers(self.n_neg + 1)
                if j < self.max_neg:
                    self.neg[j] = row
            self.n_neg += 1

    def batch(self, size):
        if self._pos_arr is None:
            self._pos_arr = np.stack(list(self.pos.values()))
        h = size // 2
        P = self._pos_arr[self.rng.integers(len(self._pos_arr), size=h)]
        N = self.neg[self.rng.integers(min(self.n_neg, self.max_neg), size=h)]
        X = np.concatenate([P, N])
        y = np.concatenate([np.ones(h, np.float32), np.zeros(h, np.float32)])
        return X, y


# ----------------------------------------------------------------------------
# The player
# ----------------------------------------------------------------------------

class LearningPlayer:
    FIRST_POOL = 300_000        # fixed list of strings ranked on turn 1
    SCORE_AT_ONCE = 100_000     # candidates ranked per round later, when there are more

    def __init__(self, seed=0, steps_per_game=10, explore=2.0):
        self.net = WordNet(seed=seed)
        self.mem = Memory(seed=seed)
        self.rng = np.random.default_rng(seed)
        self.steps = steps_per_game
        # exploration: random noise added to the network's scores when choosing
        # what to try, so it sometimes tries strings it is unsure about.
        # Without it, it never tries patterns it already believes are wrong
        # (e.g. plurals) and so never finds out it was wrong.
        self.explore = explore
        self.cache = OrderedDict()     # (guess code, pattern) -> candidates after turn 1
        # turn 1: the player always considers the same random list of strings
        # (so once it settles on a favourite opening word, work can be reused)
        self.first_pool = np.unique(np.random.default_rng(seed + 99).integers(
            N_ALL, size=self.FIRST_POOL).astype(np.int32))

    def _filter(self, cand, letters, pattern, first_turn):
        if not first_turn:
            return filter_candidates(cand, letters, pattern)
        key = (int((letters.astype(np.int64) * POW26).sum()), int(pattern))
        if key not in self.cache:
            self.cache[key] = filter_candidates(cand, letters, pattern)
            if len(self.cache) > 60:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    def play(self, answer, verbose=False):
        allv = all_strings()
        game = wordle.Wordle(answer, strict=True, max_guesses=None)
        cand = None                     # None = all 26^5 strings
        rejections = 0
        while not game.over:
            n = N_ALL if cand is None else len(cand)
            rejected_codes = []
            accepted = None
            while accepted is None:
                # rank a batch of possible answers by how word-like they look
                if cand is None and len(rejected_codes) < len(self.first_pool) // 2:
                    codes = self.first_pool
                    if rejected_codes:
                        codes = np.setdiff1d(codes, rejected_codes)
                elif n > self.SCORE_AT_ONCE:
                    pool = self.rng.integers(n, size=self.SCORE_AT_ONCE)
                    codes = pool.astype(np.int32) if cand is None else cand[pool]
                    codes = np.unique(codes)
                    if rejected_codes:
                        codes = np.setdiff1d(codes, rejected_codes)
                else:
                    codes = cand if not rejected_codes else np.setdiff1d(cand, rejected_codes)
                scores = self.net.logit(allv[codes])
                if self.explore:
                    scores = scores + self.rng.gumbel(size=len(scores)) * self.explore
                order = np.argsort(-scores, kind="stable")
                for code in codes[order]:
                    word = to_word(allv[code])
                    r = game.guess(word)          # the game decides, not the player
                    if r.accepted:
                        accepted = (code, r)
                        break
                    rejected_codes.append(int(code))
            code, r = accepted
            rejections += len(rejected_codes)
            if rejected_codes:
                self.mem.add_neg(allv[np.array(rejected_codes)])
            self.mem.add_pos(r.guess)
            if verbose:
                print(f"  {r.guess.upper()}  {wordle.coloured(r.guess, r.pattern)}"
                      f"   ({n:,} possibilities, {len(rejected_codes):,} rejected first)")
            if not r.solved:
                base = np.arange(N_ALL, dtype=np.int32) if cand is None else cand
                cand = self._filter(base, allv[code], r.pattern, cand is None)
                if rejected_codes:
                    cand = np.setdiff1d(cand, np.array(rejected_codes, np.int32))
        return {"answer": answer, "guesses": game.turns, "rejections": rejections,
                "words": [w for w, _ in game.history]}

    def learn(self):
        if not self.mem.pos or not self.mem.n_neg:
            return None
        losses = [self.net.train_step(*self.mem.batch(256)) for _ in range(self.steps)]
        return float(np.mean(losses))


# ----------------------------------------------------------------------------
# Real vs fake test
# ----------------------------------------------------------------------------

# Made-up words that follow English spelling patterns (checked against the
# word list at run time; any that turn out to be real words are dropped).
PRONOUNCEABLE_FAKES = """
blick frunt plome drisk snorp kleet brask flurn grest slont prick trame
chund stork plist fronk glart smeep dwint brole spunt clorf thrip wambe
flane grock shend plunt trask brind sporn clest frain glome snide drope
""".split()


def auc(pos_scores, neg_scores):
    """Chance that a random real word scores higher than a random fake."""
    allv = np.concatenate([pos_scores, neg_scores])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[:len(pos_scores)].sum()
    n1, n0 = len(pos_scores), len(neg_scores)
    return float((rp - n1 * (n1 + 1) / 2) / (n1 * n0))


def real_vs_fake(net, seen_words, seed=1):
    seen_words = set(seen_words)
    rng = np.random.default_rng(seed)
    unseen = sorted(wordle.ALLOWED - set(seen_words))     # real words it never saw
    real = np.stack([encode(w) for w in unseen])
    rand = rng.integers(0, A, size=(5000, L)).astype(np.uint8)
    rand = np.array([r for r in rand if to_word(r) not in wordle.ALLOWED])
    shuf = []
    for w in rng.choice(unseen, size=min(5000, len(unseen)), replace=False):
        s = "".join(rng.permutation(list(w)))
        if s not in wordle.ALLOWED:
            shuf.append(encode(s))
    shuf = np.stack(shuf)
    pron = [w for w in PRONOUNCEABLE_FAKES if len(w) == L and w not in wordle.ALLOWED]
    pron_x = np.stack([encode(w) for w in pron])

    pr = net.prob(real)
    res = {"unseen_real_words": len(unseen)}
    for name, X in [("random strings", rand), ("shuffled real words", shuf),
                    ("pronounceable fakes", pron_x)]:
        pf = net.prob(X)
        res[name] = {"auc": round(auc(pr, pf), 3),
                     "fakes_called_real_pct": round(float((pf > 0.5).mean()) * 100, 1)}
    res["unseen_real_called_real_pct"] = round(float((pr > 0.5).mean()) * 100, 1)
    order = np.argsort(pr)
    res["real_words_it_finds_least_english"] = [unseen[i] for i in order[:15]]
    res["real_words_it_finds_most_english"] = [unseen[i] for i in order[-10:][::-1]]
    ends_s = [w for w in unseen if w.endswith("s")]
    if ends_s:
        res["unseen_real_ending_in_s_called_real_pct"] = round(
            float((net.prob(np.stack([encode(w) for w in ends_s])) > 0.5).mean()) * 100, 1)
    pp = net.prob(pron_x)
    res["pronounceable_fakes_scores"] = {w: round(float(s), 2) for w, s in zip(pron, pp)}
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def rolling(x, k):
    x = np.asarray(x, float)
    c = np.cumsum(np.insert(x, 0, 0))
    out = np.empty(len(x))
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def chart(results, baseline, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rej = [r["rejections"] for r in results]
    gs = [r["guesses"] for r in results]
    x = np.arange(1, len(rej) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(x, rej, ".", ms=2, color="#e0904a", alpha=0.35, label="each game")
    a1.plot(x, rolling(rej, 50), color="#b5541b", lw=2, label="average of last 50 games")
    if baseline:
        a1.axhline(baseline["mean_rejections"], color="#888", ls="--", lw=1,
                   label=f"no learning (stage 1): {baseline['mean_rejections']:,.0f}")
    a1.set_yscale("symlog", linthresh=1)
    a1.set_xlabel("games played")
    a1.set_ylabel("rejected guesses per game")
    a1.set_title("Rejections fall as the network learns")
    a1.legend(frameon=False, fontsize=8, markerscale=4, loc="upper right")
    k = min(100, len(gs))
    a2.plot(x[k - 1:], rolling(gs, k)[k - 1:], color="#4a7fb5", lw=2,
            label="with network (avg of last 100)")
    if baseline:
        a2.axhline(baseline["mean_guesses"], color="#888", ls="--", lw=1,
                   label=f"no learning: {baseline['mean_guesses']:.2f}")
    a2.set_xlabel("games played")
    a2.set_ylabel("guesses per game")
    a2.set_title("Guesses needed")
    a2.legend(frameon=False, fontsize=8)
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description="Neural network learns English by playing Wordle")
    ap.add_argument("--games", type=int, help="number of games (default: all 2,309)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--explore", type=float, default=2.0,
                    help="exploration noise when choosing what to try (0 = none)")
    ap.add_argument("--test", action="store_true", help="real vs fake test of the saved model")
    ap.add_argument("--judge", nargs="+", help="score your own strings with the saved model")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model_path = os.path.join(OUT, "wordnet.npz")

    if args.judge:
        net = WordNet.load(model_path)
        for w in args.judge:
            w = w.lower()
            if len(w) == L and w.isalpha():
                p = float(net.prob(encode(w)[None])[0])
                print(f"  {w.upper()}: {p * 100:5.1f}% looks like a real word")
        return
    if args.test:
        net = WordNet.load(model_path)
        seen = json.load(open(os.path.join(OUT, "learner_seen_words.json")))
        print(json.dumps(real_vs_fake(net, seen), indent=2))
        return

    answers = list(wordle.ANSWERS)
    random.Random(args.seed).shuffle(answers)
    if args.games:
        answers = answers[:args.games]
    baseline = None
    bpath = os.path.join(OUT, "strict_summary.json")
    if os.path.exists(bpath):
        baseline = json.load(open(bpath))

    player = LearningPlayer(seed=args.seed, explore=args.explore)
    all_strings()
    results = []
    t0 = time.time()
    with open(os.path.join(OUT, "learner_games.jsonl"), "w") as log:
        for i, a in enumerate(answers, 1):
            r = player.play(a)
            r["loss"] = player.learn()
            results.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if i % 50 == 0 or i == len(answers):
                last = results[-50:]
                print(f"  game {i}/{len(answers)}: last 50 games averaged "
                      f"{np.mean([x['rejections'] for x in last]):,.1f} rejections, "
                      f"{np.mean([x['guesses'] for x in last]):.2f} guesses, "
                      f"{len(player.mem.pos):,} words learned, {time.time() - t0:.0f}s",
                      flush=True)
    player.net.save(model_path)
    seen = [to_word(v) for v in player.mem.pos.values()]
    json.dump(seen, open(os.path.join(OUT, "learner_seen_words.json"), "w"))
    rej = [r["rejections"] for r in results]
    gs = [r["guesses"] for r in results]
    q = len(results) // 4 or 1
    summary = {
        "games": len(results),
        "mean_guesses": float(np.mean(gs)),
        "mean_rejections_all": float(np.mean(rej)),
        "mean_rejections_first_quarter": float(np.mean(rej[:q])),
        "mean_rejections_last_quarter": float(np.mean(rej[-q:])),
        "median_rejections_last_quarter": float(np.median(rej[-q:])),
        "mean_guesses_last_quarter": float(np.mean(gs[-q:])),
        "real_words_learned": len(seen),
        "rejected_strings_seen": int(player.mem.n_neg),
        "seconds": round(time.time() - t0, 1),
        "baseline_stage1": baseline and {k: baseline[k] for k in ("mean_guesses", "mean_rejections")},
        "real_vs_fake_test": real_vs_fake(player.net, seen),
    }
    json.dump(summary, open(os.path.join(OUT, "learner_summary.json"), "w"), indent=2)
    chart(results, baseline, os.path.join(OUT, "learning_curve.png"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
