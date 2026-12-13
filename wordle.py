"""
Local Wordle clone.

Two layers:
  1. ENGINE  - score(), Wordle class. No printing, no UI, fast.
               This is what the solver and the neural network will use.
  2. CLI     - a playable terminal game built on the engine.

Modes:
  strict  - real Wordle rules: guesses must be real words (from words/allowed.txt).
            Rejected guesses do NOT use up a turn, but they are logged
            (this is the "learning by rejection" signal for the network).
  free    - any 5 letters are accepted (for the pure-logic solver).

Run:  python wordle.py            play (strict, 6 guesses)
      python wordle.py --free     allow any 5-letter string
      python wordle.py --bench    speed test of the engine
"""

import argparse
import os
import random
import time

WORD_LEN = 5
HERE = os.path.dirname(os.path.abspath(__file__))

# Tile values
GREY, YELLOW, GREEN = 0, 1, 2
ALL_GREEN = 242  # pattern code for 22222 in base 3 (= 3**5 - 1)


# ----------------------------------------------------------------------------
# Word lists
# ----------------------------------------------------------------------------

def load_words(name):
    path = os.path.join(HERE, "words", name)
    with open(path) as f:
        return [w.strip().lower() for w in f if len(w.strip()) == WORD_LEN]


ANSWERS = load_words("answers.txt")        # 2,309 possible hidden words
ALLOWED = frozenset(load_words("allowed.txt"))  # 14,855 accepted guesses


# ----------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------

def score(guess, answer):
    """
    Return the colour pattern as one integer 0..242 (base 3, first letter
    is the most significant digit). 0=grey, 1=yellow, 2=green.

    Handles repeated letters the way real Wordle does: greens are assigned
    first, then yellows only while unused copies of that letter remain.
    An integer is used (not a list) because the solver will compare and
    count millions of patterns, and ints are cheap to hash and store.
    """
    tiles = [GREY] * WORD_LEN
    leftover = {}
    for i in range(WORD_LEN):
        if guess[i] == answer[i]:
            tiles[i] = GREEN
        else:
            leftover[answer[i]] = leftover.get(answer[i], 0) + 1
    for i in range(WORD_LEN):
        if tiles[i] != GREEN:
            c = guess[i]
            if leftover.get(c, 0) > 0:
                tiles[i] = YELLOW
                leftover[c] -= 1
    code = 0
    for t in tiles:
        code = code * 3 + t
    return code


def decode(code):
    """Pattern integer -> list of 5 tile values, e.g. 0 -> [0,0,0,0,0]."""
    tiles = []
    for _ in range(WORD_LEN):
        tiles.append(code % 3)
        code //= 3
    return tiles[::-1]


def pattern_str(code):
    """Pattern integer -> compact text, e.g. 'GY--G'."""
    return "".join("-YG"[t] for t in decode(code))


class Result:
    __slots__ = ("guess", "accepted", "pattern", "solved", "turn")

    def __init__(self, guess, accepted, pattern=None, solved=False, turn=0):
        self.guess = guess
        self.accepted = accepted    # False = rejected (not a word), no turn used
        self.pattern = pattern      # int 0..242, or None if rejected
        self.solved = solved
        self.turn = turn            # turns used so far

    def __repr__(self):
        if not self.accepted:
            return f"<{self.guess}: rejected>"
        return f"<{self.guess}: {pattern_str(self.pattern)} turn {self.turn}>"


class Wordle:
    """
    One game.

    answer       hidden word (random official answer if None)
    strict       True  -> only real words accepted (real Wordle rules)
                 False -> any 5 lowercase letters accepted
    max_guesses  6 like real Wordle, or None for unlimited (useful when
                 measuring how many guesses a solver actually needs)
    """

    def __init__(self, answer=None, strict=True, max_guesses=6, rng=None):
        rng = rng or random
        self.answer = (answer or rng.choice(ANSWERS)).lower()
        self.strict = strict
        self.max_guesses = max_guesses
        self.history = []      # accepted guesses: list of (word, pattern)
        self.rejected = []     # rejected guesses, in order
        self.solved = False

    @property
    def turns(self):
        return len(self.history)

    @property
    def over(self):
        return self.solved or (self.max_guesses is not None
                               and self.turns >= self.max_guesses)

    def is_valid(self, word):
        if len(word) != WORD_LEN or not word.isalpha() or not word.isascii():
            return False
        return (word in ALLOWED) if self.strict else True

    def guess(self, word):
        if self.over:
            raise RuntimeError("game is over")
        word = word.lower()
        if not self.is_valid(word):
            self.rejected.append(word)
            return Result(word, False, turn=self.turns)
        p = score(word, self.answer)
        self.history.append((word, p))
        self.solved = (p == ALL_GREEN)
        return Result(word, True, p, self.solved, self.turns)


# ----------------------------------------------------------------------------
# Terminal game
# ----------------------------------------------------------------------------

def _enable_ansi():
    # Makes colours work in the Windows terminal; harmless elsewhere.
    if os.name == "nt":
        os.system("")


BG = {GREEN: "\033[42;30m", YELLOW: "\033[43;30m", GREY: "\033[100;37m"}
RESET = "\033[0m"


def coloured(word, code):
    return "".join(f"{BG[t]} {c.upper()} {RESET}"
                   for c, t in zip(word, decode(code)))


def keyboard(history):
    best = {}
    for word, code in history:
        for c, t in zip(word, decode(code)):
            best[c] = max(best.get(c, -1), t)
    rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
    out = []
    for i, row in enumerate(rows):
        keys = []
        for c in row:
            if c in best:
                keys.append(f"{BG[best[c]]}{c.upper()}{RESET}")
            else:
                keys.append(c.upper())
        out.append(" " * i + " ".join(keys))
    return "\n".join(out)


def play(args):
    _enable_ansi()
    rng = random.Random(args.seed)
    game = Wordle(answer=args.answer, strict=not args.free,
                  max_guesses=None if args.unlimited else 6, rng=rng)
    limit = "unlimited" if game.max_guesses is None else game.max_guesses
    mode = "free (any 5 letters)" if args.free else "strict (real words only)"
    print(f"\nWORDLE  -  mode: {mode}, guesses: {limit}.  Ctrl+C to quit.\n")
    while not game.over:
        try:
            word = input(f"Guess {game.turns + 1}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\nThe word was {game.answer.upper()}.")
            return
        r = game.guess(word)
        if not r.accepted:
            print("  Not in word list (no turn used).")
            continue
        print()
        for w, c in game.history:
            print("  " + coloured(w, c))
        print("\n" + keyboard(game.history) + "\n")
    if game.solved:
        print(f"Solved in {game.turns}!  ({len(game.rejected)} rejected guesses)")
    else:
        print(f"Out of guesses. The word was {game.answer.upper()}.")


def bench():
    words = list(ALLOWED)
    pairs = [(random.choice(words), random.choice(ANSWERS)) for _ in range(200_000)]
    t = time.perf_counter()
    for g, a in pairs:
        score(g, a)
    dt = time.perf_counter() - t
    print(f"score(): {len(pairs) / dt:,.0f} patterns/second")

    t = time.perf_counter()
    n = 0
    for a in ANSWERS:
        g = Wordle(a, strict=True, max_guesses=None)
        g.guess("xxxxx")       # rejected
        g.guess("crane")
        if not g.over:
            g.guess(a)
        n += 1
    dt = time.perf_counter() - t
    print(f"Wordle games: {n / dt:,.0f} games/second (3 guesses each)")


def self_test():
    # Repeated-letter cases, worked out by hand from real Wordle rules.
    cases = [
        ("speed", "abide", "--Y-Y"),  # answer has one E -> only first E is yellow
        ("speed", "erase", "Y-YY-"),  # answer has two Es -> both yellow
        ("geese", "those", "---GG"),  # green E uses up the answer's only E
        ("allay", "loyal", "-YYGY"),  # green A uses up the answer's only A
        ("crane", "crane", "GGGGG"),
        ("zzzzz", "crane", "-----"),
    ]
    for g, a, want in cases:
        got = pattern_str(score(g, a))
        assert got == want, (g, a, got, want)
    assert len(ANSWERS) == 2309 and len(ALLOWED) == 14855
    assert all(a in ALLOWED for a in ANSWERS)
    print("self-test passed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Local Wordle clone")
    ap.add_argument("--free", action="store_true", help="accept any 5-letter string")
    ap.add_argument("--unlimited", action="store_true", help="no 6-guess limit")
    ap.add_argument("--answer", help="set the hidden word (for testing)")
    ap.add_argument("--seed", type=int, help="random seed for the hidden word")
    ap.add_argument("--bench", action="store_true", help="engine speed test")
    ap.add_argument("--test", action="store_true", help="run correctness checks")
    args = ap.parse_args()
    if args.test:
        self_test()
    elif args.bench:
        bench()
    else:
        play(args)
