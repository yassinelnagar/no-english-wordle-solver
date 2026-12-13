# No-English Wordle Solver

> **Work in progress.** This is a personal project and not the final system.
> The code runs end to end, but the design, the network and the experiments
> are still changing.

A Wordle solver that starts out knowing **no English at all**, and a small
neural network that learns English spelling only from what the game tells it
while it plays.

To the solver, the hidden word is just one of 26⁵ = 11,881,376 equally likely
five-letter strings. It never reads a dictionary. Everything it ends up
knowing about English comes from the colour feedback and from which guesses
the game accepts or rejects.

## Overview

The project is built in stages:

1. **Wordle clone** (`wordle.py`): a local, fast re-implementation of the
   game, with a terminal version you can play yourself.
2. **Pure-logic solver** (`solver.py`): a baseline with zero language
   knowledge.
   - *Free mode:* any string may be guessed. Each guess is chosen to give the
     most information (maximum expected entropy of the colour pattern), so it
     happily guesses nonsense like `PFCQK`.
   - *Strict mode:* real Wordle rules, only real words are accepted. The
     solver does not know which strings are words, so it tries possible
     answers in random order until the game accepts one. Rejections cost no
     turn but are counted.
3. **Learner** (`learner.py`): a neural network, written from scratch in
   numpy, learns to score how word-like a string looks. The player tries
   strings in that order, and the network trains after every game on what
   happened:
   - accepted guesses are positive examples
   - rejected guesses are negative examples

   The main measure of learning is how many rejected tries it needs per game.

Planned next (not implemented yet):

- compare the game-trained network with an identical network trained the
  standard way, directly on a word list
- generate new, English-looking words from the learned patterns
- classify words by origin, Latin vs non-Latin (Germanic, Norse, Greek, other
  borrowings), from spelling alone

## Features

- Exact Wordle colour rules, including repeated letters, with built-in tests
- Strict mode (real words only, rejected guesses logged) and free mode (any
  five letters)
- Vectorised scoring of many guesses against millions of candidate strings
  in numpy, checked against the reference implementation
- Entropy-based guess selection over the full 26⁵ string space
- Neural network with hand-written backpropagation and Adam: per-position
  letter weights, letter-pair features shared across positions (including
  word start and end), weight decay, and exploration noise when choosing what
  to try
- Real-vs-fake test on words the network never saw, against random strings,
  shuffled real words and pronounceable made-up words (e.g. `BLICK`)

## Requirements

- Python 3.8 or newer
- `wordle.py` needs only the standard library
- `solver.py` and `learner.py` need `numpy`; `matplotlib` is optional and
  only used for charts

```
pip install -r requirements.txt
```

## Usage

### Play the game

```
python wordle.py                  # real rules: real words only, 6 guesses
python wordle.py --free           # any 5 letters accepted
python wordle.py --unlimited      # no 6-guess limit
python wordle.py --answer crane   # choose the hidden word
python wordle.py --test           # correctness checks
python wordle.py --bench          # engine speed test
```

### Run the no-English solver

```
python solver.py --watch crane                 # watch one game, free mode
python solver.py --mode strict --watch crane   # watch one game, strict mode
python solver.py --mode free                   # all 2,309 official answers
python solver.py --mode strict
python solver.py --mode free --games 100       # quick run on a random subset
```

### Train the network by playing

```
python learner.py                 # play all 2,309 answers while learning
python learner.py --games 300     # shorter run
python learner.py --explore 0     # turn off exploration
python learner.py --test          # real-vs-fake test of the saved network
python learner.py --judge blick yacht qxzrt    # score your own words
```

Rough run times on a 2-core machine: free-mode solver about 4 minutes, strict
mode about 30 minutes, a full learner run about 40 minutes. Use `--games` for
quicker experiments.

All outputs (summaries, per-game logs, charts and trained weights) are written
to `results/`, which is not tracked in git. Note that running `learner.py`
again overwrites the previous run's files in `results/`.

### Using the engine from code

```python
from wordle import Wordle, pattern_str

g = Wordle(answer="slate", strict=True, max_guesses=None)
r = g.guess("qxzrt")   # r.accepted is False: no turn used, logged in g.rejected
r = g.guess("crane")   # r.pattern is an int 0..242
pattern_str(r.pattern) # '--G-G'
```

## How it works

**Colour patterns as numbers.** A guess's feedback is stored as one integer
from 0 to 242 (five base-3 digits: grey, yellow, green). Comparing and
counting millions of patterns is then cheap.

**Candidate set.** The solver keeps every string still consistent with all
the feedback so far. It starts from all 11,881,376 strings and filters them
after each guess. Cheap per-letter checks run first, and the exact pattern
check runs only on what survives.

**Choosing a guess (free mode).** For a pool of possible guesses (possible
answers, probes made of untested letters, and mixtures), it estimates how
evenly each guess would split the remaining candidates across the 243
patterns, and picks the one with the highest entropy. When millions of
candidates remain, the entropy is estimated from a random sample.

**Learning (learner).** Each turn the player ranks possible answers by the
network's score (plus some random exploration noise) and submits them in that
order; the game decides what is accepted. The network then trains on a
balanced mix of accepted words and rejected strings collected so far.

## Project structure

```
.
├── wordle.py          # game engine + terminal game
├── solver.py          # no-English solver (free and strict modes)
├── learner.py         # neural network that learns spelling from play
├── words/
│   ├── answers.txt    # 2,309 original Wordle answers
│   └── allowed.txt    # 14,855 accepted guesses (includes all answers)
├── requirements.txt
├── LICENSE
└── README.md
```

## Known limitations

- **Generalisation is still weak.** The network accepts many real words it
  has met and rejects many it has not, especially rarer words. An earlier
  version mostly memorised the words it had seen; a smaller network,
  letter-pair features, weight decay and exploration improved this, but it is
  not solved.
- **Biased training data.** The official answer list deliberately has almost
  no plurals, so the network sees few words ending in a consonant plus S.
  Some plurals are still judged as fake.
- **The network only affects what is tried, not what is guessed.** It reduces
  the number of rejected tries, but it does not yet choose the most
  informative guess, so the number of guesses barely changes.
- **Small and narrow data.** Only five-letter words and a few thousand
  examples: it learns five-letter spelling patterns, not English in general,
  and nothing about meaning.
- **Speed.** Strict mode and the learner spend most of their time filtering
  the full 11.9 million-string space on the first turn.
- **No fixed train/test protocol yet.** The real-vs-fake test uses every real
  word the network happened not to meet during its run, so results vary
  between runs.

## References

Methods and ideas this project builds on:

- G. Sanderson (3Blue1Brown), *Solving Wordle using information theory*,
  2022: entropy-based guess selection. The answer list also comes from the
  accompanying code repository.
- D. P. Kingma and J. Ba, *Adam: A Method for Stochastic Optimization*,
  ICLR 2015: the optimiser used to train the network.
- K. He, X. Zhang, S. Ren and J. Sun, *Delving Deep into Rectifiers*,
  ICCV 2015: the weight initialisation for the ReLU layers.
- A. Krogh and J. A. Hertz, *A Simple Weight Decay Can Improve
  Generalization*, NIPS 1991: weight decay to reduce memorisation.
- W. Kool, H. van Hoof and M. Welling, *Stochastic Beams and Where to Find
  Them: The Gumbel-Top-k Trick for Sampling Sequences Without Replacement*,
  ICML 2019: adding Gumbel noise to scores and sorting, used for exploration.
- J. S. Vitter, *Random Sampling with a Reservoir*, ACM Transactions on
  Mathematical Software, 1985: reservoir sampling for the stored rejected
  strings.
- N. Chomsky and M. Halle, *Some Controversial Questions in Phonological
  Theory*, Journal of Linguistics, 1965: the "blick" vs "bnick" idea of
  possible but non-existent English words, used in the real-vs-fake test.

## Word lists

The word lists in `words/` come from the original Wordle game by Josh Wardle
(now published by The New York Times), via two public repositories:

- answers: `possible_words.txt` from
  [3b1b/videos](https://github.com/3b1b/videos)
- accepted guesses: [tabatkins/wordle-list](https://github.com/tabatkins/wordle-list)

They were cleaned to lowercase five-letter words, and the answers were merged
into the accepted list. They are included for convenience and are **not**
covered by this project's MIT license.

## License

The code is released under the [MIT License](LICENSE).
