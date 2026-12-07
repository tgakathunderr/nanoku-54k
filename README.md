---
license: mit
tags:
  - sudoku
  - reasoning
  - recurrent-relational-network
  - pytorch
library_name: pytorch
---

# Nanoku-54K

By **UnikAI Lab**.

**A 54,000-parameter neural network that thinks its way through Sudoku.**
Trained in 32 minutes on 2 CPU cores, with no GPU.

https://github.com/tgakathunderr/nanoku-54k/raw/main/assets/nanoku_launch.mp4

| | |
|---|---|
| Parameters | 53,905 |
| Training | 1,020 steps, ~32 min, 2 CPU cores |
| Training data | 220k puzzles that need real search ([tdoku](https://github.com/t-dillon/tdoku) collections), with random Sudoku symmetries |
| Unseen 17-clue puzzles solved by the network alone | **85.8%** |
| Correctness with guided search | **100%** on every test puzzle |

## How it works

1. **Constraint propagation** removes digits that are already impossible.
2. **Nanoku** keeps a tiny memory for each of the 729 possible (cell, digit) facts. On every step,
   each fact exchanges messages with the other digits in its cell and with the same digit across its
   row, column and box. These are Sudoku's own four constraints, built into the architecture.
   A GRU updates each memory, and every step outputs a probability for each digit.
3. **Guided exact search** tries Nanoku's most confident cells and digits first, and checks every answer.

It was trained to think for 16 steps, but keeps improving if you let it think longer:
59.6% of 17-clue puzzles solved at 16 steps, 78.6% at 32 and 85.8% at 64.

## Benchmark (64 reasoning steps, first 500 puzzles of each set)

![benchmark](assets/benchmark.png)

| Test set | Network alone solved | Mean search guesses, classic → Nanoku-guided |
|---|---:|---:|
| 17-clue, held out | 85.8% | 5.9 → 3.2 (−46%) |
| Magictour top1465 | 29.6% | 91.5 → 37.0 (−60%) |
| Forum hardest 1106 | 0% | 318.1 → 333.8 (+5%) |
| Forum hardest 11+ | 0% | 176.5 → 176.4 (0%) |

Full numbers are in `benchmark_results.csv`.

**Limits:** the forum's "hardest ever" Sudokus still beat it. On a CPU, the network takes about 70 ms per
puzzle, so a classic solver is faster in wall-clock time. Nanoku also receives the candidates left
after propagation, so it is a neuro-symbolic system, not directly comparable to clues-only models
such as [RRN](https://arxiv.org/abs/1711.08028) or [TRM](https://arxiv.org/abs/2510.04871).

## Use it

```bash
pip install numpy numba torch
python solve.py "4...3.......6..8..........1....5..9..8....6...7.2........1.27..5.3....4.9........"
```

Retrain from scratch with the tdoku `data.zip`:

```bash
python train.py path/to/data.zip
```

## Files

- `nanoku-54k.pt`: trained weights (PyTorch state_dict for `CandidateRRN(48)`)
- `model.py`: the architecture
- `sudoku_core.py`: propagation, exact solver, symmetry augmentation
- `train.py`, `solve.py`: training and inference scripts
- `benchmark_results.csv`, `assets/`: results, figure and launch video
