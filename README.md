---
license: mit
library_name: pytorch
tags:
  - sudoku
  - reasoning
  - recurrent-neural-network
  - graph-neural-network
  - tiny-model
  - cpu
model-index:
  - name: Nanoku-54K
    results:
      - task:
          type: constraint-satisfaction
          name: Sudoku solving (network only, no search)
        dataset:
          name: Minimal 17-clue Sudoku (held out)
          type: tdoku-17-clue
        metrics:
          - type: accuracy
            value: 85.8
            name: Puzzles fully solved
      - task:
          type: constraint-satisfaction
          name: Sudoku solving (network only, no search)
        dataset:
          name: Magictour top1465
          type: tdoku-top1465
        metrics:
          - type: accuracy
            value: 29.6
            name: Puzzles fully solved
---

<div align="center">

# Nanoku-54K

**A 54,000-parameter model that solves Sudoku by thinking.**

by **UnikAI Lab**

<video src="https://huggingface.co/UnikAILab/nanoku-54k/resolve/main/assets/nanoku_launch.mp4" controls autoplay loop muted playsinline width="420"></video>

[🤗 Hugging Face](https://huggingface.co/UnikAILab/nanoku-54k) · [GitHub](https://github.com/tgakathunderr/nanoku-54k)

</div>

---

## At a glance

| | |
|:--|:--|
| **Parameters** | 53,905 |
| **Training** | 32 minutes · 2 CPU cores · no GPU |
| **Training data** | 220k hard Sudoku puzzles, randomly re-shuffled by Sudoku's symmetries |
| **Network alone, unseen 17-clue puzzles** | **85.8% fully solved** |
| **With guided search** | **100% correct** on every test puzzle |
| **Weights** | `nanoku-54k.pt` · 227 KB |

---

## Quick start

```bash
# from Hugging Face
git clone https://huggingface.co/UnikAILab/nanoku-54k
# or from GitHub
git clone https://github.com/tgakathunderr/nanoku-54k
cd nanoku-54k
pip install numpy numba torch
python solve.py "4...3.......6..8..........1....5..9..8....6...7.2........1.27..5.3....4.9........"
```

```
network alone: 57/81 cells right
guided search guesses: 49   classic search guesses: 124
4 6 8 9 3 1 5 2 7
...
```

---

## How it thinks

Nanoku doesn't see a Sudoku as 81 cells. It sees **729 facts**: *"this cell holds this digit"*.

Each fact keeps a small 48-number memory. On every reasoning step, each fact listens to:

- the other 8 digits in its own **cell**
- the same digit in the rest of its **row**, **column** and **box**

These are exactly Sudoku's four rules, so the rules are built into the architecture instead of being learned from scratch. A GRU updates every memory, and each step outputs a confidence for every digit.

**It thinks longer than it was trained to.** Nanoku was trained to reason for 16 steps. Given more steps at test time, it keeps improving:

| Reasoning steps | 16 | 32 | 48 | 64 |
|:--|--:|--:|--:|--:|
| 17-clue puzzles solved | 59.6% | 78.6% | 83.4% | **85.8%** |

**Search for the hardest ones.** When Nanoku isn't sure, its confidences steer an exact depth-first search: most-confident cells and digits are tried first, and every answer is checked against the rules.

---

## Results

64 reasoning steps · first 500 puzzles of each set · none seen in training

| Test set | Network alone solved | Search guesses (classic → Nanoku-guided) |
|:--|--:|--:|
| Minimal 17-clue | **85.8%** | 5.9 → **3.2** (−46%) |
| Magictour top1465 | 29.6% | 91.5 → **37.0** (−60%) |
| Forum hardest 1106 | 0% | 318.1 → 333.8 (+5%) |
| Forum hardest 11+ | 0% | 176.5 → 176.4 (0%) |

![Benchmark](assets/benchmark.png)

---

## Limitations

- The forum's "hardest ever" Sudokus still beat the network on its own, and guidance doesn't reduce search there yet.
- On a CPU the network takes ~70 ms per puzzle, so a classic solver is faster in wall-clock time. The gain is in fewer guesses.
- Nanoku receives the candidates left after basic constraint propagation, so it is neuro-symbolic. Its numbers aren't directly comparable to clues-only models such as [RRN](https://arxiv.org/abs/1711.08028) or [TRM](https://arxiv.org/abs/2510.04871).

---

## Files

| File | |
|:--|:--|
| `nanoku-54k.pt` | Trained weights (`CandidateRRN(48)` state dict) |
| `model.py` | Architecture |
| `sudoku_core.py` | Constraint propagation, exact solver, symmetry augmentation |
| `solve.py` | Solve any puzzle |
| `train.py` | Retrain from scratch on the [tdoku](https://github.com/t-dillon/tdoku) puzzle collections |
| `benchmark_results.csv` | Full benchmark numbers |

---

## Citation

```bibtex
@misc{nanoku54k2026,
  title  = {Nanoku-54K: a 54K-parameter recurrent reasoning network for Sudoku},
  author = {UnikAI Lab},
  year   = {2026},
  url    = {https://huggingface.co/UnikAILab/nanoku-54k}
}
```

<div align="center"><sub>MIT License · UnikAI Lab</sub></div>
