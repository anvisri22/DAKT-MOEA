# DAKT-MOEA

Benchmark and results for the paper

> A. Srivastava, S. Agarwal, K. P. Singh. **Drift-Aware Knowledge Transfer for Streaming Data-Driven Dynamic Multiobjective Optimization.** EMO 2027, LNCS, Springer.

The optimizer receives a stream of evaluated solutions (x, f(x)) one at a time,
and the underlying problem changes at times that are not announced. This
repository currently contains the streaming benchmark used in the paper, the
performance indicators, and the per-run results of all compared algorithms,
from which the comparison tables of the paper can be recomputed.

The implementation of DAKT-MOEA and of the compared algorithms will be added
later. Until then it is available from the authors on request.

## Contents

| File | |
|---|---|
| `problems.py` | FDA1, DF1, DF2, DF3 with a time parameter tau, and their true Pareto fronts |
| `stream.py` | stream generator with none, sudden, recurrent, incremental and noisy drift |
| `make_instances.py` | writes streams to CSV, with the seeds used in the paper |
| `instances/` | the streams of run 100 for all 20 scenarios |
| `metrics.py` | IGD, hypervolume ratio and drift-detection scores |
| `results/main_comparison.csv.gz` | IGD and HV at every decision, 6 algorithms, 20 scenarios, 20 runs |
| `results/detections.csv.gz` | detected change points of the three methods with a drift detector |
| `evaluate.py` | recomputes Tables 1-3 of the paper from the result files |

## Requirements

Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

## Benchmark

Each stream has 30 environments of 150 points (4,500 points), 10 decision
variables and two objectives. Inputs are drawn by Latin hypercube sampling
within each environment and shuffled. The drift types are

- **none**: one concept for the whole stream
- **sudden**: a new random concept in every environment
- **recurrent**: three concepts revisited in a cycle
- **incremental**: tau moves linearly to its new value over the first half of each environment
- **noisy**: sudden drift with Gaussian noise (5% of each objective's standard deviation) on the observed objectives

To write all streams used in the paper (runs 100-119, 400 files):

```bash
python make_instances.py --runs 20 --out streams
```

Columns: `x1..x10`, observed objectives `f1, f2`, noise-free objectives
`f1_true, f2_true`, `tau` and the true environment index `env`. An optimizer
should only use `x` and `f`; the remaining columns, the `*_cps.csv` files and
`Problem.pareto_front(tau)` are for evaluation.

The streams can also be generated directly:

```python
from problems import make_problem
from stream import generate_stream

pb = make_problem("DF3")
st = generate_stream(pb, "recurrent", seed=0)
X, Y, cps = st["X"], st["Y"], st["cps"]
pf = pb.pareto_front(st["tau"][-1])
```

## Results

```bash
python evaluate.py               # MIGD with +/=/- and average ranks, detection scores
python evaluate.py --metric HV   # MHV
```

Algorithms in the result files: DAKT-MOEA, MO-DASE, RBF-NSGA-II, ST-MOEA,
DST-MOEA (ST-MOEA with the drift detector of DAKT-MOEA) and ST-MOEA* (ST-MOEA
given the true change points). Decisions are made every 50 points; IGD and HV
are computed on the noise-free objectives against 500 points of the true front.

## Citation

```bibtex
@inproceedings{srivastava2027dakt,
  author    = {Srivastava, Anvita and Agarwal, Sonali and Singh, Krishna Pratap},
  title     = {Drift-Aware Knowledge Transfer for Streaming Data-Driven Dynamic Multiobjective Optimization},
  booktitle = {Evolutionary Multi-Criterion Optimization (EMO 2027)},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027}
}
```

## License

MIT
