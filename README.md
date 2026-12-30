# Neural Networks as Dynamical Systems

An exploratory, reproducible comparison of residual-network integration schemes on
[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
The original single-seed pilot is preserved in [`results/07-neural-dynamics`](results/07-neural-dynamics).

## Question and design

Does a Heun discretization of a learned shared field improve classification or
Gaussian input-noise robustness compared with Euler? We train the same
32-dimensional model architecture independently using Euler-4, Euler-8, and
Heun-4. Euler-8 and Heun-4 each call the field eight times per forward pass;
Euler-4 calls it four times. Each of five training seeds (2026–2030) uses the
same initialization and minibatch-order seed across methods, 12 epochs, Adam
(learning rate 0.001), and batch size 256. The fixed-epoch models are not
selected by test performance; validation accuracies and training losses are
recorded after each epoch.

The official training subjects are split once by subject, using seed 2026, into
training and validation groups. The official test subjects remain held out.
Standardization is fitted on training windows only. We add Gaussian noise with
standard deviations 0, 0.1, 0.2, 0.4, and 0.8 in standardized feature units.
The same seeded noise array is used for every model and noise scale. Accuracy
is window-weighted; the plotted per-subject differences average over the five
seeds. Shaded 95% percentile intervals resample training seeds and test subjects
independently with replacement, preserving pairing across methods and noise
levels and weighting sampled subjects by their window counts. This is an
exploratory two-way bootstrap, not an assurance of population coverage.

## Results

Mean window accuracy across the five seeds:

| Method | Clean | Noise SD 0.4 | Noise SD 0.8 |
|---|---:|---:|---:|
| Euler-4 | 94.42% | 92.47% | 87.96% |
| Euler-8 | 94.33% | 92.39% | 87.74% |
| Heun-4 | 94.33% | 92.40% | 87.81% |

At noise SD 0.4, Heun-4 minus Euler-8 was +0.007 percentage points
(paired bootstrap 95% interval: −0.141 to +0.186). This does not establish a
meaningful advantage. The original seed 2026 reproduces all pilot accuracies.

The expanded experiment's machine-readable metadata, learning curves, paired
intervals, and per-seed results are in
[`summary.json`](results/08-multiseed/summary.json). The compressed
[`predictions.npz`](results/08-multiseed/predictions.npz) contains class indices
in `(seed, condition, noise, window)` order, the true labels, and subject IDs,
enabling independent recalculation without retraining. The class indices are
zero-based.

![Accuracy, paired differences, and per-subject results](results/08-multiseed/figure.png)

## Limitations

The study uses one small dataset, one subject split, five training seeds and
only nine test subjects. Windows from a participant are correlated, and the
bootstrap's subject and seed resampling assumptions are imperfect. There is
only one noise realization, reused across scales; noise is synthetic and may
not resemble real sensor shifts. The pilot informed this extension, so these
comparisons are exploratory rather than preregistered. Equal forward field
evaluations do not equalize training compute, wall time or optimization
difficulty. The independently trained models do not isolate discretization of
one fixed learned field; small differences are not evidence of superiority.
No architecture, hyperparameter, dataset, or out-of-distribution generality
is established, and saved predictions do not replace model checkpoints.

## Reproduce

Use Python 3.12 and the packages pinned in `requirements.txt`. The dataset and
weights are not tracked. Obtain the public dataset with `python download_data.py`
(or provide the checksum-matching `data/har.zip` locally); the downloader
verifies SHA-256. Consult the dataset's original terms before reuse.

```bash
python -m unittest -v
OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 NUMEXPR_NUM_THREADS=3 \
  python expanded_study.py --output reproductions/expanded --threads 3 --epochs 12
```

The output directory must not already exist. On shared compute, serialize
training with the host's agreed lock. The report records library versions,
dataset and source checksums, subject IDs, configuration, and training history;
CPU/library differences can still change numerical results. The legacy pilot
can be reproduced separately using `python study.py --output reproductions`.

## Reference

Chen et al., [Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366),
2018.
