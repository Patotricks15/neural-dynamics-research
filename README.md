# Neural Networks as Dynamical Systems

An independent, exploratory research pilot using public data. Results are specific to the setup below and are not general conclusions.

## Research question

How do Euler and Heun discretizations of a shared learned field compare under input perturbations?

## Method

Train shared-field residual models for 12 epochs on UCI HAR: Euler with 4 or 8 steps, and Heun with 4 steps. Participants are disjoint across training (16), validation (5), and the official test split (9). Fit standardization on training data only and apply the same Gaussian noise realizations to standardized test features across conditions.

**Public data:** [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Consult the original licenses before reuse.

## Results

Clean test accuracy is **94.91%** for Euler-4, **94.77%** for Euler-8 and **94.84%** for Heun-4. At noise standard deviation 0.4, their accuracies are **92.94%**, **92.98%** and **93.21%**.

![Study results](results/07-neural-dynamics/figure.png)

[Full numerical results](results/07-neural-dynamics/summary.json)

## Limitations

Only one training seed was used. Equal epochs, initialization or field-evaluation counts do not guarantee equal optimization or wall-clock cost. Windows belonging to the same person are dependent; no confidence intervals were estimated.

## Reproduce

Use Python 3.12 and a CPU environment. Data files and model weights are not included. The downloader validates SHA-256 checksums; if an upstream file changes, it fails rather than silently accepting different data.

```bash
python -m pip install -r requirements.txt
python download_data.py
python -m unittest -v
```

Re-run into a new output directory; existing results are never overwritten:

```bash
python study.py --output reproductions
```

Default seed: 2026; 12 training epochs, 3 CPU threads. The JSON file records the measured conditions. Minor numerical differences across hardware or dependency versions are possible.

## Reference

[Chen et al., Neural Ordinary Differential Equations](https://arxiv.org/abs/1806.07366), 2018.
