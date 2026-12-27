# When Do Deep Classifiers Learn Centroidal Voronoi Tessellations?

- `code/`: all experiments, with logs in `code/runs/`, `code/runs_gd.json`, `code/runs_ufm.json` and `code/runs_verify.json`.
- `paper/`: created by `tables.py` and `figs.py`, which write to `paper/tables/` and `paper/Figures/`. The LaTeX source is not included.

## Reproduce

Needs Python 3 with PyTorch, scikit-learn, SciPy, matplotlib and Pillow. The original runs used two CPU cores.

```
pip install -r requirements.txt
mkdir data
git clone --depth 1 https://github.com/zalandoresearch/fashion-mnist data/fm
git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images data/c10
cd code
python verify.py                                   # identities and bounds at random parameters
python ufm.py                                      # unconstrained-features model
python gd.py                                       # full-batch gradient descent
for j in j0 j1 j2 j3 j4; do python train.py $j 40; done   # 61 runs; existing logs are skipped
python tables.py && python figs.py                 # writes ../paper/tables and ../paper/Figures
```

Delete `code/runs/*.json` first to retrain from scratch.
`j0` and `j1` are the main grid; `j2` to `j4` are the mobility intervention.
A head name such as `Vor@100t0.1` means prototype learning rate x100 and feature-map learning rate x0.1.
