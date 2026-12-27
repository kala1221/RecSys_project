# Top-10 book recommendation

Given a reader's history, which ten unread books should we recommend? We compared graph-based methods, nearest neighbors and learned item similarities on **1,764,607 interactions** between **35,736 readers** and **38,121 books**.

The highest validation score in our experiment log came from **RP3β**, a graph walk that penalizes popular items. The [Cython implementation](Algorithms/SLIM_WARP.pyx) explores a different approach. It learns which books to rank above others by sampling pairs.

## Try it on six books

The [demo](demo.py) trains the Cython model on six synthetic readers, scores the catalogue for a new reader and removes books they already know. It runs locally without course files, Jupyter or a GPU.

Use a Python environment with a C compiler and Python development headers. We tested the following commands with Python 3.12.

```sh
python -m pip install -r requirements-demo.txt
python demo.py
python -m unittest discover -s tests -v
```

The first run compiles the extension. A reader who has read *Orbits* might get *Moonrise* and *Starlight*. The order can vary because the sampler uses the C runtime's random number generator.

## What the model learns

For each observed reader–book pair, the model draws an unread book and scores both books by summing weights over the reader's history. If the observed book leads by less than the target margin, the update raises its score and lowers the other score.

The file name refers to WARP. This experiment uses **one sampled negative and a fixed rank weight of one**. It includes the observed book in the training profile. At prediction time we exclude every previously seen book. The input is sparse, but the dense item matrix alone takes about **10.8 GiB** at full catalogue size with 64-bit floats.

## Validation results

Mean average precision at 10 rewards relevant books appearing near the top of the list. Higher is better.

| Selected model | Validation MAP@10 |
| --- | ---: |
| RP3β | **0.0551** |
| P3α | 0.0538 |
| Hybrid item k-nearest neighbors | 0.0519 |
| [Pairwise margin model](Algorithms/SLIM_WARP_Cython_Optimized.ipynb) | 0.0461 |
| [SLIM with elastic net](Algorithms/SLIM_EN_Cython_optimized.ipynb) · custom update | 0.0424 |
| [SLIM with metadata similarity](Algorithms/SLIM_EN_Cython_optimized_with_similarity_from_ICM_included_in_loss.ipynb) | 0.0423 |

These are historical validation scores from the [Optuna log](Algorithms/logs%20of%20best%20hyperparameters%20found%20by%20Optuna.txt). The log does not establish a common split for every run. The two elastic-net variants also differ in how they update the weight matrix, so their small gap cannot isolate the effect of metadata.

## Original experiments

- [Data analysis](Analysis%20of%20data/RecSys_analisi_dati.ipynb) covers activity, popularity and the 94,331 item features. The median reader has 30 interactions, while the most active has 5,895.
- [Training notebook](General/Training_workflow.ipynb) records tuning and early stopping. Its training loop draws an 80/20 split of interactions. The later test cell uses a separate pair of matrices whose construction is missing, so we report only validation scores here.

The original notebooks depend on the course framework, previously initialized matrices and three external files, `data_train.csv`, `data_ICM_metadata.csv` and `data_target_users_test.csv`. The standalone demo exercises the training and ranking steps on synthetic data.

**Team** · [Kalana Kalpitha Kalupahana](https://github.com/kala1221) and Andrea Fondacaro, Recommender Systems, Politecnico di Milano, 2024–25.
