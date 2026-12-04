# Monkey species identification with unknown-species screening

A set of monkey photos has to be classified by species, and without a model every photo is checked by hand. This project measures **how much of that manual review a model can take over**: the share of photos that no longer need a person to look at them, while photos of species the model does not know are still sent to review instead of being filed under a wrong name.

## Three model generations

| Generation | Model | What happens to a photo of an unknown species |
|---|---|---|
| 1 | 10-species classifier (frozen DINOv2 + linear layer) | gets one of the 10 names: a wrong record |
| 2 | gate (known / unknown) + the 10-species classifier | the gate sends it to manual review |
| 3 | gate + an 11-class classifier (10 species + unknown) | the gate or the classifier sends it to review |

## Key results

**Data.** 21.7% of the Kaggle test photos (59 of 272) had a near-identical photo in the training folder. The 65 matching training photos were removed, and near-identical photos are always kept on one side of every split (notebook 01).

**Generation 1: choosing the classifier.** Averages over 5 seeds on the 272 test photos: DINOv2 + linear layer reaches 100.0% accuracy (0 wrong), ConvNeXt-Tiny 99.3% (1.8 wrong). DINOv2 was chosen because it is at least as accurate with only a linear layer trained, and the gate and the 11-class classifier reuse the same frozen features (notebook 02).

**Generations 2 and 3: species the model has never seen.** Tested with each of the 7 new species held out in turn (35 runs):

| | Gen 2 · gate + 10 classes | Gen 3 · gate + 11 classes |
|---|---:|---:|
| Unseen-species photos sent to review | 72.0% | **77.9%** |
| Known photos sent to review | 6.1% | 6.2% |
| Known photos filed under the right species | 93.9% | 93.8% |

The gate threshold was set so that 95% of the known *validation* photos pass; on the test photos 93.9% pass, slightly below the 95% target. The second check catches 20.2% of the photos the gate misses at almost no cost. Misses concentrate on look-alike species: only 27–29% of baboon photos are caught, against 94–97% of François' langur photos.

**Business result: manual review saved and wrong records.** Share of photos nobody needs to look at, with wrong records per 1,000 photos in brackets (before the model, every photo was reviewed by hand):

| Other species in the batch | Perfect system | Gen 1 | Gen 2 | Gen 3 |
|---|---:|---:|---:|---:|
| 0% | 100% (0) | 100.0% (0) | 93.9% (0) | 93.8% (0) |
| 10% | 90% (0) | 100.0% (100) | 87.3% (28) | 86.6% (**22**) |
| 20% | 80% (0) | 100.0% (200) | 80.7% (56) | 79.5% (**44**) |
| 30% | 70% (0) | 100.0% (300) | 74.1% (84) | 72.3% (**66**) |

- **More review saved is not always better.** A perfect system files every known photo and reviews every other species. Saving more than it does means that other species were filed under wrong names: generation 1 saves 100% but names every one of them wrongly.
- **Generation 3 cuts wrong records by 78%** compared with generation 1 and still removes 72–94% of manual review. The gate brings most of this (200 → 56 wrong records per 1,000 at 20% other species); the 11-class classifier brings it to 44.
- **The second check pays for itself.** At 20% other species it sends 12.3 more photos per 1,000 to review and avoids 11.8 wrong records. A stricter gate alone, reviewing as many known photos, catches 73.0% of the unseen species, against 77.9%.
- **Every remaining wrong record is a photo of another species**; no known test photo was filed under a wrong name (notebook 04).

## Use the model

The final model is generation 3, saved in `models/screening_model.pt`. Run it on any folder of photos (the first run needs internet to download the DINOv2 weights from Hugging Face; after that they are cached):

```bash
python scripts/predict.py path/to/photos --output predictions.csv
```

`predictions.csv` has one row per photo:

| Column | Meaning |
|---|---|
| `decision` | `filed automatically` or `manual review` |
| `species` | the species name, only for filed photos |
| `reason` | why a photo goes to review: the gate, the classifier, or a file that cannot be read |
| `gate_unknown_score`, `classifier_score` | the gate's unknown score and the classifier's highest score |

The final model learns "unknown" from all 7 new species, so it cannot be tested on a species it has never seen. The results above, from the leave-one-species-out runs, are the estimate for that case.

## Notebooks

| Notebook | Content |
|---|---|
| [01 · Data](notebooks/01_data.ipynb) | train/test overlap in the Kaggle data, the splits, the 7 new species used as "unknown" photos |
| [02 · Generation 1](notebooks/02_gen1_classifier.ipynb) | DINOv2 vs ConvNeXt-Tiny for the 10 known species |
| [03 · Generations 2 and 3](notebooks/03_gen2_gen3.ipynb) | the gate, the 11-class second check, tested on species the models never saw |
| [04 · Business result](notebooks/04_business_results.ipynb) | manual review saved and wrong records when 0–30% of a batch shows other species |

## Project structure

```text
monkey_classification/
├── notebooks/            the four notebooks above, with their outputs
├── src/monkeyclf/
│   ├── data.py           photos, near-duplicate groups, data splits
│   ├── features.py       DINOv2 features, computed once and cached
│   ├── models.py         linear heads (classifiers and gate), ConvNeXt-Tiny
│   ├── screening.py      generations 2 and 3, batch scenarios
│   ├── pipeline.py       the final model: train, save, load, screen a folder
│   └── plots.py          chart style
├── scripts/
│   ├── prepare_data.py   resizes the photos and writes the manifests
│   ├── train.py          trains and saves the final model
│   └── predict.py        screens a folder of new photos
├── models/               the saved final model
├── tests/                checks of the splits, the screening logic and the pipeline
├── results/
│   ├── gen1/             generation-1 results per model and seed
│   ├── screening/        generation 2 and 3 predictions per photo, business results
│   └── figures/          charts saved by the notebooks
├── data/                 not in git
│   ├── raw/              kaggle/ and new_species/: original photos
│   └── processed/        kaggle/ and new_species/: resized photos and manifests
├── cache/features/       not in git: cached DINOv2 features
├── requirements.txt      pinned package versions
├── pyproject.toml        installs src/monkeyclf as a package
└── LICENSE               MIT, for the code
```

## Reproduce

Data, downloaded from Kaggle:

- [10 Monkey Species](https://www.kaggle.com/datasets/slothkong/10-monkey-species): `training/`, `validation/` and `monkey_labels.txt` in `data/raw/kaggle/`.
- [Monkey](https://www.kaggle.com/datasets/cyd2017/monkey) by cyd2017 (GQ_Monkey): the 7 species that are not among the 10, cleaned as described in notebook 01, one folder per species in `data/raw/new_species/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e .

python scripts/prepare_data.py
python scripts/train.py
jupyter nbconvert --execute --inplace notebooks/*.ipynb
pytest
```

## License

The code is under the [MIT License](LICENSE). The photos are not in this repository and are not covered by it: 10 Monkey Species is published under CC0, and the Monkey dataset lists no license, so its photos are used here for analysis only and are not shown or redistributed.
