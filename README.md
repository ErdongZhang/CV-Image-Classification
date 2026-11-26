# Camera-Trap Species Identification: How Much Can Be Automated?

A conservation team receives thousands of camera-trap photos and has experts identify the species in each one by hand. This case study works out how much of that work a model can take over safely: **how many photos must be labelled to train it, how many incoming photos it can label on its own at a guaranteed accuracy, and which model to deploy**. It runs end to end, from a data audit to a deployable routing script, on the Kaggle [10 Monkey Species](https://www.kaggle.com/datasets/slothkong/10-monkey-species) dataset (1,369 photos, 10 primate species).

## Results at a glance

| Question | Answer |
|---|---|
| Can the official benchmark be trusted? | **No: 21.7% of its test photos (59 / 272) also appear in its training set.** All results here use a de-duplicated split. |
| How many photos must be labelled? | **10–20 per species** reach 98–99% accuracy. With a tiny budget (1–5 per species) a frozen DINOv2 backbone is far ahead: 92% vs. 82% and 71% at 2 photos per species. |
| How much can be automated? | **About 98% of incoming photos at a guaranteed 95% accuracy** with only 10 labels per species; essentially all of them at a guaranteed 98% with the full training set. Expert time in the example scenario drops from ~83 to ~2–4 hours a month. |
| What does an accuracy promise cost? | An expert-reviewed pilot of **59 / 149 / 299 production photos** to certify 95% / 98% / 99% (95% confidence). Thresholds tuned on the validation split missed a 98% target in 24–30% of trials. |
| What does adding a species cost? | **About 10 labelled photos of the new species (20 if it has a look-alike)**, trained with class weights; existing species are unaffected. Until it is labelled, the system files 42% of its photos under a look-alike's name automatically: confidence routing cannot catch a species it has never seen. |
| Which model to deploy? | Accuracy does not separate the candidates with full data (99–100%). **On a CPU-only field device: EfficientNet-B0** (about 4× faster, 5–7× smaller). **On a server: DINOv2** (best-calibrated confidence, retrains in seconds). |

![Learning curve](reports/figures/03_learning_curve.png)

## Recommendation

1. **Label 10–20 varied photos per species** (more varied matters: at 1–2 per species, an unlucky draw costs up to 19 points of accuracy).
2. **Deploy with routing, not as a black box:** the model labels a photo only when its confidence clears a threshold; everything else goes to an expert. The deployed policy (`reports/routing_policy.json`) uses DINOv2 trained on all labels with a threshold that certifies 98% accuracy on a 213-photo pilot.
3. **Calibrate that threshold on expert-reviewed photos from the cameras it will run on,** sized for the promise (149 photos for 98%), and recalibrate when cameras move to a new site.
4. **Monitor after launch:** spot-check 1–2% of auto-labelled photos, track the share sent to review, and feed every expert decision back as a new label (the DINOv2 head retrains in seconds).
5. **When a new species has to be recognised,** label about 10 photos of it (20 if it resembles a known species), retrain with class weights and recalibrate the threshold. Until then, spot-check more and watch for unusual counts of its look-alikes.
6. **Choose the model by where it runs:** EfficientNet-B0 on a CPU-only device, DINOv2 on a server. Before relying on DINOv2 at new sites, validate it on a held-out site (its Grad-CAM maps are inconclusive, see below).

![Coverage vs. accuracy](reports/figures/04_coverage_accuracy.png)

## How the analysis was done

The five notebooks read saved results; they do not train anything.

| Notebook | Question | Main method |
|---|---|---|
| [01 · Data audit](notebooks/01_data_audit.ipynb) | Can we trust the data and the scores? | perceptual hashing, threshold chosen by inspecting images, leakage by species |
| [02 · Model selection](notebooks/02_model_selection.ipynb) | Which model should be deployed? | 5 seeds per model, paired McNemar tests, dedicated CPU/GPU latency benchmark, calibration error |
| [03 · Label efficiency](notebooks/03_label_efficiency.ipynb) | How many photos must be labelled? | learning curve at 1–50 labels per species × 5 random draws, budget per accuracy target, learning-rate sensitivity check |
| [04 · Automating species identification with an accuracy guarantee](notebooks/04_human_in_the_loop.ipynb) | How much can be automated, at a guaranteed accuracy? | coverage–accuracy curves, three threshold-calibration strategies cross-checked on unseen photos, Clopper-Pearson pilot sizing, workload model, error analysis, Grad-CAM |
| [05 · Adding a new species](notebooks/05_new_species.ipynb) | How many labels does a new species need, and what happens before it is labelled? | each species in turn held out as "new", 0–50 labels × 5 draws, standard vs. class-weighted training, open-set test of confidence routing |

### Data audit and evaluation protocol

Every photo gets a 64-bit perceptual hash. Pairs within Hamming distance 12 and of the same species turned out, on inspection, to be the same photo re-cropped or re-watermarked; distance 14 was mostly different photos, and the two close pairs with different species were hash collisions.

![Leakage by species](reports/figures/01_leakage_by_species.png)

| Split | Photos | Used for |
|---|---:|---|
| Training | 884 | training |
| Validation | 148 | choosing the best epoch (full-data runs) and learning rate; one of the threshold strategies compared |
| Test, full | 272 | final evaluation only; the official Kaggle validation folder, unchanged |
| Test, clean | 213 | the test photos without a copy in the training data; the headline metric |
| Removed | 65 | training photos that copy a test photo |

Train and validation are split by duplicate group, so copies of one photo never sit on both sides. The label file shipped with the dataset is also wrong: its "Train Images" column counts training plus validation photos.

### Candidate models

Each candidate stands for one business trade-off; ImageNet-era models such as AlexNet or VGG were not considered.

| Model | Trade-off | Training | Parameters |
|---|---|---|---:|
| EfficientNet-B0 | deployment cost (edge device) | fine-tune, early stages frozen (98% of weights trained) | 4.0M |
| ConvNeXt-Tiny | accuracy ceiling | fine-tune, early stages frozen (96% of weights trained) | 27.8M |
| DINOv2 ViT-S/14 | labelling cost | self-supervised backbone frozen, linear head on cached features | 21.6M (3,850 trained) |

![Deployment cost](reports/figures/02_deployment_cost.png)

### Experimental design choices

- **Several seeds, not one run.** Every configuration runs with 5 seeds; results are reported as mean ± standard deviation, and model pairs are compared with McNemar's paired test.
- **Learning curve that a small team could reproduce.** Each seed labels a *different* random subset (so the spread includes which photos were labelled), tiny subsets still get at least 300 optimiser steps, and the *last* epoch is kept: a team with 10 labels per species would not have a large validation set to pick epochs on.
- **Robustness before conclusions.** Where two models were within 1–2 points, both were rerun at ×1/3 and ×3 their default learning rate, with the decision rule fixed in advance. The small-budget ranking held; at 10 per species the two leaders are tied.
- **Thresholds judged on photos they were not chosen on.** The clean test set is split in half 20 times per seed: one half calibrates, the other half checks.

### Limitations

- The photos are curated stock images of ten visually distinct species, not raw camera-trap frames (night infrared, motion blur, partial animals). Expect the learning curve to shift right and coverage to drop until the system is calibrated on real camera data; the shape of the trade-offs and the model ranking are the transferable result.
- Perceptual hashing finds re-crops and re-watermarks, not different shots of the same animal seconds apart; some leakage may remain.
- DINOv2 was pretrained on 142M web images, some possibly including these stock photos, which would flatter its few-shot accuracy.
- Latency was measured on a single development machine; a real edge device needs its own benchmark, ideally after export and quantisation.
- Grad-CAM shows the CNNs attending to the animal's diagnostic features; for DINOv2 the maps are distorted by known background artefact tokens, so they neither confirm nor rule out background reliance.
- Workload figures rest on stated assumptions (10,000 photos a month, 30 seconds per expert label, 2% spot checks).

## Reproducing the results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e .
```

Download the dataset into `data/` (`data/training/`, `data/validation/`, `data/monkey_labels.txt`), then:

```bash
python scripts/prepare_data.py          # resize once, hash, write data/processed/manifest.csv
python scripts/check_duplicates.py      # leakage report -> reports/duplicates.csv
python scripts/run_experiments.py       # 180 training runs: comparison, learning curve,
                                        # learning-rate check; resumable
python scripts/new_species.py           # 700 linear-head trainings for notebook 05
jupyter nbconvert --execute --inplace notebooks/*.ipynb   # analyses; 04 writes reports/routing_policy.json
python scripts/predict.py path/to/new/photos/ --output predictions.csv
pytest                                  # 62 tests on a synthetic dataset
```

`predict.py` writes one row per photo: species, confidence, runner-up species and the routing decision (`auto` or `review`).

Runs are deterministic for a given seed and hardware (seeded generators, deterministic cuDNN, fixed number of data-loading workers). Each run directory `runs/<name>/seed<k>/` holds the resolved config, the species list in model-output order, per-epoch history, metrics (accuracy with bootstrap 95% CI, macro F1, calibration error, latency, size) and the softmax probabilities of every validation and test photo.

Single experiments can be run directly:

```bash
python scripts/train.py --config configs/convnext_tiny.yaml --seeds 0 1 2
python scripts/train.py --config configs/dinov2_vits14.yaml --name lc_dinov2_k5 \
    --set data.train_per_class=5 data.resample_per_seed=true train.min_steps=300 train.select_best=false
```

## Project structure

```
src/monkeyclf/
  config.py      experiment configuration (YAML + key=value overrides)
  data.py        resizing, perceptual hashes, de-duplication, splits, subsampling, data loaders
  models.py      candidate models, fine-tuning strategies, Grad-CAM target layers
  engine.py      training (fine-tuning and cached-feature linear probe), evaluation, run artifacts
  metrics.py     bootstrap CI, McNemar test, calibration error, coverage/accuracy, Clopper-Pearson thresholds
  inference.py   preprocessing and routing for new photos
  results.py     loading saved runs for analysis
  plots.py       shared chart style
  seed.py        reproducibility
scripts/         prepare_data.py, check_duplicates.py, train.py, run_experiments.py, new_species.py, predict.py
configs/         one YAML per candidate model
notebooks/       01-05 analyses
reports/         figures, duplicate pairs, deployed routing policy
tests/           pytest suite on a synthetic dataset
```
