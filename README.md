# Bayesian CNNs with Bayes by Backprop

Bayesian-CNN implements Bayesian convolutional neural networks for image classification in PyTorch. Instead of learning a single value for each weight, the models learn a Gaussian posterior distribution and sample weights during forward passes. Training balances classification performance against a KL-divergence penalty that keeps the learned posterior close to its prior.

This repo is based on the implementation available at https://github.com/kumar-shridhar/PyTorch-BayesianCNN.git. This repo does not however implement the LRT (Local Reparameterization Trick) approach by Kingma et al. 2015. The training script supports Monte Carlo predictions, optional learning-rate and KL-weight warm-up and experiment tracking with MLflow. This is an experimental implementation; the repository does not include benchmark accuracy claims or pre-trained models.

## Models and datasets

Use the following combinations:

| Dataset | Input | Classes | Models |
| --- | --- | --- | --- |
| CIFAR10 | RGB, 32 × 32 | 10 | `4Conv3FC`, `ResNet20` |
| CIFAR100 | RGB, 32 × 32 | 100 | `4Conv3FC`, `ResNet20` |
| TissueMNIST | Grayscale, 128 × 128 | 8 | `AlexNet` |

`4Conv3FC` has four Bayesian convolutional layers and three Bayesian fully connected layers. `AlexNet` and `ResNet20` are Bayesian adaptations of their respective architectures.

The script splits the official CIFAR training data into 80% training and 20% validation, using a fixed split seed. TissueMNIST uses its official training and validation splits. Random horizontal flips apply only to CIFAR training images. Test images are used as model-export examples when model logging is enabled; test-set accuracy is not computed by the training script.

## Installation

Use Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run the commands below from the repository root.

```bash
git clone https://github.com/abhi34101/Bayesian-CNN.git
cd Bayesian-CNN
```

### Install the environment

```bash
uv sync
uv pip install "torch>=2.4" torchvision numpy medmnist "mlflow>=3.18" psutil nvidia-ml-py
mkdir -p data "$HOME/.medmnist"
```

Runtime dependencies are not yet declared in `pyproject.toml`, so the explicit `uv pip install` step is required. The commands below use `--no-sync` to run this installed environment without another synchronization step.

For GPU training, install a PyTorch/torchvision build compatible with your NVIDIA driver using the [PyTorch installation selector](https://pytorch.org/get-started/locally/). Confirm GPU access with:

```bash
uv run --no-sync python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The script selects CUDA automatically when available and otherwise uses CPU. It currently creates DataLoaders with 12 workers; adjust `num_workers` in the script if needed for your machine.

Datasets download automatically on first use. CIFAR files are stored under `./data`; TissueMNIST files use `~/.medmnist`. The TissueMNIST 128 × 128 archive is approximately 1.6 GB and requires additional RAM when loaded.

## Start MLflow

Start the tracking server in one terminal and leave it running:

```bash
uv run --no-sync mlflow server --host 127.0.0.1 --port 5000
```

Open <http://localhost:5000> to inspect runs. The training script currently sets its tracking URI to `http://localhost:5000`; change `mlflow.set_tracking_uri(...)` in the script to use a different server.

## Configure a run

The entry point is **`traineval_imgclassifier.py`**. It accepts a JSON configuration file plus optional CLI overrides. The `bayesiancnn` console command is a greeting stub, not the training entry point.

Use `configs/config.json` as a template, or save this complete example as `configs/my_run.json`:

```json
{
  "experiment_name": "bayesian_CNN",
  "experiment_tags": {
    "objective": "Classification"
  },
  "run_tags": {
    "model": "4Conv3FC",
    "dataset": "CIFAR10",
    "run_type": "baseline"
  },
  "params": {
    "optimizer": {
      "name": "Adam",
      "lr": 0.001
    },
    "scheduler": {
      "warmup_epochs": 10,
      "start_factor": 0.01,
      "end_factor": 1.0
    },
    "training": {
      "n_epochs": 20,
      "batch_size": 32,
      "n_preds": 2,
      "kl_weighting": false,
      "beta": 1.0,
      "kl_warmup_epochs": 10,
      "kl_schedule": "linear"
    },
    "bayesian": {
      "prior_mu": 0,
      "prior_sigma": 0.2,
      "posterior_mu_init": [0, 0.1],
      "posterior_rho_init": [-3, 0.2]
    }
  }
}
```

This example uses smaller training settings than the supplied configuration, which currently specifies 200 epochs, batch size 128, 20 Monte Carlo predictions, and learning rate 0.05. These are configuration values, not tuned recommendations.

| Setting | Meaning |
| --- | --- |
| `optimizer` | `SGD`, `Adam`, `AdamW`, or `RMSprop`; other keys are passed directly to the PyTorch optimizer. Use `lr` for learning rate and only arguments supported by that optimizer. |
| `n_preds` | Number of sampled forward passes per batch in both training and validation. Larger values increase compute and training memory usage. |
| `kl_weighting` | Enable KL-weight warmup. When false, use the constant `beta` setting. |
| `beta` | Constant KL multiplier when `kl_weighting` is false, or the final warmup target when true. Defaults to `1.0`. |
| `kl_warmup_epochs` | Duration of KL warmup. A nonpositive value produces the configured `beta` immediately. |
| `kl_schedule` | `linear` or `cosine`; both increase toward the configured `beta` and hold it there. |
| `prior_mu`, `prior_sigma` | Gaussian weight-prior parameters. |
| `posterior_mu_init`, `posterior_rho_init` | `[mean, standard deviation]` for initializing posterior means and unconstrained scale parameters. Posterior standard deviations are obtained with softplus. |

The loss is `N * mean_negative_log_likelihood + beta * KL`, where `N` is the training-set size. Training averages the log likelihood over sampled weights, while classification accuracy uses the average predictive probabilities. Loss values therefore have a different scale from ordinary mean cross-entropy.

## Run training and validation

In a second terminal, from the repository root:

```bash
# CIFAR10 with 4Conv3FC
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json

# CIFAR10 with ResNet20
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --dataset CIFAR10 --model ResNet20

# CIFAR100 with 4Conv3FC
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --dataset CIFAR100 --model 4Conv3FC

# CIFAR100 with ResNet20
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --dataset CIFAR100 --model ResNet20

# TissueMNIST at 128 × 128 with AlexNet
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --dataset TissueMNIST --model AlexNet
```

CLI overrides take precedence over the JSON settings:

```bash
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --experiment_name cifar100_resnet \
  --dataset CIFAR100 --model ResNet20 \
  --optimizer Adam --learning_rate 0.001 \
  --n_epochs 20 --batch_size 32 --lr_schedule
```

`--lr_schedule` enables linear learning-rate warmup followed by cosine decay without restarts. The optimizer's configured `lr` is the peak learning rate when `end_factor` is `1.0`; warmup starts at `lr * start_factor`, and cosine decay approaches `1e-6`. Keep `0 < warmup_epochs < n_epochs` when enabling this schedule.

KL warmup is configured separately in JSON: set `kl_weighting` to `true`, choose `linear` or `cosine`, and set `kl_warmup_epochs` and the target `beta`. For example, `"beta": 0.2` with `"kl_warmup_epochs": 30` ramps to 0.2 and then stays there. Epochs are zero-indexed: a ten-epoch warmup reaches the target at epoch index 9. Training and validation use the same beta. Their loss values reflect a changing objective during warmup; the effective beta is logged as a metric.

See all CLI options with:

```bash
uv run --no-sync python traineval_imgclassifier.py --help
```

## Tracking and saving models

Each run logs optimizer, training, and Bayesian parameters, run tags, and the effective configuration as `config.json`. Learning-rate scheduler parameters are also logged when enabled. Per-epoch metrics include training loss, accuracy and raw KL, validation loss and accuracy, and the learning rate used for that epoch. System-metric monitoring is requested through MLflow.

Model saving is **opt-in**. Supply `--logging_name` to export and register the prediction model after training:

```bash
uv run --no-sync python traineval_imgclassifier.py configs/my_run.json \
  --dataset TissueMNIST --model AlexNet \
  --logging_name tissue_alexnet \
  --register_name tissue_alexnet_registered
```

If `--register_name` is omitted, the registry name defaults to `<logging_name>_registered`. If `--logging_name` is omitted, metrics and configuration are still logged, but no model is saved.

Models are exported on CPU using MLflow's `pt2` format, with an explicit signature and two preprocessed test images as input examples. The exported prediction wrapper returns class logits; the training model returns `(logits, KL)`. Weight sampling remains stochastic, so repeated predictions can differ. The export is an inference artifact, not a checkpoint for resuming training; optimizer and scheduler states are not saved.

## Source layout

- `traineval_imgclassifier.py`: CLI, training, validation, scheduling, and MLflow integration.
- `configs/config.json`: supplied experiment configuration.
- `src/BayesianCNN/layers.py`: Bayesian convolutional and linear layers and KL calculations.
- `src/BayesianCNN/models.py`: model architectures.
- `src/BayesianCNN/ResNetBlock.py`: residual blocks.
- `src/BayesianCNN/datasets.py`: dataset loading, transforms, and splits.
- `src/BayesianCNN/utils.py`: optimizer/model factories, ELBO loss, beta scheduler, and inference wrapper.


### Deterministic 4Conv3FC comparison

`traineval_imgclassifier_determinisitic.py` trains `CNN4Conv3FC` from
`src/CNN/models.py`. Its layer widths, activations and pooling match
`BB4Conv3FC`; it uses standard PyTorch initialization and mean cross-entropy
instead of sampled weights and the ELBO. The CIFAR10/CIFAR100 data pipeline
and 80/20 training/validation split are shared with the Bayesian runner.

```bash
uv sync --inexact
uv run --no-sync traineval_imgclassifier_determinisitic.py configs/config_deterministic.json --lr_schedule
```

Use `--device cpu` or `--device cuda` to select the execution device explicitly;
the default selects CUDA when available. `--num_workers` defaults to 12.
The MLflow tracking URI defaults to `http://localhost:5000` and can be overridden
with `--tracking_uri`. Start the MLflow server before using that default.

Runs carry `model_type=deterministic` and names such as
`4Conv3FC_deterministic_baseline`. MLflow records losses, accuracies,
predictive NLL, learning rate, and system metrics. Mean cross-entropy equals
predictive NLL for this model; compare it to the Bayesian predictive NLL,
rather than the unnormalized Bayesian ELBO. Bayesian configuration files are
also accepted, but KL, prior/posterior, and prediction-sampling settings are
excluded from the effective configuration.

Only the checkpoint with the highest validation accuracy is retained as
`checkpoints/best_model.pt` under its MLflow run. Add `--logging_name NAME`
to export and register that best model in pt2 format; `--register_name` can
override the registry name. Export examples come from validation images,
without reading the holdout test set. Checkpoints contain inference state,
configuration, model dimensions and selection metrics, without optimizer
state for resuming training.

### Checkpoint inference and test evaluation

`inference_imgclassifier.py` reconstructs a model from the metadata-rich
`best_model.pt` checkpoint written by either training script. It uses the
checkpoint's dataset, channels, classes, and image size, then reads the official
holdout test split with evaluation transforms. Bayesian models retain weight
sampling in evaluation mode. The same interface supports Bayesian 4Conv3FC,
AlexNet and ResNet20, and deterministic 4Conv3FC checkpoints.

Install the additional plotting and metric dependencies in your existing environment:

```bash
uv pip install matplotlib scikit-learn
```

Generate predictions without analyses or an MLflow connection:

```bash
uv run --no-sync inference_imgclassifier.py \
    --checkpoint path/to/best_model.pt \
    --device cuda --n_preds 50 --batch_size 128 \
    --output_dir evaluation_results --evaluation_name baseline_predictions
```

Run inference and all analyses together:

```bash
uv run --no-sync eval_imgclassifier.py \
    --checkpoint path/to/best_model.pt \
    --device cuda --n_preds 50 --batch_size 128 \
    --probability_threshold 0.1 --interval_level 0.9 --n_bins 15 \
    --save_images \
    --output_dir evaluation_results --evaluation_name baseline_test
```

Use `--device cpu` when CUDA is unavailable, or leave `--device auto` to select
it automatically. `--max_samples 12` selects a test-set prefix for an execution
check and records that this is not evaluation of the complete test split.
Seeds and batch size are recorded; bitwise reproducibility across devices or
batch sizes is not guaranteed. Each evaluation creates a new directory and
refuses to overwrite a previous result.

Enable tracking by adding:

```bash
--log_mlflow --tracking_uri http://localhost:5000
```

The tracking URI can instead come from `MLFLOW_TRACKING_URI`. Evaluation creates
an independent run in the source training experiment after verifying the source
run ID and experiment metadata against that server. Run names are generated from
the model, checkpoint epoch, sampling count and timestamp. Use `--experiment_name`
and `--run_name` for overrides. If the source run cannot be verified, explicitly
choose a destination experiment or evaluate locally. Training runs and registered
versions are not modified, and evaluation does not register another model version.
An optional `--registered_model_uri models:/NAME/VERSION` records a user-supplied
reference; it does not certify that version's weights match the checkpoint.
The checkpoint itself is identified by its SHA256 hash.

Inference saves `predictions/predictions.npz` with mean probabilities, log-space
predictive/expected NLLs when labels are present, entropy statistics, probability
quantiles, winning-class frequencies and sample IDs. Raw draws are saved as
`predictions/sampled_probabilities.npy` with layout `(MC sample, image, class)`;
this memory-mapped array is written in batches. `--no_save_samples` omits it.
`--save_images` also stores model-input images for ambiguity panels; this may use
substantial space, especially for 128x128 data. The reusable `generate_predictions`
function also accepts an unlabelled image loader; label-dependent analyses are
then reported as skipped.

Reanalyse predictions without loading a model or repeating inference:

```bash
uv run --no-sync eval_imgclassifier.py \
    --predictions_dir evaluation_results/baseline_predictions/predictions \
    --analyses nll calibration prediction_sets ambiguous_predictions \
    --probability_threshold 0.1 --top_k 12 \
    --output_dir evaluation_results --evaluation_name baseline_analysis
```

Analysis functions live in `analysis.py`. Each selected analysis saves numerical
files and plots in its named folder:

| Folder | Saved analyses |
|---|---|
| `classification/` | Top-1 accuracy, per-class precision/recall/F1, annotated count and true-class-normalized confusion matrices |
| `nll/` | Predictive/expected NLL, paired scatter plots, and per-image gap versus mean true-class probability |
| `brier/` | Mean sum of squared class-probability errors (multiclass score, range 0–2) |
| `calibration/` | Equal-width top-label ECE, bin counts and reliability diagram |
| `confidence_errors/` | Confidence for correct/errors, error-detection AUROC and ROC curve when defined, accuracy versus retained fraction |
| `bayesian_uncertainty/` | Predictive entropy, expected entropy and their difference (sampled-model disagreement), in nats |
| `probability_intervals/` | Per-class posterior probability quantiles and widths; predicted/true-class summaries |
| `prediction_sets/` | Fixed-threshold sets, marginal and true-class-conditional coverage, singleton accuracy, set sizes and abstentions |
| `ambiguous_predictions/` | Small-margin ranking, top-two class-pair summaries, disagreement plots and representative prediction panels |

Top-1 predictions select the largest mean probability, with ties resolved by the
lowest class index. Fixed-threshold sets include all classes with mean probability
**greater than or equal to** the threshold. Empty sets are displayed as
`Uncategorized`, count as uncovered, and are not an extra trained class.
Accepted singleton accuracy is separate from top-1 accuracy over all images.
Classes absent from an evaluation have blank conditional coverage; undefined
metrics are omitted from MLflow rather than recorded as zero.

Probability intervals describe variation across the approximate posterior weight
samples; they are not intervals on numeric class labels. Prediction sets and
probability intervals provide no automatic coverage guarantees. Thresholds must
be chosen beforehand or using separate validation/calibration data, never fitted
to the holdout test labels. A different interval level can be analysed later if
raw draws were saved; otherwise the stored quantile level must be retained.

`metadata.json` records checkpoint/source-run provenance, processed dataset hash,
preprocessing, sample count, code-file hashes, package versions and analysis settings.
`summary.json` collects scalar metrics, prefixed with `test_`, and skipped analyses.
With MLflow enabled, summaries, tables, plots and compact prediction arrays become
artifacts under `evaluation/`. Raw draws and input images are uploaded only with
`--upload_samples`; local copies are retained independently of tracking.

Confusion matrices include a value in every cell. `confusion_matrix.png` displays
counts; `confusion_matrix_normalized.png` displays percentages within each true
class (row normalization). Both have corresponding CSV files; normalized CSV
values are fractions in [0, 1]. Rows for classes with no examples remain zero.

The NLL analysis includes `expected_vs_predictive_nll.png` (all images and a
clearly labelled central zoom) and `nll_gap_vs_true_probability.png` (per-image
points coloured by correctness, plus binned median/mean and 10th–90th percentile
ranges across images). Those ranges describe the distribution across images,
not confidence intervals. `per_sample.csv` includes the NLL gap, true-class mean
probability, confidence and correctness; `gap_by_true_probability.csv` includes
bin counts. A small gap means similar arithmetic and geometric means of sampled
true-class probabilities, not necessarily a correct prediction or agreement on
all other class probabilities.

`confidence_errors/error_detection_roc.png` plots detection of classification
errors using `1 - confidence`; incorrect predictions are positives. Its CSV
contains false-positive rate, true-positive rate and error-score threshold.
The first threshold is infinity (flag no examples). ROC/AUROC are undefined
when all predictions are correct or all are incorrect; the metrics JSON then
records the reason instead of producing a misleading curve.
