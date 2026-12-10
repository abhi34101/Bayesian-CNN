# Bayesian CNNs with Bayes by Backprop

Bayesian-CNN implements Bayesian convolutional neural networks for image classification in PyTorch. Instead of learning a single value for each weight, the models learn a Gaussian posterior distribution and sample weights during forward passes. Training balances classification performance against a KL-divergence penalty that keeps the learned posterior close to its prior.

The training script supports Monte Carlo predictions, optional learning-rate and KL-weight warmup, automatic CUDA selection, and experiment tracking with MLflow. This is an experimental implementation; the repository does not include benchmark accuracy claims or pretrained models.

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

### Align the package name in the current checkout

The current checkout has a naming mismatch: the source directory is `src/Bayesian-CNN`, the build configuration expects `BayesianCNN`, and the training script imports `BayesianNN`. Align these before installing; otherwise the build or imports will fail.

Rename the source directory to match the existing imports and model-export path:

```bash
mv src/Bayesian-CNN src/BayesianNN
```

In `pyproject.toml`, update the existing entries to:

```toml
[project.scripts]
bayesiannn = "BayesianNN:main"

[tool.uv.build-backend]
module-name = "BayesianNN"
```

Keep the other project and build settings. The distribution name under `[project]` can remain `BayesianCNN`.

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

The entry point is **`traineval_imgclassifier.py`**. It accepts a JSON configuration file plus optional CLI overrides. The `bayesiannn` console command is a greeting stub, not the training entry point.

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
| `kl_weighting` | Enable KL-weight warmup. When false, beta is fixed at `1.0`. |
| `kl_warmup_epochs` | Duration of KL warmup. A nonpositive value produces beta `1.0` immediately. |
| `kl_schedule` | `linear` or `cosine`; both increase beta toward `1.0` and hold it there. |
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

KL warmup is configured separately in JSON: set `kl_weighting` to `true`, choose `linear` or `cosine`, and set `kl_warmup_epochs`. Epochs are zero-indexed: a ten-epoch warmup reaches beta `1.0` at epoch index 9. Training and validation use the same beta. Their loss values reflect a changing objective during warmup; beta itself is not currently logged as a metric.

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
- `src/Bayesian-CNN/layers.py`: Bayesian convolutional and linear layers and KL calculations.
- `src/Bayesian-CNN/models.py`: model architectures.
- `src/Bayesian-CNN/ResNetBlock.py`: residual blocks.
- `src/Bayesian-CNN/datasets.py`: dataset loading, transforms, and splits.
- `src/Bayesian-CNN/utils.py`: optimizer/model factories, ELBO loss, beta scheduler, and inference wrapper.

The source directory becomes `src/BayesianNN` after the package-name alignment described above.
