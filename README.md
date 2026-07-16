# LIMLA - Lossy Impact on Machine Learning Algorithms

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Rust](https://img.shields.io/badge/Rust-1.70+-orange.svg)](https://www.rust-lang.org/)
[![Python](https://img.shields.io/badge/Python-3.11--3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![wakatime](https://wakatime.com/badge/user/fdb75ce3-7263-4128-b59f-498eaf060cb7/project/ff82487a-5423-4677-8f63-fa51816fa944.svg)](https://wakatime.com/badge/user/fdb75ce3-7263-4128-b59f-498eaf060cb7/project/ff82487a-5423-4677-8f63-fa51816fa944)

## 📋 About the Project

**LIMLA** (Lossy Impact on Machine Learning Algorithms) is a research project that systematically investigates the impact of **lossy compression** on digital media on the performance of Machine Learning (ML) models, especially Deep Learning (DL).

The growing use of Machine Learning algorithms to process digital media (images, audio, and video) is fundamental in areas such as healthcare, security, and automotive. However, the large volume of this data often requires the use of lossy compression to optimize storage and transmission, especially in resource-constrained environments.

Lossy compression, while efficient in reducing file sizes, introduces artifacts and degradations that can severely compromise ML model performance. This project aims to:

- ✅ Evaluate the performance of Deep Learning models in classification tasks using media subjected to different levels of compression severity
- ✅ Compare the impact of compression degradations on different types of media
- ✅ Investigate the effect of lossy compression on deep neural networks during training and inference
- ✅ Analyze the interaction between lossy compression and adversarial attacks

## 🎯 Objectives

### General Objective
Systematically investigate the impact of lossy compression on digital media on ML model performance, considering compression severity, different types of media, neural network architectures, and their interaction in scenarios with adversarial attacks.

### Specific Objectives
1. Evaluate the performance of DL models in specific tasks (classification and detection) using media subjected to different levels of compression severity
2. Compare the impact of compression degradations on different types of media (images, audio, and video)
3. Investigate the effect of lossy compression on deep neural networks during training and inference phases
4. Analyze the interaction between lossy compression and adversarial attacks

## 🏗️ Project Architecture

The project consists of two main components:

### 1. Compression Pipeline (Rust)
A system developed in Rust that processes image datasets, applies JPEG compression with different quality levels, and organizes data for training.

**Features:**
- Parallel image processing using `rayon`
- Automatic dataset splitting into train/val/test
- JPEG compression with multiple quality levels (QF: 1-100)
- Hierarchical organization of compressed data
- Integration with CNN training pipeline

### 2. CNN Training System (Python)
A CNN model training system using PyTorch, following Clean Architecture.

**Features:**
- Support for multiple architectures (MobileNetV2, VGG16, VGG19)
- Transfer learning with pre-trained models (frozen backbone, replaced classifier head)
- Configurable early stopping
- Automatic class detection
- Reproducible `controlled-v1` protocol: fixed `seed = 42`, explicit `data_order_id`, deterministic per-sample augmentation, full Sacred traceability (manifest hash / four independent seeds / `split_id`)
- Idempotent train × test matrix runner (resumes after interruption)
- Adversarial robustness pipeline (FGSM + PGD via ART) with scenarios A/B/C
- Statistical analysis (ANOVA + Tukey HSD / Games-Howell)
- Scripts for testing individual images

## 📁 Project Structure

```
LIMLA/
├── src/
│   ├── main.rs              # Entry point: CLI parsing + pipeline orchestration
│   ├── cli.rs               # CLI definitions (Args, CnnCommand, CnnRunArgs)
│   ├── config.rs            # SplitConfig, CompressionContext, parse_quality_levels
│   ├── image/
│   │   ├── mod.rs
│   │   ├── collector.rs     # collect_images_by_class
│   │   ├── compressor.rs    # compress_jpeg, compress_image
│   │   ├── splitter.rs      # split_and_compress_class, process_split
│   │   └── transform.rs     # ImageTransform trait + GrayscaleTransform + SaturationTransform
│   └── training/
│       └── mod.rs           # train_cnn (Rust → Python CNN bridge)
├── cnn/                     # CNN training system
│   ├── src/
│   │   ├── domain/          # Domain layer (entities and interfaces)
│   │   ├── data/            # Data layer (datasets and dataloaders)
│   │   ├── use_cases/       # Use cases (training and early stopping)
│   │   ├── infrastructure/  # Infrastructure layer (models and checkpoints)
│   │   └── presentation/    # Presentation layer (CLI and progress)
│   ├── scripts/
│   │   ├── test_image.py               # Individual image testing
│   │   ├── run_experiments_sacred.py   # Idempotent train × test matrix runner
│   │   ├── run_adversarial_matrix.py   # Adversarial matrix driver (FGSM + PGD)
│   │   ├── evaluate_adversarial.py     # FGSM standalone (technical validation)
│   │   ├── run_adversarial_scenarios.py# PGD scenarios A/B/C (official)
│   │   ├── statistical_analysis.py     # Classification ANOVA + Tukey HSD
│   │   └── analyze_adversarial_stats.py# Adversarial ANOVA + Tukey/Games-Howell
│   ├── main.py              # Main entry point (argparse)
│   ├── main_sacred.py       # Sacred-tracked entry point
│   └── README.md            # CNN module documentation
├── docs/
│   ├── datasets.md                             # Dataset card (Animals-10)
│   ├── reproduction-guide.md                   # End-to-end reproduction guide
│   ├── controlled-v1-protocol.md               # Frozen experimental protocol
│   ├── adversarial-robustness-controlled-v1.md # Adversarial results + statistics
│   ├── expansion-criteria.md                   # Criteria for new benchmarks / media
│   ├── imagenette-benchmark.md                 # Second benchmark (Imagenette) card + pipeline
│   ├── storage-and-archival.md                 # Disk layout, archival, restore
│   └── i18n/
│       └── pt/              # Portuguese (Brazilian) translations
├── openspec/                # Spec-driven change tracking (OpenSpec)
├── Cargo.toml               # Rust dependencies
├── ROADMAP.md               # Project roadmap
├── subproject.md            # Research project documentation
└── README.md                # This file
```

## 🚀 Installation

### Prerequisites

- **Rust** 1.70 or higher
- **Python** 3.11 or 3.12 (`>=3.11,<3.13`)
- **PyTorch** 2.0 or higher
- **CUDA** (optional, for GPU acceleration)

### Compression Pipeline Installation (Rust)

```bash
# Clone the repository
git clone https://github.com/Brenaki/LIMLA.git
cd LIMLA

# Build the project
cargo build --release
```

### CNN System Installation (Python)

```bash
# Enter the CNN directory
cd cnn

# Install dependencies using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

## 💻 Usage

### Compression Pipeline

The pipeline processes an image dataset, applies compression, and organizes the data:

```bash
# Basic usage
cargo run --release -- \
    --path ./dataset \
    --quality "original,1,5,10" \
    --output ./compressed

# With custom split (train/val/test)
cargo run --release -- \
    --path ./dataset \
    --train 0.7 \
    --val 0.15 \
    --test 0.15 \
    --quality "1,5,10,20,50" \
    --output ./compressed

# With automatic training after compression
cargo run --release -- \
    --path ./dataset \
    --quality "1,5,10" \
    --output ./compressed \
    run --model MobileNetV2 \
        --epochs 50 \
        --batch_size 8 \
        --patience 5
```

**Parameters:**
- `--path`: Path to the dataset (structure: `dataset/class1/*.jpeg`, `dataset/class2/*.jpeg`)
- `--train`, `--val`, `--test`: Split percentages (default: 0.8, 0.1, 0.1)
- `--quality`: Variants separated by comma; accepts `original` and numeric JPEG qualities (default: "1,5,10")
- `--output`: Output directory (default: "./compressed")
- `--runs`: Number of independent random split selections to generate in `manifest.vls` (default: 1)

### CNN Model Training

```bash
# Train MobileNetV2 with quality 1
cd cnn
python main.py \
    --model MobileNetV2 \
    --data_dir ../compressed \
    --quality 1 \
    --epochs 50 \
    --batch_size 32 \
    --patience 5 \
    --output_dir ./out

# Train VGG16 with quality 5
python main.py \
    --model VGG16 \
    --data_dir ../compressed \
    --quality 5 \
    --epochs 100 \
    --batch_size 16 \
    --patience 10 \
    --learning_rate 0.0001
```

**Parameters:**
- `--model`: Model to train (MobileNetV2, VGG16, or VGG19)
- `--data_dir`: Base directory of compressed data
- `--quality`: Image quality (1, 5, 10, etc.)
- `--epochs`: Maximum number of epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--learning_rate`: Learning rate (default: 0.001)
- `--patience`: Epochs without improvement for early stopping (default: 5)
- `--output_dir`: Output directory (default: "out/")

### Test Individual Image

```bash
cd cnn
python scripts/test_image.py \
    --model_path out/MobileNetV2/best.pt \
    --image_path my_image.jpg
```

## 📊 Data Structure

The pipeline generates a flat directory structure per quality level. Split assignments (train/val/test) are declared in `manifest.vls`, not encoded in folder names — ensuring the same split is used consistently across all quality levels.

```
compressed/
├── original/              # Controlled lossless baseline (PNG)
│   ├── class1/
│   │   ├── img1.png
│   │   └── img2.png
│   └── class2/
│       └── ...
├── q1/                    # Quality 1
│   ├── class1/
│   │   ├── img1.jpg
│   │   └── img2.jpg
│   └── class2/
│       └── ...
├── q5/                    # Quality 5
├── q10/                   # Quality 10
└── manifest.vls           # Declares train/val/test splits (all runs, all qualities)
```

### manifest.vls format

```toml
# manifest.vls — generated by LIMLA
runs = 3

[[quality]]
id = 0
kind = "original"
path = "original"
quality_factor = 0

[[quality]]
id = 1
kind = "jpeg"
path = "q10"
quality_factor = 10

[[quality]]
id = 2
kind = "jpeg"
path = "q5"
quality_factor = 5

[[quality]]
id = 3
kind = "jpeg"
path = "q1"
quality_factor = 1

[[run]]
id = 1
train = ["class1/img001", "class1/img003", "class2/img002"]
val   = ["class1/img002"]
test  = ["class1/img004", "class2/img001"]

[[run]]
id = 2
# ... different random assignment
```

## 🔬 Results and Metrics

The system evaluates model performance using the following metrics:

- **Accuracy**
- **Precision**
- **Recall**
- **F1-Score**
- **Loss** (Training and Validation)

Trained models are saved with:
- Best model (lowest val_loss)
- Last checkpoint
- Class mapping
- Best model information (JSON)

### Adversarial robustness

Under the `controlled-v1` protocol the trained checkpoints are attacked on the
manifest test split with FGSM (technical validation) and PGD (official),
across three scenarios:

- **A** — attack, then JPEG compress (compression as a defense)
- **B** — JPEG compress, then attack (attack sees the compressed image)
- **C** — cross-quality (model trained at Qx, image attacked at Qy)

Reported per checkpoint: **Robust Accuracy**, **ΔAcc** (drop vs. clean
baseline), and **TASR** (attack success rate). Results are consolidated in
[`docs/adversarial-robustness-controlled-v1.md`](docs/adversarial-robustness-controlled-v1.md);
the frozen methodology lives in
[`docs/controlled-v1-protocol.md`](docs/controlled-v1-protocol.md).

## 🛠️ Technologies Used

### Compression Pipeline
- **Rust** - Programming language
- **rayon** - Parallel processing
- **image** - Image processing
- **clap** - Command-line interface
- **indicatif** - Progress bars

### CNN System
- **Python 3.11–3.12**
- **PyTorch** - Deep Learning (DL) framework
- **torchvision** - Pre-trained models and transformations
- **Adversarial Robustness Toolbox (ART)** - FGSM / PGD attacks
- **Sacred** - Experiment tracking and provenance
- **scikit-learn** - Classification metrics (precision/recall/F1)
- **SciPy + statsmodels** - ANOVA, Tukey HSD, Games-Howell
- **tqdm** - Progress bars
- **Pillow** - Image processing
- **NumPy** - Numerical computation

## 📈 Methodology

The project follows a systematic methodology:

1. **Database Selection**: Survey of publicly recognized databases as ML benchmarks
2. **Compression Application**: Use of lossy compression algorithms (JPEG, JPEG2000, H.264, HEVC, MP3, Opus) with multiple levels
3. **Model Training**: Selection and training of deep neural network architectures suitable for each media type and task
4. **Quantitative Evaluation**: Robustness analysis using appropriate metrics (accuracy, precision, recall, F1-score)

## 📝 References

This project is based on academic research on the impact of lossy compression on Machine Learning (ML) models. For more details on the theoretical foundation, see `subproject.md`.

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [`docs/datasets.md`](docs/datasets.md) | Dataset card for Animals-10 (classes, counts, splits, provenance) |
| [`docs/reproduction-guide.md`](docs/reproduction-guide.md) | Executed end-to-end guide: compress → train matrix → adversarial → statistics |
| [`docs/controlled-v1-protocol.md`](docs/controlled-v1-protocol.md) | Frozen normative experimental protocol |
| [`docs/adversarial-robustness-controlled-v1.md`](docs/adversarial-robustness-controlled-v1.md) | Adversarial results, conclusions, and statistical validation |
| [`docs/expansion-criteria.md`](docs/expansion-criteria.md) | Acceptance criteria for new image benchmarks and other media |
| [`docs/imagenette-benchmark.md`](docs/imagenette-benchmark.md) | Second benchmark (Imagenette): dataset card + `controlled-v1` pipeline |
| [`docs/storage-and-archival.md`](docs/storage-and-archival.md) | Disk layout, archiving the Animals-10 cycle, restore, free-space guidance |

Portuguese translations of every document are in [`docs/i18n/pt/`](docs/i18n/pt/).

## 🌐 Translations

Documentation is available in other languages:

| Language | Path |
|----------|------|
| Português Brasileiro | [docs/i18n/pt/](docs/i18n/pt/) |

## 🤝 Contributing

Contributions are welcome! Feel free to:

1. Fork the project
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Victor Cerqueira**

- Email: victor.legat.cerqueira@gmail.com
- GitHub: [@Brenaki](https://github.com/Brenaki)

## 🙏 Acknowledgments

This project is part of academic research on the impact of lossy compression on Machine Learning (ML) algorithms. We thank the open source community for the tools and libraries that made this project possible.

---

**Note**: This is an actively developing project. Results and features may be updated as the research progresses.
