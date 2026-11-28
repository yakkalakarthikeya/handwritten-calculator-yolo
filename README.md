# Handwritten Number Calculator using YOLOv8

A computer vision project that detects handwritten digits and arithmetic operators from a handwritten mathematical expression, reconstructs the expression from object locations, and calculates the result. The complete implementation is provided in a Google Colab-ready Jupyter Notebook.

The system uses **YOLOv8 object detection** to recognize individual symbols rather than relying on OCR to read the entire expression as text. It supports both a captured image and a live webcam stream.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Detection Classes](#detection-classes)
- [Dataset Generation](#dataset-generation)
- [Model Training](#model-training)
- [Requirements](#requirements)
- [Getting Started](#getting-started)
- [Using a Previously Trained Model](#using-a-previously-trained-model)
- [Inference Modes](#inference-modes)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Current Scope and Limitations](#current-scope-and-limitations)
- [Troubleshooting](#troubleshooting)

---

## Project Overview

Reading a handwritten calculation is challenging because handwriting varies in shape, size, spacing, alignment, and writing style. This project approaches the problem as an **object detection and expression reconstruction task**.

Given an image or webcam frame containing a handwritten expression, the application:

1. Detects each digit and arithmetic operator.
2. Identifies the class and bounding box of every detected symbol.
3. Sorts detections by their horizontal position.
4. Groups adjacent digits into multi-digit numbers.
5. Reconstructs the mathematical expression.
6. Evaluates the expression and displays the result with annotated detections.

The notebook creates a synthetic detection dataset, trains a YOLOv8 Nano model, and uses the trained weights for inference.

## Key Features

- **14-class symbol detection:** Recognizes digits 0–9 and four arithmetic operators.
- **Synthetic training data:** Combines MNIST handwritten digits with procedurally drawn arithmetic symbols.
- **YOLOv8 object detection:** Trains the lightweight `yolov8n.pt` model using Ultralytics.
- **Expression reconstruction:** Uses detected bounding boxes and horizontal spacing to assemble numbers and operators.
- **Arithmetic evaluation:** Calculates reconstructed expressions and handles division-by-zero errors.
- **Captured-image inference:** Captures a photo using the browser camera in Google Colab, then detects and evaluates it.
- **Live webcam inference:** Runs repeated detection on webcam frames and smooths the displayed answer using recent predictions.
- **Detection visualization:** Draws bounding boxes, class labels, and confidence scores.

## How It Works

The project follows this pipeline:

```text
Handwritten Expression (Photo / Webcam)
                  |
                  v
          Image Acquisition
                  |
                  v
       YOLOv8 Symbol Detection
                  |
                  v
     Bounding Boxes + Class Labels
                  |
                  v
       Horizontal Position Sorting
                  |
                  v
       Digit and Operator Grouping
                  |
                  v
        Expression Reconstruction
                  |
                  v
          Arithmetic Evaluation
                  |
                  v
       Annotated Image + Final Answer
```

### 1. Image acquisition

The notebook obtains an image either by capturing a photo through the browser camera or by continuously reading frames from the live webcam interface in Google Colab.

### 2. Symbol detection

YOLOv8 predicts bounding boxes, class IDs, and confidence scores for the symbols in the image. The notebook uses the model's class-name mapping to convert predicted IDs into digit or operator labels.

### 3. Expression reconstruction

Detections are sorted by the horizontal center of their bounding boxes. Consecutive digit detections are grouped into multi-digit numbers. A spacing threshold based on the median detected digit height helps distinguish the end of one number from the next token.

The operator labels are converted as follows:

| Detected class | Expression symbol |
|---|---|
| `plus` | `+` |
| `minus` | `-` |
| `times` | `*` |
| `div` | `/` |

The reconstructed expression is then evaluated. Python's arithmetic operator precedence applies during evaluation.

### 4. Result visualization

The notebook displays detected symbols with bounding boxes and confidence scores, along with the reconstructed expression and calculated answer.

## Detection Classes

The detector uses the following 14 classes. The class order is important because it is used when writing YOLO-format annotation files.

| Class ID | Class name | Meaning |
|---:|---|---|
| 0 | `0` | Digit zero |
| 1 | `1` | Digit one |
| 2 | `2` | Digit two |
| 3 | `3` | Digit three |
| 4 | `4` | Digit four |
| 5 | `5` | Digit five |
| 6 | `6` | Digit six |
| 7 | `7` | Digit seven |
| 8 | `8` | Digit eight |
| 9 | `9` | Digit nine |
| 10 | `plus` | Addition |
| 11 | `minus` | Subtraction |
| 12 | `times` | Multiplication |
| 13 | `div` | Division |

## Dataset Generation

Instead of requiring a manually annotated object-detection dataset, the notebook programmatically generates synthetic training examples.

### Digit source

- Uses the **MNIST** handwritten digit dataset.
- Downloads the training split through `torchvision.datasets.MNIST`.
- Samples digit images and applies transformations such as resizing, rotation, dilation, and cropping.

### Operator generation

The operators are drawn using OpenCV:

- Addition (`+`)
- Subtraction (`-`)
- Multiplication (`×`)
- Division (`÷` or `/`)

The generated symbols vary in dimensions, line thickness, tilt, and placement.

### Synthetic image composition

The notebook places digits and operators on generated paper-like backgrounds. It introduces variations such as:

- Background brightness and lighting gradients.
- Pen intensity and ink colour variations.
- Blur and image noise.
- Random spacing and vertical alignment.
- Ruled lines, dust, and other visual distractions.

Each symbol receives a bounding-box annotation in YOLO format:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to the image width and height.

### Dataset split

| Split | Number of generated images |
|---|---:|
| Training | 4,000 |
| Validation | 400 |
| **Total** | **4,400** |

The notebook writes the generated dataset under `/content/ds/` and creates a `data.yaml` file containing the dataset paths and class names.

> These are the dataset-generation counts configured in the notebook. They are not model accuracy or evaluation results.

## Model Training

The notebook uses **Ultralytics YOLOv8 Nano** (`yolov8n.pt`) for object detection.

| Setting | Value |
|---|---|
| Model | YOLOv8 Nano (`yolov8n.pt`) |
| Epochs | 25 |
| Image size | 640 |
| Batch size | 32 |
| Device | GPU (CUDA device 0) |
| Training images | 4,000 |
| Validation images | 400 |
| Horizontal flip | Disabled |
| Vertical flip | Disabled |
| Output weights | `/content/yolo_digits.pt` |

Horizontal and vertical flipping are disabled because flipping handwritten digits can change their identity or create unrealistic training examples.

After training, the notebook copies the best checkpoint to:

```text
/content/yolo_digits.pt
```

The notebook uses this file during inference.

## Requirements

The notebook is designed for **Google Colab with a GPU runtime**.

Main software and libraries:

- Python 3
- PyTorch
- Torchvision
- Ultralytics
- OpenCV
- NumPy
- Matplotlib
- IPython display utilities
- Google Colab camera and output utilities

The first notebook cell installs Ultralytics. Google Colab normally provides the other required libraries; if you run the notebook in a different environment, install the missing dependencies and ensure that the Google Colab-specific camera cells are adapted or run in Colab.

## Getting Started

### Option 1: Run in Google Colab (recommended)

1. Open the notebook from this repository:
   [`handwritten_calculator_yolo.ipynb`](handwritten_calculator_yolo.ipynb)
2. Open it in Google Colab. You can upload the notebook through **File → Upload notebook**, or open it from GitHub.
3. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
4. Run the notebook cells in the following order.

| Notebook cell | Purpose | When to run |
|---|---|---|
| Cell 1 | Install Ultralytics and check GPU availability | Once per new runtime |
| Cell 2 | Download MNIST and generate the synthetic dataset | Before training |
| Cell 3 | Train YOLOv8 and save the best model weights | Initial training or retraining |
| Cell 4 | Load the trained weights and define detection and parsing functions | Every new runtime |
| Cell 5 | Capture a photo, detect symbols, and calculate the expression | When using photo inference |
| Cell 6 | Start live webcam detection and display the answer | When using live inference |

**Important:** Cells 1–3 perform setup, dataset generation, and training. The notebook's introductory instructions estimate approximately 15 minutes for this stage, but actual time depends on the available runtime and hardware.

### Option 2: Run in a local Jupyter environment

The notebook includes Google Colab-specific camera functions (`google.colab.output`, `eval_js`, and browser JavaScript). These cells are intended for Colab and will not work unchanged in a standard local Jupyter session.

For local execution, install the required Python packages, configure a compatible GPU or change the training device, and replace the Colab camera acquisition code with a local camera or image-loading implementation.

## Using a Previously Trained Model

Training does not need to be repeated every time if you have saved the trained checkpoint.

1. Download `yolo_digits.pt` from the Colab runtime after training.
2. Keep the checkpoint in a safe location.
3. In a new Colab session, upload `yolo_digits.pt` using the Files panel.
4. Run the setup needed for the environment.
5. Run Cell 4 to load the model and helper functions.
6. Continue with Cell 5 or Cell 6 for inference.

Cell 4 expects the checkpoint at:

```python
WEIGHTS = "/content/yolo_digits.pt"
```

If you upload the file to a different location, update `WEIGHTS` to match that path.

## Inference Modes

### 1. Captured-photo inference

Cell 5 uses the browser camera to capture one image.

- Allow camera access when prompted by the browser.
- Click **Capture** to take the photo.
- The model detects digits and operators.
- The notebook reconstructs the expression and displays the calculated result with an annotated image.

### 2. Live webcam inference

Cell 6 continuously captures webcam frames and performs detection.

- Allow camera access when prompted.
- Show a handwritten expression to the camera.
- The notebook overlays detected symbols and displays the current answer.
- A rolling history of up to seven recent predictions is used to reduce flickering in the displayed answer.
- Click the video or the stop message to stop the live loop.

## Project Structure

The repository currently contains the notebook and this documentation:

```text
handwritten-calculator-yolo/
│
├── handwritten_calculator_yolo.ipynb   # Complete implementation
└── README.md                            # Project documentation
```

The notebook generates its training dataset and model checkpoint in the Google Colab runtime under `/content/`. These generated files are not part of the repository by default.

## Configuration

The following settings can be adjusted in the notebook:

| Parameter | Location | Current value |
|---|---|---|
| Training images | Cell 2 | 4,000 |
| Validation images | Cell 2 | 400 |
| Training epochs | Cell 3 | 25 |
| Input image size | Cell 3 | 640 |
| Batch size | Cell 3 | 32 |
| Detection confidence threshold | Cell 4 | 0.35 |
| Inference image size | Cell 4 | 640 |
| Webcam prediction history | Cell 6 | 7 frames |

For example, the detection confidence threshold can be changed in:

```python
def detect(frame, conf=0.35):
```

A higher threshold may remove weak detections but can also miss faint handwritten symbols. A lower threshold may detect more symbols but can introduce false positives.

## Current Scope and Limitations

- The training data is synthetic: digits are sampled from MNIST and operators are generated programmatically. Real-world handwriting may differ from these examples.
- The notebook generates 4,000 training images and 400 validation images. No measured accuracy, precision, recall, or mAP result is claimed in this README.
- Expression reconstruction depends on horizontal ordering and a spacing heuristic. Unusual layouts, overlapping symbols, fractions, brackets, or multi-line expressions are outside the current implementation.
- The supported operators are addition, subtraction, multiplication, and division.
- The notebook uses Python expression evaluation after reconstructing the detected tokens. It is intended for the constrained expressions produced by this project, not arbitrary untrusted input.
- The photo and live webcam workflows use Google Colab browser-camera APIs.
- The training cell requests CUDA device 0, so a GPU runtime is expected for the notebook's default training configuration.

## Troubleshooting

| Issue | What to check |
|---|---|
| GPU is not available | In Colab, select a GPU runtime under **Runtime → Change runtime type**. |
| Model weights cannot be found | Upload `yolo_digits.pt` to the current Colab session and verify the `WEIGHTS` path in Cell 4. |
| Camera permission is denied | Allow camera access for the Colab page in your browser and rerun the capture cell. |
| Webcam does not start | Check that the browser can access the camera and that another application is not exclusively using it. |
| A symbol is missed | Improve lighting and symbol spacing, write clearly, and experiment with the detection confidence threshold. |
| Colab session has restarted | Runtime files are temporary. Re-upload the saved checkpoint; regenerate the dataset and retrain only if the checkpoint is unavailable. |

---

## Repository

**GitHub:** https://github.com/yakkalakarthikeya/handwritten-calculator-yolo

## License

No license is currently specified in this repository. If you intend to allow others to use, modify, or distribute this project, add an appropriate open-source license.

---

*Built with Python, OpenCV, PyTorch, and Ultralytics YOLOv8.*
