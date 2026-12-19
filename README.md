# U2Net ONNX Segmentation

A C++ command-line image segmentation and background removal tool using a pre-trained U²-Net model, Open Neural Network Exchange (ONNX) Runtime, and OpenCV.

The program identifies the foreground of an image and generates a transparent Portable Network Graphics (PNG) image while preserving the original image dimensions.

## Features

- Background removal using U²-Net inference on the CPU
- Image resizing and normalization for model input
- Foreground mask generation and normalization
- Continuous alpha transparency for foreground edges
- Custom ONNX model path

## Requirements

- Linux or Windows Subsystem for Linux (WSL)
- C++17-compatible compiler (`g++`)
- OpenCV 4
- [ONNX Runtime 1.20.1 (Linux x64)](https://github.com/microsoft/onnxruntime/releases/tag/v1.20.1)
- A compatible pre-trained `u2net.onnx` model

The model must accept a floating-point input tensor of shape `[1, 3, 320, 320]` and provide a 320 × 320 foreground mask as its first output. Model weights and runtime binaries are not included in this repository.

## Installation and Build

Clone the repository:

```bash
git clone https://github.com/chang4oh/U2Net-ONNX-Segmentation.git
cd U2Net-ONNX-Segmentation
```

Install the build dependencies on Ubuntu or WSL:

```bash
sudo apt update
sudo apt install g++ pkg-config libopencv-dev
```

Download and extract the Linux x64 ONNX Runtime 1.20.1 archive into the project directory. Place a compatible `u2net.onnx` model in the same directory.

Build the executable:

```bash
g++ -std=c++17 main.cpp \
    -I./onnxruntime-linux-x64-1.20.1/include \
    -L./onnxruntime-linux-x64-1.20.1/lib \
    -lonnxruntime \
    $(pkg-config --cflags --libs opencv4) \
    -o bg_remover
```

## Usage

```bash
LD_LIBRARY_PATH=./onnxruntime-linux-x64-1.20.1/lib \
./bg_remover input-dog.jpg output.png u2net.onnx
```

| Argument | Description |
| --- | --- |
| `input-dog.jpg` | Input image path |
| `output.png` | Output image path (PNG recommended for transparency) |
| `u2net.onnx` | Optional model path; defaults to `u2net.onnx` |

## Processing Pipeline

1. Load the input image using OpenCV.
2. Resize to 320 × 320 pixels, convert to RGB (red, green, blue), normalize using ImageNet statistics, and construct a channel-first input tensor.
3. Run U²-Net inference with ONNX Runtime.
4. Normalize the predicted foreground mask and resize it to the original image dimensions.
5. Apply the mask as the alpha channel and save the result as a transparent PNG.

```mermaid
flowchart TD
    A[Input image] --> B[Preprocessing]
    B --> C[U2Net ONNX inference]
    C --> D[Foreground mask]
    D --> E[Alpha channel]
    E --> F[Transparent PNG]
```

## Project Structure

```text
U2Net-ONNX-Segmentation/
├── main.cpp       # Image preprocessing, inference, and background removal
├── .gitignore     # Excludes local models, runtime files, and generated images
└── README.md      # Project documentation
```

## References

- [U²-Net](https://github.com/xuebinqin/U-2-Net) — original model and research
- [ONNX Runtime](https://onnxruntime.ai/) — model inference
- [OpenCV](https://opencv.org/) — image processing

## Author

Chang Oh
