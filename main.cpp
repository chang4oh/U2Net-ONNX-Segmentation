// Background remover: ONNX Runtime + OpenCV
//
// Build (WSL):
//   g++ -std=c++17 main.cpp \
//       -I./onnxruntime-linux-x64-1.20.1/include \
//       -L./onnxruntime-linux-x64-1.20.1/lib \
//       -lonnxruntime \
//       `pkg-config --cflags --libs opencv4` \
//       -o bg_remover
//
// Run:
//   LD_LIBRARY_PATH=./onnxruntime-linux-x64-1.20.1/lib \
//   ./bg_remover input-dog.jpg output.png u2net.onnx

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

#include <iostream>
#include <vector>

static constexpr int N = 320;  // U2Net input size

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <input_image> <output.png> [u2net.onnx]\n";
        return 1;
    }
    const char* in_path  = argv[1];
    const char* out_path = argv[2];
    const char* model    = (argc > 3) ? argv[3] : "u2net.onnx";

    // === 1. Load image with OpenCV ===
    cv::Mat img = cv::imread(in_path, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Failed to read: " << in_path << "\n";
        return 1;
    }
    std::cout << "Loaded " << img.cols << "x" << img.rows << "\n";

    // === 2. Preprocess: resize -> RGB -> normalize -> CHW float tensor ===
    cv::Mat resized, rgb, f32;
    cv::resize(img, resized, {N, N});
    cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f32, CV_32FC3, 1.0 / 255.0);

    // ImageNet normalization (what U2Net expects)
    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float stdv[3] = {0.229f, 0.224f, 0.225f};

    std::vector<float> input(3 * N * N);
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x)
                input[c * N * N + y * N + x] =
                    (f32.at<cv::Vec3f>(y, x)[c] - mean[c]) / stdv[c];

    // === 3. Run ONNX model ===
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "bg");
    Ort::SessionOptions opts;
    Ort::Session session(env, model, opts);

    Ort::AllocatorWithDefaultOptions alloc;
    auto in_name  = session.GetInputNameAllocated(0, alloc);
    auto out_name = session.GetOutputNameAllocated(0, alloc);
    const char* in_names[]  = {in_name.get()};
    const char* out_names[] = {out_name.get()};

    std::vector<int64_t> shape = {1, 3, N, N};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value tensor = Ort::Value::CreateTensor<float>(
        mem, input.data(), input.size(), shape.data(), shape.size());

    auto outputs = session.Run(Ort::RunOptions{nullptr},
                               in_names, &tensor, 1,
                               out_names, 1);
    const float* out_data = outputs[0].GetTensorData<float>();

    // === 4. Postprocess: output mask -> normalize -> resize to original ===
    cv::Mat mask(N, N, CV_32FC1, const_cast<float*>(out_data));
    double lo, hi;
    cv::minMaxLoc(mask, &lo, &hi);
    cv::Mat norm = (hi - lo > 1e-6) ? (mask - lo) / (hi - lo)
                                    : cv::Mat::zeros(mask.size(), CV_32FC1);

    cv::Mat alpha;
    norm.convertTo(alpha, CV_8UC1, 255.0);
    cv::resize(alpha, alpha, img.size());

    // === 5. Combine image + mask into RGBA PNG ===
    cv::Mat bgra;
    cv::cvtColor(img, bgra, cv::COLOR_BGR2BGRA);
    std::vector<cv::Mat> ch(4);
    cv::split(bgra, ch);
    ch[3] = alpha;  // replace alpha channel with the mask
    cv::merge(ch, bgra);

    if (!cv::imwrite(out_path, bgra)) {
        std::cerr << "Failed to write: " << out_path << "\n";
        return 1;
    }
    std::cout << "Saved " << out_path << "\n";
    return 0;
}