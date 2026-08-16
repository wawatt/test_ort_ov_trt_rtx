#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <onnxruntime_cxx_api.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr char kRtxEpName[] = "NvTensorRTRTX";
constexpr char kOpenVinoEpName[] = "OpenVINOExecutionProvider";

struct Options {
  fs::path model = "../ltdetrv2_seg_m_coco/model.onnx";
  std::optional<fs::path> image;
  bool compile_ep_context = false;
  int warmup = 1;
  int runs = 10;
  std::string ep = "rtx";
  bool disable_cuda_graph = false;
};

void PrintUsage(const char* program) {
  std::cout << "Usage: " << program << " [options]\n"
            << "  --model <path>   ONNX model path (default: ../ltdetrv2_seg_m_coco/model.onnx)\n"
            << "  --image <path>   Optional input image; a zero image is used when omitted\n"
            << "  --compile-ep-context  Compile the input ONNX to an EP context model before running\n"
            << "  --ep <name>      Execution provider: rtx (default), cpu, openvino\n"
            << "  --warmup <n>     Number of warm-up inferences (default: 1)\n"
            << "  --runs <n>       Number of timed inferences (default: 10)\n"
            << "  --no-cuda-graph  Disable TensorRT-RTX CUDA Graph for diagnosis\n"
            << "  --help           Show this message\n";
}

int ParsePositiveInt(const std::string& text, const char* option) {
  try {
    const int value = std::stoi(text);
    if (value < 0) throw std::invalid_argument("negative");
    return value;
  } catch (const std::exception&) {
    throw std::runtime_error(std::string(option) + " must be a non-negative integer");
  }
}

Options ParseOptions(int argc, char* argv[]) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const auto next = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error(arg + " requires a value");
      return argv[i];
    };
    if (arg == "--model") options.model = next();
    else if (arg == "--image") options.image = next();
    else if (arg == "--compile-ep-context") options.compile_ep_context = true;
    else if (arg == "--ep") options.ep = next();
    else if (arg == "--warmup") options.warmup = ParsePositiveInt(next(), "--warmup");
    else if (arg == "--runs") options.runs = ParsePositiveInt(next(), "--runs");
    else if (arg == "--no-cuda-graph") options.disable_cuda_graph = true;
    else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      std::exit(EXIT_SUCCESS);
    } else {
      throw std::runtime_error("unknown option: " + arg);
    }
  }
  if (options.runs == 0) throw std::runtime_error("--runs must be greater than zero");
  if (options.ep != "rtx" && options.ep != "cpu" && options.ep != "openvino") {
    throw std::runtime_error("unknown --ep value: " + options.ep + " (expected: rtx, cpu, openvino)");
  }
  if (options.ep != "rtx" && options.compile_ep_context) {
    throw std::runtime_error("--compile-ep-context is only supported by NvTensorRTRTX");
  }
  if (options.ep != "rtx" && options.disable_cuda_graph) {
    throw std::runtime_error("--no-cuda-graph is only supported by NvTensorRTRTX");
  }
  return options;
}

void SaveDetections(const std::vector<Ort::Value>& outputs, const fs::path& output_path) {
  const Ort::Value* labels = nullptr;
  const Ort::Value* boxes = nullptr;
  const Ort::Value* scores = nullptr;
  size_t detection_count = 0;
  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && shape.size() == 2) {
      labels = &output;
      detection_count = static_cast<size_t>(shape[1]);
    } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
               shape.size() == 3 && shape[2] == 4) {
      boxes = &output;
    } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && shape.size() == 2) {
      scores = &output;
    }
  }
  if (!labels || !boxes || !scores || detection_count == 0) {
    throw std::runtime_error("cannot identify labels, boxes and scores outputs for CSV export");
  }

  if (!output_path.parent_path().empty()) fs::create_directories(output_path.parent_path());
  std::ofstream output_file(output_path);
  if (!output_file) throw std::runtime_error("cannot write detections CSV: " + output_path.string());
  output_file << "index,label,score,x1,y1,x2,y2\n";
  const int64_t* label_values = labels->GetTensorData<int64_t>();
  const float* box_values = boxes->GetTensorData<float>();
  const float* score_values = scores->GetTensorData<float>();
  output_file << std::fixed << std::setprecision(6);
  for (size_t i = 0; i < detection_count; ++i) {
    const float* box = box_values + i * 4;
    output_file << i << ',' << label_values[i] << ',' << score_values[i] << ','
                << box[0] << ',' << box[1] << ',' << box[2] << ',' << box[3] << '\n';
  }
  std::cout << "Saved " << detection_count << " detections to: " << output_path << '\n';
}

void SaveDetectionOverlay(const std::vector<Ort::Value>& outputs, const fs::path& image_path,
                          const fs::path& output_path, int width, int height) {
  const Ort::Value* labels = nullptr;
  const Ort::Value* boxes = nullptr;
  const Ort::Value* scores = nullptr;
  size_t detection_count = 0;

  for (const auto& output : outputs) {
    const auto info = output.GetTensorTypeAndShapeInfo();
    const auto shape = info.GetShape();
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && shape.size() == 2) {
      labels = &output;
      detection_count = static_cast<size_t>(shape[1]);
    } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT &&
               shape.size() == 3 && shape[2] == 4) {
      boxes = &output;
    } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && shape.size() == 2) {
      scores = &output;
    }
  }
  if (!labels || !boxes || !scores || detection_count == 0) {
    throw std::runtime_error("cannot identify labels, boxes and scores outputs for overlay");
  }

  cv::Mat canvas = cv::imread(image_path.string(), cv::IMREAD_COLOR);
  if (canvas.empty()) throw std::runtime_error("cannot read image for overlay: " + image_path.string());
  cv::resize(canvas, canvas, cv::Size(width, height));

  const int64_t* label_values = labels->GetTensorData<int64_t>();
  const float* box_values = boxes->GetTensorData<float>();
  const float* score_values = scores->GetTensorData<float>();
  std::vector<std::pair<float, size_t>> ranked;
  for (size_t i = 0; i < detection_count; ++i) {
    if (score_values[i] >= 0.25F) ranked.emplace_back(score_values[i], i);
  }
  std::sort(ranked.begin(), ranked.end(), std::greater<>());
  for (const auto& [score, index] : ranked) {
    const float* box = box_values + index * 4;
    const int x1 = std::clamp(static_cast<int>(std::lround(box[0])), 0, width - 1);
    const int y1 = std::clamp(static_cast<int>(std::lround(box[1])), 0, height - 1);
    const int x2 = std::clamp(static_cast<int>(std::lround(box[2])), 0, width - 1);
    const int y2 = std::clamp(static_cast<int>(std::lround(box[3])), 0, height - 1);
    const int color_index = static_cast<int>(index % 255);
    const cv::Scalar color((37 * color_index) % 255, (17 * color_index + 120) % 255,
                           (83 * color_index + 40) % 255);
    cv::rectangle(canvas, cv::Point(x1, y1), cv::Point(x2, y2), color, 2);
    const std::string text = std::to_string(label_values[index]) + ": " +
                             cv::format("%.2f", score);
    cv::putText(canvas, text, cv::Point(x1, std::max(14, y1 - 4)), cv::FONT_HERSHEY_SIMPLEX,
                0.5, color, 2, cv::LINE_AA);
  }

  if (!output_path.parent_path().empty()) fs::create_directories(output_path.parent_path());
  if (!cv::imwrite(output_path.string(), canvas)) {
    throw std::runtime_error("cannot write overlay: " + output_path.string());
  }
  std::cout << "Saved " << ranked.size() << " detections to overlay: " << output_path << '\n';
}

std::string ShapeToString(const std::vector<int64_t>& shape) {
  std::string result = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) result += ", ";
    result += std::to_string(shape[i]);
  }
  return result + "]";
}

size_t ElementCount(std::vector<int64_t>& shape) {
  size_t count = 1;
  for (int64_t& dimension : shape) {
    // This executable uses batch=1 and a 640x640 image for symbolic dimensions.
    if (dimension < 0) dimension = 1;
    if (dimension == 0 || static_cast<uint64_t>(dimension) > std::numeric_limits<size_t>::max() / count) {
      throw std::runtime_error("invalid or excessively large tensor shape");
    }
    count *= static_cast<size_t>(dimension);
  }
  return count;
}

std::vector<float> MakeInput(std::vector<int64_t>& image_shape,
                             const std::optional<fs::path>& image_path) {
  const size_t element_count = ElementCount(image_shape);
  std::vector<float> input(element_count, 0.0F);

  if (!image_path) return input;
  if (image_shape.size() != 4 || image_shape[0] != 1 || image_shape[1] != 3) {
    throw std::runtime_error("--image currently requires a NCHW float32 input with shape [1, 3, H, W]");
  }

  const int height = static_cast<int>(image_shape[2]);
  const int width = static_cast<int>(image_shape[3]);
  if (height <= 0 || width <= 0) throw std::runtime_error("input image dimensions must be static and positive");

  cv::Mat image = cv::imread(image_path->string(), cv::IMREAD_COLOR);
  if (image.empty()) throw std::runtime_error("cannot read image: " + image_path->string());

  cv::resize(image, image, cv::Size(width, height));
  cv::cvtColor(image, image, cv::COLOR_BGR2RGB);
  image.convertTo(image, CV_32FC3, 1.0 / 255.0);

  const size_t plane = static_cast<size_t>(height) * width;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const cv::Vec3f pixel = image.at<cv::Vec3f>(y, x);
      for (int channel = 0; channel < 3; ++channel) {
        input[static_cast<size_t>(channel) * plane + static_cast<size_t>(y) * width + x] = pixel[channel];
      }
    }
  }
  return input;
}

std::vector<int64_t> MakeInt64Input(std::vector<int64_t>& shape, int image_height, int image_width) {
  std::vector<int64_t> input(ElementCount(shape), 0);
  // Models commonly use an [N, 2] "orig_target_sizes" input for post-processing.
  // Supplying the resized image dimensions makes this generic test usable for them.
  if (input.size() >= 2) {
    input[0] = image_height;
    input[1] = image_width;
  }
  return input;
}

bool EnableTensorRtRtx(Ort::Env& env, Ort::SessionOptions& session_options,
                       const fs::path& executable_path, bool disable_cuda_graph,
                       const fs::path& cache_dir) {
  const fs::path provider_path = executable_path.parent_path() / ORT_TRT_RTX_PROVIDER_DLL;
  if (!fs::exists(provider_path)) {
    std::cerr << "TensorRT-RTX provider DLL is missing: " << provider_path << '\n';
    return false;
  }

  env.RegisterExecutionProviderLibrary(kRtxEpName, provider_path.wstring());
  const auto ep_devices = env.GetEpDevices();
  std::cout << "Discovered EP devices:\n";
  for (const auto& device : ep_devices) {
    std::cout << "  " << device.EpName() << " (" << device.EpVendor() << ")\n";
  }

  std::vector<Ort::ConstEpDevice> rtx_devices;
  for (const auto& device : ep_devices) {
    if (std::string(device.EpName()) == kRtxEpName) rtx_devices.push_back(device);
  }
  if (rtx_devices.empty()) {
    std::cerr << "No " << kRtxEpName << " device is available.\n";
    return false;
  }

  // The V2 EP API selects the actual TensorRT-RTX device. CPU remains available
  // as ONNX Runtime's graph fallback for unsupported nodes.
  std::unordered_map<std::string, std::string> provider_options;
  if (disable_cuda_graph) provider_options.emplace("enable_cuda_graph", "0");
  const fs::path absolute_cache_path = fs::absolute(cache_dir);
  fs::create_directories(absolute_cache_path);
  provider_options.emplace("nv_runtime_cache_path", absolute_cache_path.string());
  std::cout << "TensorRT-RTX runtime cache: " << absolute_cache_path << '\n';
  session_options.AppendExecutionProvider_V2(env, rtx_devices, provider_options);
  std::cout << "Enabled " << kRtxEpName << ".\n";
  return true;
}

bool EnableOpenVinoIgpu(Ort::SessionOptions& session_options, const fs::path& cache_dir) {
  std::unordered_map<std::string, std::string> provider_options;
  provider_options.emplace("device_type", "GPU");
  provider_options.emplace("precision", "FP16");
  const fs::path absolute_cache_path = fs::absolute(cache_dir);
  fs::create_directories(absolute_cache_path);
  provider_options.emplace("cache_dir", absolute_cache_path.string());
  std::cout << "OpenVINO compiled-model cache: " << absolute_cache_path << '\n';
  session_options.AppendExecutionProvider_OpenVINO_V2(provider_options);
  std::cout << "Enabled " << kOpenVinoEpName << " (device_type=GPU, precision=FP16).\n";
  return true;
}

void PrintOutputSummary(const std::vector<Ort::Value>& outputs) {
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto info = outputs[i].GetTensorTypeAndShapeInfo();
    std::cout << "Output " << i << ": type=" << info.GetElementType()
              << ", shape=" << ShapeToString(info.GetShape());
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      const float* values = outputs[i].GetTensorData<float>();
      const size_t count = std::min<size_t>(info.GetElementCount(), 8);
      std::cout << ", first values=";
      for (size_t j = 0; j < count; ++j) std::cout << (j == 0 ? "[" : ", ") << values[j];
      std::cout << "]";
    }
    std::cout << '\n';
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    const Options options = ParseOptions(argc, argv);
    const fs::path model_path = fs::absolute(options.model);
    if (!fs::exists(model_path)) throw std::runtime_error("model does not exist: " + model_path.string());

    std::cout << "Model: " << model_path << '\n';
    std::cout << "Available providers:";
    for (const auto& provider : Ort::GetAvailableProviders()) std::cout << ' ' << provider;
    std::cout << "\n";

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "trt_rtx_test");
    Ort::SessionOptions session_options;
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    const fs::path executable_path = fs::absolute(argv[0]);
    const fs::path cache_dir = executable_path.parent_path() / "cache";
    bool using_rtx = false;
    bool using_openvino = false;
    if (options.ep == "openvino") {
      try {
        using_openvino = EnableOpenVinoIgpu(session_options, cache_dir / "ov");
      } catch (const Ort::Exception& exception) {
        std::cerr << "OpenVINO Intel GPU initialization failed: " << exception.what() << '\n';
      }
    } else if (options.ep == "rtx") {
      try {
        using_rtx = EnableTensorRtRtx(env, session_options, executable_path, options.disable_cuda_graph,
                                      cache_dir / "trt");
      } catch (const Ort::Exception& exception) {
        std::cerr << "TensorRT-RTX initialization failed: " << exception.what() << '\n';
      }
    }
    if (!using_rtx && !using_openvino) std::cout << "Using ONNX Runtime CPU fallback.\n";

    fs::path session_model_path = model_path;
    if (options.compile_ep_context) {
      if (!using_rtx) throw std::runtime_error("--compile-ep-context requires NvTensorRTRTX");
      const fs::path context_path = fs::absolute(cache_dir / "trt" / "model.ctx.onnx");
      if (!context_path.parent_path().empty()) fs::create_directories(context_path.parent_path());
      Ort::ModelCompilationOptions compilation_options(env, session_options);
      compilation_options.SetInputModelPath(model_path.wstring().c_str());
      compilation_options.SetOutputModelPath(context_path.wstring().c_str());
      const Ort::Status status = Ort::CompileModel(env, compilation_options);
      if (!status.IsOK()) {
        throw std::runtime_error("EP context compilation failed: " + std::string(status.GetErrorMessage()));
      }
      session_model_path = context_path;
      std::cout << "Compiled EP context model: " << context_path << '\n';
    }

    Ort::Session session(env, session_model_path.wstring().c_str(), session_options);
    const size_t input_count = session.GetInputCount();
    const auto input_names_owned = session.GetInputNames();
    std::vector<const char*> input_names;
    input_names.reserve(input_names_owned.size());
    for (const auto& input_name : input_names_owned) input_names.push_back(input_name.c_str());

    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::vector<float>> float_buffers;
    std::vector<std::vector<int64_t>> int64_buffers;
    std::vector<Ort::Value> input_tensors;
    float_buffers.reserve(input_count);
    int64_buffers.reserve(input_count);
    input_tensors.reserve(input_count);

    int image_height = 640;
    int image_width = 640;
    for (size_t i = 0; i < input_count; ++i) {
      auto input_info = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
      auto input_shape = input_info.GetShape();
      const auto element_type = input_info.GetElementType();
      if (i == 0 && element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT && input_shape.size() == 4) {
        if (input_shape[2] < 0) input_shape[2] = 640;
        if (input_shape[3] < 0) input_shape[3] = 640;
        image_height = static_cast<int>(input_shape[2]);
        image_width = static_cast<int>(input_shape[3]);
      }
      std::cout << "Input " << i << " (" << input_names_owned[i] << "): type=" << element_type
                << ", shape=" << ShapeToString(input_shape) << '\n';

      if (element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        if (i == 0) float_buffers.push_back(MakeInput(input_shape, options.image));
        else float_buffers.emplace_back(ElementCount(input_shape), 0.0F);
        auto& buffer = float_buffers.back();
        input_tensors.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info, buffer.data(), buffer.size(), input_shape.data(), input_shape.size()));
      } else if (element_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        int64_buffers.push_back(MakeInt64Input(input_shape, image_height, image_width));
        auto& buffer = int64_buffers.back();
        input_tensors.emplace_back(Ort::Value::CreateTensor<int64_t>(
            memory_info, buffer.data(), buffer.size(), input_shape.data(), input_shape.size()));
      } else {
        throw std::runtime_error("unsupported input element type for '" + input_names_owned[i] + "'");
      }
    }

    const auto output_names_owned = session.GetOutputNames();
    std::vector<const char*> output_names;
    output_names.reserve(output_names_owned.size());
    for (const auto& output_name : output_names_owned) output_names.push_back(output_name.c_str());

    const auto run = [&]() {
      return session.Run(Ort::RunOptions{nullptr}, input_names.data(), input_tensors.data(), input_tensors.size(),
                         output_names.data(), output_names.size());
    };
    for (int i = 0; i < options.warmup; ++i) (void)run();

    std::vector<Ort::Value> outputs;
    const auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < options.runs; ++i) outputs = run();
    const auto end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(end - begin).count();

    std::cout << std::fixed << std::setprecision(3)
              << "Average inference time: " << total_ms / options.runs << " ms ("
              << options.runs << " runs, "
              << (using_rtx ? kRtxEpName : (using_openvino ? kOpenVinoEpName : "CPUExecutionProvider"))
              << ")\n";
    PrintOutputSummary(outputs);
    if (options.image) {
      const std::string suffix = using_rtx ? "rtx" : (using_openvino ? "openvino" : "cpu");
      const fs::path base = executable_path.parent_path() /
          (options.image->stem().string() + "_" + suffix);
      SaveDetections(outputs, base.string() + ".csv");
      SaveDetectionOverlay(outputs, *options.image, base.string() + options.image->extension().string(),
                           image_width, image_height);
    }
    return EXIT_SUCCESS;
  } catch (const Ort::Exception& exception) {
    std::cerr << "ONNX Runtime error: " << exception.what() << '\n';
  } catch (const std::exception& exception) {
    std::cerr << "Error: " << exception.what() << '\n';
  }
  return EXIT_FAILURE;
}
