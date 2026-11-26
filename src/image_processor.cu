// Copyright 2026. Batch CUDA Image Processing Pipeline.
// Follows Google C++ Style Guide.

#include <cuda_runtime.h>
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

constexpr int kBlockSize = 16;
constexpr int kGaussianRadius = 2;
constexpr int kTileWidth = kBlockSize + 2 * kGaussianRadius;

#define CUDA_CHECK(call)                                                  \
  do {                                                                    \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,    \
              cudaGetErrorString(err));                                   \
      exit(EXIT_FAILURE);                                                 \
    }                                                                     \
  } while (0)

__constant__ float kGaussianKernel[25] = {
    1.0f / 273,  4.0f / 273,  7.0f / 273,  4.0f / 273,  1.0f / 273,
    4.0f / 273, 16.0f / 273, 26.0f / 273, 16.0f / 273,  4.0f / 273,
    7.0f / 273, 26.0f / 273, 41.0f / 273, 26.0f / 273,  7.0f / 273,
    4.0f / 273, 16.0f / 273, 26.0f / 273, 16.0f / 273,  4.0f / 273,
    1.0f / 273,  4.0f / 273,  7.0f / 273,  4.0f / 273,  1.0f / 273};

__global__ void GaussianBlurKernel(const unsigned char* input,
                                   unsigned char* output, int width,
                                   int height) {
  __shared__ unsigned char tile[kTileWidth][kTileWidth];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int col = blockIdx.x * kBlockSize + tx;
  int row = blockIdx.y * kBlockSize + ty;

  for (int dy = ty; dy < kTileWidth; dy += kBlockSize) {
    for (int dx = tx; dx < kTileWidth; dx += kBlockSize) {
      int src_row = min(max(blockIdx.y * kBlockSize + dy - kGaussianRadius, 0),
                        height - 1);
      int src_col = min(max(blockIdx.x * kBlockSize + dx - kGaussianRadius, 0),
                        width - 1);
      tile[dy][dx] = input[src_row * width + src_col];
    }
  }
  __syncthreads();

  if (row < height && col < width) {
    float sum = 0.0f;
    for (int ky = -kGaussianRadius; ky <= kGaussianRadius; ++ky) {
      for (int kx = -kGaussianRadius; kx <= kGaussianRadius; ++kx) {
        float pixel =
            static_cast<float>(tile[ty + kGaussianRadius + ky]
                                   [tx + kGaussianRadius + kx]);
        float weight = kGaussianKernel[(ky + kGaussianRadius) * 5 +
                                       (kx + kGaussianRadius)];
        sum += pixel * weight;
      }
    }
    output[row * width + col] =
        static_cast<unsigned char>(min(max(sum, 0.0f), 255.0f));
  }
}

__global__ void SobelEdgeKernel(const unsigned char* input,
                                unsigned char* output, int width, int height) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  int row = blockIdx.y * blockDim.y + threadIdx.y;

  if (row >= height || col >= width) return;

  if (row == 0 || row == height - 1 || col == 0 || col == width - 1) {
    output[row * width + col] = 0;
    return;
  }

  int gx = -input[(row - 1) * width + (col - 1)] +
           input[(row - 1) * width + (col + 1)] -
           2 * input[row * width + (col - 1)] +
           2 * input[row * width + (col + 1)] -
           input[(row + 1) * width + (col - 1)] +
           input[(row + 1) * width + (col + 1)];

  int gy = -input[(row - 1) * width + (col - 1)] -
           2 * input[(row - 1) * width + col] -
           input[(row - 1) * width + (col + 1)] +
           input[(row + 1) * width + (col - 1)] +
           2 * input[(row + 1) * width + col] +
           input[(row + 1) * width + (col + 1)];

  float mag = sqrtf(static_cast<float>(gx * gx + gy * gy));
  output[row * width + col] =
      static_cast<unsigned char>(min(max(mag, 0.0f), 255.0f));
}

bool LoadPgmImage(const std::string& path, std::vector<unsigned char>* data,
                  int* width, int* height) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  std::string magic;
  int max_val = 0;
  file >> magic >> *width >> *height >> max_val;
  file.get();

  if (magic != "P5" || *width <= 0 || *height <= 0) return false;

  data->resize(static_cast<size_t>(*width) * (*height));
  file.read(reinterpret_cast<char*>(data->data()), data->size());
  return file.good();
}

bool SavePgmImage(const std::string& path,
                  const std::vector<unsigned char>& data, int width,
                  int height) {
  std::ofstream file(path, std::ios::binary);
  if (!file.is_open()) return false;

  file << "P5\n" << width << " " << height << "\n255\n";
  file.write(reinterpret_cast<const char*>(data.data()), data.size());
  return file.good();
}

std::vector<std::string> ListPgmFiles(const std::string& dir_path) {
  std::vector<std::string> files;
  DIR* dir = opendir(dir_path.c_str());
  if (!dir) return files;

  struct dirent* entry = nullptr;
  while ((entry = readdir(dir)) != nullptr) {
    std::string name(entry->d_name);
    if (name.size() > 4 && name.substr(name.size() - 4) == ".pgm") {
      files.push_back(name);
    }
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

void PrintUsage(const char* prog_name) {
  printf("Usage: %s --input_dir <dir> --output_dir <dir> [--filter blur|sobel|both]\n",
         prog_name);
}

int main(int argc, char** argv) {
  std::string input_dir = "data/input";
  std::string output_dir = "output";
  std::string filter_mode = "both";

  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg == "--input_dir" && i + 1 < argc) {
      input_dir = argv[++i];
    } else if (arg == "--output_dir" && i + 1 < argc) {
      output_dir = argv[++i];
    } else if (arg == "--filter" && i + 1 < argc) {
      filter_mode = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    }
  }

  std::vector<std::string> files = ListPgmFiles(input_dir);
  if (files.empty()) {
    fprintf(stderr, "No .pgm files found in %s\n", input_dir.c_str());
    return EXIT_FAILURE;
  }

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU Device: %s (SMs: %d)\n", prop.name, prop.multiProcessorCount);
  printf("Processing %zu images from '%s' -> '%s' (filter: %s)\n",
         files.size(), input_dir.c_str(), output_dir.c_str(),
         filter_mode.c_str());

  cudaEvent_t start_event, stop_event;
  CUDA_CHECK(cudaEventCreate(&start_event));
  CUDA_CHECK(cudaEventCreate(&stop_event));

  float total_kernel_ms = 0.0f;
  size_t total_pixels = 0;

  for (size_t idx = 0; idx < files.size(); ++idx) {
    std::string in_path = input_dir + "/" + files[idx];
    std::string out_path = output_dir + "/processed_" + files[idx];

    std::vector<unsigned char> h_in;
    int width = 0, height = 0;
    if (!LoadPgmImage(in_path, &h_in, &width, &height)) {
      fprintf(stderr, "Skipping unreadable file: %s\n", in_path.c_str());
      continue;
    }

    size_t num_bytes = static_cast<size_t>(width) * height;
    std::vector<unsigned char> h_out(num_bytes);

    unsigned char *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, num_bytes));
    CUDA_CHECK(cudaMalloc(&d_mid, num_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, num_bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), num_bytes, cudaMemcpyHostToDevice));

    dim3 block(kBlockSize, kBlockSize);
    dim3 grid((width + kBlockSize - 1) / kBlockSize,
              (height + kBlockSize - 1) / kBlockSize);

    CUDA_CHECK(cudaEventRecord(start_event));
    if (filter_mode == "blur") {
      GaussianBlurKernel<<<grid, block>>>(d_in, d_out, width, height);
    } else if (filter_mode == "sobel") {
      SobelEdgeKernel<<<grid, block>>>(d_in, d_out, width, height);
    } else {
      GaussianBlurKernel<<<grid, block>>>(d_in, d_mid, width, height);
      SobelEdgeKernel<<<grid, block>>>(d_mid, d_out, width, height);
    }
    CUDA_CHECK(cudaEventRecord(stop_event));
    CUDA_CHECK(cudaEventSynchronize(stop_event));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start_event, stop_event));
    total_kernel_ms += elapsed_ms;
    total_pixels += num_bytes;

    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, num_bytes, cudaMemcpyDeviceToHost));
    SavePgmImage(out_path, h_out, width, height);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_mid));
    CUDA_CHECK(cudaFree(d_out));

    if ((idx + 1) % 25 == 0 || idx + 1 == files.size()) {
      printf("[%3zu/%zu] %s (%dx%d) | Kernel time: %.3f ms\n", idx + 1,
             files.size(), files[idx].c_str(), width, height, elapsed_ms);
    }
  }

  double mpixels_per_sec =
      (static_cast<double>(total_pixels) / 1e6) / (total_kernel_ms / 1000.0);
  printf("\n=== Batch Summary ===\n");
  printf("Total Images Processed: %zu\n", files.size());
  printf("Total Pixels Processed: %zu\n", total_pixels);
  printf("Total GPU Kernel Time:  %.3f ms\n", total_kernel_ms);
  printf("GPU Throughput:         %.2f MPixels/sec\n", mpixels_per_sec);

  CUDA_CHECK(cudaEventDestroy(start_event));
  CUDA_CHECK(cudaEventDestroy(stop_event));
  return 0;
}
