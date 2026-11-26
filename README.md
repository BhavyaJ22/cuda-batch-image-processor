# CUDA Batch Image Processing Pipeline

A GPU-accelerated batch image processing tool written in CUDA C++ (following the Google C++ Style Guide). It processes 200 grayscale 512×512 PGM images in a single execution using a two-stage pipeline:
1. **5×5 Gaussian Blur** using `__constant__` memory for filter weights and **shared-memory tiling** with halo cells.
2. **3×3 Sobel Edge Detection** to extract gradient magnitudes.

## Build and Run
```bash
chmod +x run.sh
./run.sh
