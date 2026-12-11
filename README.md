# 3D Point Cloud Segmentation

A C++20 command-line program that detects one sphere and multiple planes in 3D point clouds using RANSAC. It reads ASCII PCD files and saves the results as colored PLY files. The program uses OpenCV, with the segmentation algorithms implemented from scratch without PCL or Open3D.
## Requirements

- CMake 3.21+
- C++20-compatible compiler
- OpenCV (`core`)
- vcpkg (optional, for dependency management)

## Build

Configure and compile with CMake:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

If using vcpkg, supply its CMake toolchain file when configuring the project.

## Run

The application accepts exactly **two arguments** and supports two modes:

**Single PCD file:**

```text
project00 <input_file.pcd> <output_file.ply>
```

**Entire input folder:**

```text
project00 <input_folder> <output_folder>
```

For example, on Windows (from the project directory):

```powershell
.\build\project00.exe .\input\Frame15439.pcd .\output\Frame15439_segmented.ply
.\build\project00.exe .\input .\output
```

Folder mode processes `.pcd` files directly inside the input folder using up to **2 worker threads**, creates `<filename>_segmented.ply` for each file, and reports results as files finish. It continues processing if an individual file fails.

## Input and Output

- **Input:** ASCII PCD (`DATA ascii`) with `x y z` as the first three fields; invalid coordinates and `z <= 0` are skipped.
- **Output:** Colored PLY with 3D coordinates and RGB values.
- **Colors:** Yellow = sphere; different colors = planes; gray = unclassified points.

## Project Structure

- `main.cpp` — single-file and multithreaded folder execution
- `PCDReader/` — PCD loading and validation
- `SphereDetection/` — sphere detection
- `PlaneDetection/` — multiple-plane detection
- `PLYWriter/` — colored PLY export
- `CMakeLists.txt`, `vcpkg.json` — build and dependency configuration
