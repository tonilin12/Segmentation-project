    #include <opencv2/core.hpp>

    #include "PCDReader/PCDReader.h"
    #include "SphereDetection/SphereDetection.h"
    #include "PlaneDetection/PlaneDetection.h"
    #include "PLYWriter/PLYWriter.h"

    #include <iostream>
    #include <vector>
    #include <filesystem>
    #include <string>
    #include <exception>
    #include <algorithm>
    #include <thread>
    #include <atomic>
    #include <mutex>

    namespace fs = std::filesystem;


    // ==================================================
    // Multithreading configuration
    // ==================================================

    const unsigned int maxParallel = 2;


    // ==================================================
    // Process one PCD file
    // ==================================================

    bool processFile(
        const fs::path& inputFile,
        const fs::path& outputFile,
        std::string& error)
    {
        try
        {
            // ==================================================
            // Step 1. Read original PCD file
            // ==================================================

            std::vector<cv::Point3f> points;

            if (!readPCD(inputFile, points, error))
            {
                return false;
            }

            if (points.empty())
            {
                error = "Input point cloud is empty.";
                return false;
            }


            // ==================================================
            // Step 2. Detect sphere
            // ==================================================

            SphereResult sphere = detectSphere(points);

            if (sphere.mask.size() != points.size())
            {
                error = "Invalid sphere mask.";
                return false;
            }


            // ==================================================
            // Step 3. Remove detected sphere points
            // ==================================================

            // Keep only the points that do not belong
            // to the detected sphere.
            //
            // originalIndices stores their original positions
            // so that plane labels can later be restored.

            std::vector<cv::Point3f> remainingPoints;
            std::vector<int> originalIndices;

            remainingPoints.reserve(points.size());
            originalIndices.reserve(points.size());

            for (size_t i = 0; i < points.size(); ++i)
            {
                // Skip sphere points entirely.
                if (sphere.mask[i] != 0)
                {
                    continue;
                }

                remainingPoints.push_back(points[i]);

                originalIndices.push_back(
                    static_cast<int>(i)
                );
            }


            // ==================================================
            // Step 4. Configure multi-model plane detection
            // ==================================================

            PlaneDetectionOptions options;

            options.thresholdRatio = 0.003;
            options.minimumFraction = 0.01;
            options.minimumPoints = 150;
            options.maxIterations = 1500;

            options.verbose = false;


            // ==================================================
            // Step 5. Detect planes on remaining points ONLY
            // ==================================================

            // These labels refer to the original point cloud.
            // All points start as unclassified.

            std::vector<int> planeLabels(
                points.size(), -1
            );

            int planeCount = 0;

            if (remainingPoints.size() >= 3)
            {
                // All sphere points have already been removed.
                // Therefore, the new sphere mask contains
                // only zeros.

                std::vector<unsigned char> emptySphereMask(
                    remainingPoints.size(), 0
                );

                // Run multi-model plane RANSAC only on
                // the reduced point cloud.

                PlaneResult remainingPlanes = detectPlanes(
                    remainingPoints,
                    emptySphereMask,
                    options
                );

                if (remainingPlanes.labels.size() !=
                    remainingPoints.size())
                {
                    error = "Invalid plane segmentation labels.";
                    return false;
                }

                if (remainingPlanes.planeCount < 0)
                {
                    error = "Invalid number of detected planes.";
                    return false;
                }

                planeCount = remainingPlanes.planeCount;


                // ==================================================
                // Step 6. Restore original point indices
                // ==================================================

                for (size_t i = 0;
                     i < remainingPoints.size();
                     ++i)
                {
                    int originalIndex = originalIndices[i];

                    int planeId = remainingPlanes.labels[i];

                    if (planeId < -1 || planeId >= planeCount)
                    {
                        error = "Invalid plane label.";
                        return false;
                    }

                    planeLabels[originalIndex] = planeId;
                }
            }

            // Sphere points remain -1 in planeLabels.
            //
            // However, they remain marked in sphere.mask.
            // The PLY writer can therefore color them
            // separately from the detected planes.


            // ==================================================
            // Step 7. Generate distinct plane colors
            // ==================================================

            std::vector<RGBColor> planeColors =
                createPlaneColors(planeCount);


            // ==================================================
            // Step 8. Export colored PLY file
            // ==================================================

            // Export the ORIGINAL point cloud, not the
            // reduced one.
            //
            // This preserves:
            // - All sphere points
            // - All plane points
            // - All unclassified points

            bool exported = writeColoredPLY(
                outputFile,
                points,
                sphere.mask,
                planeLabels,
                planeColors
            );

            if (!exported)
            {
                error = "PLY export failed.";
                return false;
            }

            return true;
        }
        catch (const std::exception& exception)
        {
            error = exception.what();
            return false;
        }
    }


    // ==================================================
    // Store processing results
    // ==================================================

    struct FileResult
    {
        bool success = false;
        std::string error;
    };


    // ==================================================
    // Process all PCD files using multiple threads
    // ==================================================

    bool processFolder(
        const fs::path& inputFolder,
        const fs::path& outputFolder)
    {
        // ==================================================
        // Step 1. Create output folder
        // ==================================================

        fs::create_directories(outputFolder);


        // ==================================================
        // Step 2. Find PCD files
        // ==================================================

        std::vector<fs::path> files;

        for (const auto& entry :
             fs::directory_iterator(inputFolder))
        {
            if (entry.is_regular_file() &&
                isPCDFile(entry.path()))
            {
                files.push_back(entry.path());
            }
        }

        std::sort(files.begin(), files.end());

        if (files.empty())
        {
            std::cerr << "No PCD files found in: "
                      << inputFolder << "\n";

            return false;
        }


        // ==================================================
        // Step 3. Prepare multithreading
        // ==================================================

        std::vector<FileResult> results(files.size());

        std::atomic<size_t> nextFileIndex(0);

        size_t completedFiles = 0;

        std::mutex printMutex;

        size_t threadCount = std::min(
            static_cast<size_t>(maxParallel),
            files.size()
        );

        std::vector<std::thread> workers;

        workers.reserve(threadCount);

        std::cout << "Processing "
                  << files.size()
                  << " PCD files using "
                  << threadCount
                  << " threads."
                  << std::endl;


        // ==================================================
        // Step 4. Create worker threads
        // ==================================================

        for (size_t i = 0; i < threadCount; ++i)
        {
            workers.emplace_back([&]()
            {
                while (true)
                {
                    // Atomically obtain the next file index.
                    size_t index = nextFileIndex.fetch_add(1);

                    if (index >= files.size())
                    {
                        break;
                    }


                    // ==========================================
                    // Step 4.1. Prepare file paths
                    // ==========================================

                    const fs::path& inputFile = files[index];

                    std::string outputName =
                        inputFile.stem().string() +
                        "_segmented.ply";

                    fs::path outputFile =
                        outputFolder / outputName;


                    // ==========================================
                    // Step 4.2. Process point cloud
                    // ==========================================

                    std::string error;
                    bool success = false;

                    try
                    {
                        success = processFile(
                            inputFile,
                            outputFile,
                            error
                        );
                    }
                    catch (const std::exception& exception)
                    {
                        error = exception.what();
                    }


                    // ==========================================
                    // Step 4.3. Store result
                    // ==========================================

                    results[index].success = success;
                    results[index].error = error;


                    // ==========================================
                    // Step 4.4. Print progress
                    // ==========================================

                    {
                        std::lock_guard<std::mutex> lock(
                            printMutex
                        );

                        ++completedFiles;

                        if (success)
                        {
                            std::cout
                                << "[" << completedFiles
                                << "/" << files.size()
                                << "] Exported: "
                                << outputName
                                << std::endl;
                        }
                        else
                        {
                            std::cout
                                << "[" << completedFiles
                                << "/" << files.size()
                                << "] Failed: "
                                << inputFile.filename().string()
                                << " - "
                                << error
                                << std::endl;
                        }
                    }
                }
            });
        }


        // ==================================================
        // Step 5. Wait for worker threads
        // ==================================================

        for (std::thread& worker : workers)
        {
            worker.join();
        }


        // ==================================================
        // Step 6. Count successful and failed files
        // ==================================================

        int successfulFiles = 0;
        int failedFiles = 0;

        for (size_t i = 0; i < files.size(); ++i)
        {
            if (results[i].success)
            {
                ++successfulFiles;
            }
            else
            {
                ++failedFiles;
            }
        }


        // ==================================================
        // Step 7. Print summary
        // ==================================================

        std::cout << "\nProcessing completed.\n";

        std::cout << "Total files: "
                  << files.size() << "\n";

        std::cout << "Successful: "
                  << successfulFiles << "\n";

        std::cout << "Failed: "
                  << failedFiles << "\n";

        return failedFiles == 0;
    }


    // ==================================================
    // Main function - Command-line interface
    // ==================================================

    int main(int argc, char* argv[])
    {
        try
        {
            // ==================================================
            // Step 1. Validate command-line arguments
            // ==================================================

            if (argc != 3)
            {
                std::cerr
                    << "Usage:\n"
                    << argv[0]
                    << " <input_file.pcd> <output_file.ply>\n"
                    << argv[0]
                    << " <input_folder> <output_folder>\n";

                return 1;
            }


            // ==================================================
            // Step 2. Read input and output paths
            // ==================================================

            fs::path inputPath = argv[1];
            fs::path outputPath = argv[2];


            // ==================================================
            // Step 3. Validate input path
            // ==================================================

            if (!fs::exists(inputPath))
            {
                std::cerr << "Input path not found: "
                          << inputPath << "\n";

                return 1;
            }


            // ==================================================
            // Step 4. Process single PCD file
            // ==================================================

            if (fs::is_regular_file(inputPath))
            {
                if (!isPCDFile(inputPath))
                {
                    std::cerr
                        << "Input must be a PCD file.\n";

                    return 1;
                }

                if (outputPath.extension() != ".ply" ||
                    fs::is_directory(outputPath))
                {
                    std::cerr
                        << "Output must be a PLY file.\n";

                    return 1;
                }

                // Create the output directory if needed.
                fs::path outputFolder =
                    outputPath.parent_path();

                if (!outputFolder.empty())
                {
                    fs::create_directories(outputFolder);
                }

                std::string error;

                bool success = processFile(
                    inputPath,
                    outputPath,
                    error
                );

                if (success)
                {
                    std::cout
                        << "Exported: "
                        << outputPath.filename().string()
                        << "\n";

                    return 0;
                }

                std::cerr
                    << "Failed: "
                    << inputPath.filename().string()
                    << " - "
                    << error
                    << "\n";

                return 1;
            }


            // ==================================================
            // Step 5. Process folder using multiple threads
            // ==================================================

            if (fs::is_directory(inputPath))
            {
                if (fs::exists(outputPath) &&
                    !fs::is_directory(outputPath))
                {
                    std::cerr
                        << "Output must be a folder.\n";

                    return 1;
                }

                bool success = processFolder(
                    inputPath,
                    outputPath
                );

                return success ? 0 : 1;
            }


            // ==================================================
            // Step 6. Handle invalid input path
            // ==================================================

            std::cerr << "Invalid input path.\n";

            return 1;
        }
        catch (const std::exception& exception)
        {
            std::cerr << "Error: "
                      << exception.what()
                      << "\n";

            return 1;
        }
    }