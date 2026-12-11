#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <vector>
#include <string>


// ==================================================
// Check whether a file has the .pcd extension
// ==================================================

bool isPCDFile(
    const std::filesystem::path& path
);


// ==================================================
// Read valid 3D points from an ASCII PCD file
// ==================================================

bool readPCD(
    const std::filesystem::path& inputFile,
    std::vector<cv::Point3f>& points,
    std::string& error
);