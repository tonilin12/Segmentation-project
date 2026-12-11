#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <vector>


// ==================================================
// RGB color representation
// ==================================================

struct RGBColor
{
    int red = 120;
    int green = 120;
    int blue = 120;
};


// ==================================================
// Generate colors for all detected planes
// ==================================================

std::vector<RGBColor> createPlaneColors(int planeCount);


// ==================================================
// Export colored point cloud to ASCII PLY
// ==================================================

bool writeColoredPLY(
    const std::filesystem::path& filename,
    const std::vector<cv::Point3f>& points,
    const std::vector<unsigned char>& sphereMask,
    const std::vector<int>& planeLabels,
    const std::vector<RGBColor>& planeColors
);