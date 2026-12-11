#pragma once

#include <opencv2/core.hpp>
#include <vector>

// ==================================================
// Sphere detection result
// ==================================================

struct SphereResult
{
    bool found = false;

    cv::Point3f center = cv::Point3f(0, 0, 0);
    float radius = 0.0f;

    int pointCount = 0;

    // 1 = sphere point, 0 = other point
    std::vector<unsigned char> mask;
};

// ==================================================
// Function declaration
// ==================================================

SphereResult detectSphere(
    const std::vector<cv::Point3f>& points
);