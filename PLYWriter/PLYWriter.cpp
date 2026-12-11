#include "PLYWriter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <vector>


namespace
{
    // ==================================================
    // Color representations
    // ==================================================

    struct LabColor
    {
        double L = 0.0;
        double a = 0.0;
        double b = 0.0;
    };

    struct ColorCandidate
    {
        RGBColor rgb;
        LabColor lab;
    };


    // ==================================================
    // Step 1. Convert HSV to RGB
    // ==================================================

    RGBColor hsvToRGB(
        double hue,
        double saturation,
        double value)
    {
        double C = value * saturation;

        double X = C * (
            1.0 - std::abs(std::fmod(hue / 60.0, 2.0) - 1.0)
        );

        double m = value - C;

        double r = 0.0;
        double g = 0.0;
        double b = 0.0;

        if (hue < 60.0)
        {
            r = C;
            g = X;
        }
        else if (hue < 120.0)
        {
            r = X;
            g = C;
        }
        else if (hue < 180.0)
        {
            g = C;
            b = X;
        }
        else if (hue < 240.0)
        {
            g = X;
            b = C;
        }
        else if (hue < 300.0)
        {
            r = X;
            b = C;
        }
        else
        {
            r = C;
            b = X;
        }

        return {
            static_cast<int>(std::round((r + m) * 255.0)),
            static_cast<int>(std::round((g + m) * 255.0)),
            static_cast<int>(std::round((b + m) * 255.0))
        };
    }


    // ==================================================
    // Step 2. Convert sRGB channel to linear RGB
    // ==================================================

    double linearizeRGB(int channel)
    {
        double value = channel / 255.0;

        if (value <= 0.04045)
        {
            return value / 12.92;
        }

        return std::pow(
            (value + 0.055) / 1.055,
            2.4
        );
    }


    // ==================================================
    // Step 3. Helper for CIELAB conversion
    // ==================================================

    double labFunction(double value)
    {
        const double delta = 6.0 / 29.0;

        if (value > delta * delta * delta)
        {
            return std::cbrt(value);
        }

        return value / (3.0 * delta * delta)
             + 4.0 / 29.0;
    }


    // ==================================================
    // Step 4. Convert RGB to CIELAB
    // ==================================================

    LabColor rgbToLab(const RGBColor& color)
    {
        // Convert sRGB to linear RGB
        double r = linearizeRGB(color.red);
        double g = linearizeRGB(color.green);
        double b = linearizeRGB(color.blue);

        // Convert linear RGB to XYZ (D65)
        double X =
            0.4124564 * r +
            0.3575761 * g +
            0.1804375 * b;

        double Y =
            0.2126729 * r +
            0.7151522 * g +
            0.0721750 * b;

        double Z =
            0.0193339 * r +
            0.1191920 * g +
            0.9503041 * b;

        // Normalize using the D65 reference white
        double fx = labFunction(X / 0.95047);
        double fy = labFunction(Y);
        double fz = labFunction(Z / 1.08883);

        LabColor lab;

        lab.L = 116.0 * fy - 16.0;
        lab.a = 500.0 * (fx - fy);
        lab.b = 200.0 * (fy - fz);

        return lab;
    }


    // ==================================================
    // Step 5. Calculate perceptual color distance
    // ==================================================

    double colorDistanceSquared(
        const LabColor& first,
        const LabColor& second)
    {
        double dL = first.L - second.L;
        double da = first.a - second.a;
        double db = first.b - second.b;

        return dL * dL + da * da + db * db;
    }


    // ==================================================
    // Step 6. Encode RGB as one integer
    // ==================================================

    std::uint32_t colorCode(const RGBColor& color)
    {
        return
            (static_cast<std::uint32_t>(color.red) << 16) |
            (static_cast<std::uint32_t>(color.green) << 8) |
            static_cast<std::uint32_t>(color.blue);
    }
}


// ==================================================
// Step 7. Generate visually distinct plane colors
// ==================================================

std::vector<RGBColor> createPlaneColors(int planeCount)
{
    std::vector<RGBColor> colors;

    if (planeCount <= 0)
    {
        return colors;
    }

    colors.reserve(planeCount);


    // ==================================================
    // 7.1. Generate candidate colors
    // ==================================================

    std::vector<ColorCandidate> candidates;

    // Different saturation and brightness levels
    const double saturations[] = {0.75, 0.90, 1.00};
    const double brightnessLevels[] = {0.75, 0.90, 1.00};

    // Generate HSV colors throughout the color wheel
    for (int hue = 0; hue < 360; hue += 5)
    {
        // Reserve the yellow hue region for the sphere
        if (hue >= 35 && hue <= 80)
        {
            continue;
        }

        for (double saturation : saturations)
        {
            for (double brightness : brightnessLevels)
            {
                RGBColor rgb = hsvToRGB(
                    static_cast<double>(hue),
                    saturation,
                    brightness
                );

                LabColor lab = rgbToLab(rgb);

                // Exclude colors that are too dark
                // or too light for convenient viewing
                if (lab.L < 40.0 || lab.L > 85.0)
                {
                    continue;
                }

                ColorCandidate candidate;

                candidate.rgb = rgb;
                candidate.lab = lab;

                candidates.push_back(candidate);
            }
        }
    }


    // ==================================================
    // 7.2. Reserve sphere and background colors
    // ==================================================

    std::set<std::uint32_t> usedColors;

    RGBColor sphereColor = {255, 255, 0};
    RGBColor backgroundColor = {120, 120, 120};

    usedColors.insert(colorCode(sphereColor));
    usedColors.insert(colorCode(backgroundColor));

    // Previously selected colors in perceptual space
    std::vector<LabColor> selectedLab;

    selectedLab.push_back(rgbToLab(sphereColor));
    selectedLab.push_back(rgbToLab(backgroundColor));


    // ==================================================
    // 7.3. Choose colors with maximum separation
    // ==================================================

    for (int i = 0; i < planeCount; i++)
    {
        double bestDistance = -1.0;
        int bestIndex = -1;

        // Examine all candidate colors
        for (size_t j = 0; j < candidates.size(); j++)
        {
            const ColorCandidate& candidate = candidates[j];

            // Never reuse the same RGB color
            if (usedColors.contains(colorCode(candidate.rgb)))
            {
                continue;
            }

            // Find how close this candidate is to
            // its nearest previously selected color
            double minimumDistance =
                std::numeric_limits<double>::max();

            for (const LabColor& selected : selectedLab)
            {
                double distance = colorDistanceSquared(
                    candidate.lab,
                    selected
                );

                minimumDistance = std::min(
                    minimumDistance,
                    distance
                );
            }

            // Prefer the candidate whose nearest
            // neighbor is as far away as possible
            if (minimumDistance > bestDistance)
            {
                bestDistance = minimumDistance;
                bestIndex = static_cast<int>(j);
            }
        }


        // ==================================================
        // 7.4. Save the best color
        // ==================================================

        RGBColor selectedColor;

        if (bestIndex >= 0)
        {
            selectedColor = candidates[bestIndex].rgb;
        }
        else
        {
            // Fallback for unusually large plane counts
            // when the candidate colors are exhausted
            std::uint32_t code =
                (static_cast<std::uint32_t>(i) * 2654435761u
                + 0x123456u) & 0xFFFFFFu;

            while (usedColors.contains(code))
            {
                code = (code + 1u) & 0xFFFFFFu;
            }

            selectedColor.red =
                static_cast<int>((code >> 16) & 255);

            selectedColor.green =
                static_cast<int>((code >> 8) & 255);

            selectedColor.blue =
                static_cast<int>(code & 255);
        }

        // Mark this RGB value as used
        usedColors.insert(colorCode(selectedColor));

        // Add its perceptual representation
        selectedLab.push_back(rgbToLab(selectedColor));

        // Store the final plane color
        colors.push_back(selectedColor);
    }

    return colors;
}


// ==================================================
// Step 8. Write colored point cloud to PLY
// ==================================================

bool writeColoredPLY(
    const std::filesystem::path& filename,
    const std::vector<cv::Point3f>& points,
    const std::vector<unsigned char>& sphereMask,
    const std::vector<int>& planeLabels,
    const std::vector<RGBColor>& planeColors)
{
    // ==============================================
    // 8.1. Validate input
    // ==============================================

    if (points.size() != sphereMask.size() ||
        points.size() != planeLabels.size())
    {
        std::cerr << "Point cloud and label sizes do not match.\n";
        return false;
    }

    for (int label : planeLabels)
    {
        if (label < -1 ||
            label >= static_cast<int>(planeColors.size()))
        {
            std::cerr << "Invalid plane label.\n";
            return false;
        }
    }


    // ==============================================
    // 8.2. Open output file
    // ==============================================

    std::ofstream file(filename);

    if (!file.is_open())
    {
        std::cerr << "Cannot create PLY file.\n";
        return false;
    }


    // ==============================================
    // 8.3. Write PLY header
    // ==============================================

    file << "ply\n";
    file << "format ascii 1.0\n";
    file << "comment Sphere and plane segmentation\n";

    file << "element vertex " << points.size() << "\n";

    file << "property float x\n";
    file << "property float y\n";
    file << "property float z\n";

    file << "property uchar red\n";
    file << "property uchar green\n";
    file << "property uchar blue\n";

    file << "end_header\n";

    file << std::setprecision(9);


    // ==============================================
    // 8.4. Write coordinates and RGB values
    // ==============================================

    for (size_t i = 0; i < points.size(); i++)
    {
        const cv::Point3f& point = points[i];

        // Default: gray
        RGBColor color = {120, 120, 120};

        // Detected plane
        if (planeLabels[i] >= 0)
        {
            color = planeColors[planeLabels[i]];
        }

        // Detected sphere: always yellow
        if (sphereMask[i] != 0)
        {
            color = {255, 255, 0};
        }

        file << point.x << " "
             << point.y << " "
             << point.z << " "
             << color.red << " "
             << color.green << " "
             << color.blue << "\n";
    }


    // ==============================================
    // 8.5. Close output file
    // ==============================================

    file.close();

    if (file.fail())
    {
        std::cerr << "Error while writing PLY file.\n";
        return false;
    }

    return true;
}