#include "PCDReader.h"

#include <fstream>
#include <sstream>
#include <cmath>
#include <cctype>


// ==================================================
// Check PCD extension
// ==================================================

bool isPCDFile(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();

    for (char& character : extension)
    {
        character = static_cast<char>(
            std::tolower(static_cast<unsigned char>(character))
        );
    }

    return extension == ".pcd";
}


// ==================================================
// Read ASCII PCD file
// ==================================================

bool readPCD(
    const std::filesystem::path& inputFile,
    std::vector<cv::Point3f>& points,
    std::string& error)
{
    // ==================================================
    // Step 1. Open input PCD file
    // ==================================================

    points.clear();
    error.clear();

    std::ifstream file(inputFile);

    if (!file.is_open())
    {
        error = "Cannot open PCD file.";
        return false;
    }


    // ==================================================
    // Step 2. Read the PCD header
    // ==================================================

    std::string line;
    bool dataFound = false;

    while (std::getline(file, line))
    {
        if (line.find("DATA ascii") != std::string::npos)
        {
            dataFound = true;
            break;
        }
    }

    if (!dataFound)
    {
        error = "ASCII PCD data not found.";
        return false;
    }


    // ==================================================
    // Step 3. Read the 3D points
    // ==================================================

    while (std::getline(file, line))
    {
        std::istringstream stream(line);

        float x, y, z;

        if (!(stream >> x >> y >> z))
        {
            continue;
        }

        bool validX = std::isfinite(x);
        bool validY = std::isfinite(y);
        bool validZ = std::isfinite(z) && z > 0;

        if (validX && validY && validZ)
        {
            points.push_back(cv::Point3f(x, y, z));
        }
    }


    // ==================================================
    // Step 4. Validate loaded points
    // ==================================================

    if (points.empty())
    {
        error = "No valid points found.";
        return false;
    }

    return true;
}