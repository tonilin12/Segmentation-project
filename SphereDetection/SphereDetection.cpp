#include "SphereDetection.h"

// ============================================================
// Sphere Detection
//
// Pipeline:
// 1. Preliminary plane removal (RANSAC + PCA)
// 2. Sphere detection (4-point RANSAC)
// 3. Linear least-squares sphere refinement
// 4. Adaptive inlier reassignment
// 5. Final sphere evaluation
//
// Preliminary planes improve sphere RANSAC sampling only.
// Final KNN/PCA normal validation has been removed.
// Original coordinates and point indices remain unchanged.
// ============================================================

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace
{
    using Vec3 = cv::Vec3d;

    constexpr double INITIAL_THRESHOLD_RATIO = 0.003;
    constexpr int MAX_REFINEMENT_ROUNDS = 6;

    // ========================================================
    // 0. Shared geometry and helper functions
    // ========================================================

    struct Sphere
    {
        Vec3 center{0.0, 0.0, 0.0};
        double radius = 0.0;
    };

    struct PrePlane
    {
        Vec3 normal{0.0, 0.0, 1.0};
        double d = 0.0;

        double distance(const cv::Point3f& p) const
        {
            return normal.dot(Vec3(p.x, p.y, p.z)) + d;
        }
    };

    Vec3 toVec(const cv::Point3f& p)
    {
        return {p.x, p.y, p.z};
    }

    bool validPoint(const cv::Point3f& p)
    {
        return std::isfinite(p.x) &&
               std::isfinite(p.y) &&
               std::isfinite(p.z);
    }

    // Adaptive RANSAC stopping bound.
    // Planes use 3 points; spheres use 4 points.
    int ransacLimit(int bestCount,
                    int totalCount,
                    int sampleSize,
                    int iteration,
                    int currentLimit)
    {
        constexpr double confidence = 0.99;

        const double ratio =
            static_cast<double>(bestCount) / totalCount;

        const double success = std::pow(ratio, sampleSize);

        if (success >= 1.0)
            return iteration + 1;

        if (success <= 0.0)
            return currentLimit;

        const double estimate = std::ceil(
            std::log1p(-confidence) /
            std::log1p(-success)
        );

        if (!std::isfinite(estimate) ||
            estimate >= currentLimit)
            return currentLimit;

        return std::max(
            iteration + 1,
            static_cast<int>(estimate)
        );
    }

    // ========================================================
    // 1. Preliminary plane detection
    // ========================================================

    // --------------------------------------------------------
    // 1.1. Fit a plane from three points
    // --------------------------------------------------------

    bool planeFromThree(const cv::Point3f& a,
                        const cv::Point3f& b,
                        const cv::Point3f& c,
                        double sceneSize,
                        PrePlane& plane)
    {
        Vec3 normal =
            (toVec(b) - toVec(a)).cross(
                toVec(c) - toVec(a)
            );

        const double length = cv::norm(normal);

        if (!std::isfinite(length) ||
            length < 1e-8 * sceneSize * sceneSize)
            return false;

        plane.normal = normal / length;
        plane.d = -plane.normal.dot(toVec(a));

        return std::isfinite(plane.d);
    }

    // --------------------------------------------------------
    // 1.2. Preliminary plane inlier evaluation
    // --------------------------------------------------------

    int countPlaneInliers(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        const PrePlane& plane,
        double threshold)
    {
        int count = 0;

        for (int id : ids)
        {
            if (std::abs(plane.distance(points[id])) <= threshold)
                ++count;
        }

        return count;
    }

    std::vector<int> planeInliers(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        const PrePlane& plane,
        double threshold)
    {
        std::vector<int> result;
        result.reserve(ids.size());

        for (int id : ids)
        {
            if (std::abs(plane.distance(points[id])) <= threshold)
                result.push_back(id);
        }

        return result;
    }

    // --------------------------------------------------------
    // 1.3. PCA refitting of preliminary planes
    // --------------------------------------------------------

    // PCA remains because it improves preliminary plane
    // estimates used to reduce sphere RANSAC sampling noise.
    bool refitPrePlane(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        PrePlane& plane)
    {
        if (ids.size() < 3)
            return false;

        cv::Mat data(
            static_cast<int>(ids.size()), 3, CV_64F
        );

        for (int i = 0; i < data.rows; ++i)
        {
            const Vec3 p = toVec(points[ids[i]]);

            for (int j = 0; j < 3; ++j)
                data.at<double>(i, j) = p[j];
        }

        const cv::PCA pca(
            data, cv::Mat(), cv::PCA::DATA_AS_ROW
        );

        Vec3 normal(
            pca.eigenvectors.at<double>(2, 0),
            pca.eigenvectors.at<double>(2, 1),
            pca.eigenvectors.at<double>(2, 2)
        );

        // Keep normal direction consistent.
        if (normal.dot(plane.normal) < 0.0)
            normal = -normal;

        const Vec3 mean(
            pca.mean.at<double>(0, 0),
            pca.mean.at<double>(0, 1),
            pca.mean.at<double>(0, 2)
        );

        plane.normal = normal;
        plane.d = -normal.dot(mean);

        return std::isfinite(plane.d);
    }

    // --------------------------------------------------------
    // 1.4. Preliminary plane RANSAC and peeling
    // --------------------------------------------------------

    // Remove large planar regions from sphere sampling.
    // This does not remove points from the original cloud.
    std::vector<int> removePreliminaryPlanes(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& all,
        double sceneSize)
    {
        constexpr int MAX_ITERATIONS = 350;

        const double threshold =
            sceneSize * INITIAL_THRESHOLD_RATIO;

        const int minPoints = std::max(
            350,
            static_cast<int>(0.06 * all.size())
        );

        std::vector<int> remaining = all;
        std::mt19937 rng(12345);

        while (static_cast<int>(remaining.size()) >= minPoints)
        {
            std::uniform_int_distribution<int> pick(
                0, static_cast<int>(remaining.size()) - 1
            );

            PrePlane best;
            int bestCount = 0;
            int iterations = MAX_ITERATIONS;

            // A. RANSAC hypothesis generation.
            for (int step = 0; step < iterations; ++step)
            {
                const int a = pick(rng);
                const int b = pick(rng);
                const int c = pick(rng);

                if (a == b || a == c || b == c)
                    continue;

                PrePlane candidate;

                if (!planeFromThree(
                        points[remaining[a]],
                        points[remaining[b]],
                        points[remaining[c]],
                        sceneSize,
                        candidate))
                    continue;

                const int count = countPlaneInliers(
                    points, remaining, candidate, threshold
                );

                if (count <= bestCount)
                    continue;

                best = candidate;
                bestCount = count;

                iterations = ransacLimit(
                    bestCount,
                    static_cast<int>(remaining.size()),
                    3,
                    step,
                    iterations
                );
            }

            if (bestCount < minPoints)
                break;

            // B. Refine the selected plane with PCA.
            auto inliers = planeInliers(
                points, remaining, best, threshold
            );

            PrePlane improved = best;

            if (refitPrePlane(points, inliers, improved))
            {
                auto next = planeInliers(
                    points, remaining, improved, threshold
                );

                if (next.size() >= 0.95 * inliers.size())
                {
                    best = improved;
                    inliers = std::move(next);
                }
            }

            if (static_cast<int>(inliers.size()) < minPoints)
                break;

            // C. Remove plane points from sampling candidates.
            std::vector<int> next;
            next.reserve(remaining.size());

            for (int id : remaining)
            {
                if (std::abs(best.distance(points[id])) > threshold)
                    next.push_back(id);
            }

            remaining.swap(next);
        }

        return remaining;
    }

    // ========================================================
    // 2. Sphere fitting and RANSAC
    // ========================================================

    // --------------------------------------------------------
    // 2.1. Algebraic linear least-squares sphere fitting
    // --------------------------------------------------------

    // The same fitting method is used for:
    // - Four-point RANSAC hypotheses
    // - Multi-point sphere refinement
    bool fitSphere(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        double sceneSize,
        Sphere& sphere)
    {
        if (ids.size() < 4 || sceneSize <= 0.0)
            return false;

        // A. Center the coordinates.
        Vec3 origin(0, 0, 0);

        for (int id : ids)
            origin += toVec(points[id]);

        origin /= static_cast<double>(ids.size());

        // B. Construct A * theta = b.
        cv::Mat A(
            static_cast<int>(ids.size()), 4, CV_64F
        );

        cv::Mat b(
            static_cast<int>(ids.size()), 1, CV_64F
        );

        for (int i = 0; i < A.rows; ++i)
        {
            const Vec3 p =
                (toVec(points[ids[i]]) - origin) / sceneSize;

            A.at<double>(i, 0) = 1.0;

            for (int j = 0; j < 3; ++j)
                A.at<double>(i, j + 1) = -2.0 * p[j];

            b.at<double>(i, 0) = -p.dot(p);
        }

        // C. Reject degenerate configurations.
        const cv::SVD svd(A, cv::SVD::NO_UV);

        const double largest = svd.w.at<double>(0);
        const double smallest = svd.w.at<double>(3);

        if (!std::isfinite(largest) ||
            !std::isfinite(smallest) ||
            largest <= 0.0 ||
            smallest <= largest * 1e-8)
            return false;

        // D. Solve the linear least-squares system.
        cv::Mat theta;

        if (!cv::solve(A, b, theta, cv::DECOMP_SVD))
            return false;

        const Vec3 localCenter(
            theta.at<double>(1),
            theta.at<double>(2),
            theta.at<double>(3)
        );

        const double radiusSquared =
            localCenter.dot(localCenter) -
            theta.at<double>(0);

        if (!std::isfinite(radiusSquared) ||
            radiusSquared <= 0.0)
            return false;

        // E. Restore original coordinate scale.
        sphere.center =
            origin + sceneSize * localCenter;

        sphere.radius =
            sceneSize * std::sqrt(radiusSquared);

        return std::isfinite(sphere.radius) &&
               std::isfinite(sphere.center[0]) &&
               std::isfinite(sphere.center[1]) &&
               std::isfinite(sphere.center[2]) &&
               validPoint(cv::Point3f(
                   static_cast<float>(sphere.center[0]),
                   static_cast<float>(sphere.center[1]),
                   static_cast<float>(sphere.center[2])
               )) &&
               sphere.radius >= 0.005 * sceneSize &&
               sphere.radius <= 0.25 * sceneSize;
    }

    // --------------------------------------------------------
    // 2.2. Sphere residuals and inlier evaluation
    // --------------------------------------------------------

    double sphereResidual(
        const cv::Point3f& p,
        const Sphere& sphere)
    {
        return cv::norm(toVec(p) - sphere.center) -
               sphere.radius;
    }

    int countSphereInliers(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        const Sphere& sphere,
        double threshold)
    {
        int count = 0;

        for (int id : ids)
        {
            if (std::abs(sphereResidual(points[id], sphere))
                <= threshold)
                ++count;
        }

        return count;
    }

    std::vector<int> sphereInliers(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        const Sphere& sphere,
        double threshold)
    {
        std::vector<int> result;
        result.reserve(ids.size() / 4 + 16);

        for (int id : ids)
        {
            if (std::abs(sphereResidual(points[id], sphere))
                <= threshold)
                result.push_back(id);
        }

        return result;
    }

    // --------------------------------------------------------
    // 2.3. Four-point sphere RANSAC
    // --------------------------------------------------------

    bool sphereRansac(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& candidates,
        double sceneSize,
        unsigned seed,
        Sphere& best)
    {
        if (candidates.size() < 4)
            return false;

        constexpr int MAX_ITERATIONS = 15000;

        const double threshold =
            sceneSize * INITIAL_THRESHOLD_RATIO;

        std::mt19937 rng(seed);

        std::uniform_int_distribution<int> pick(
            0, static_cast<int>(candidates.size()) - 1
        );

        int bestCount = 0;
        int iterations = MAX_ITERATIONS;

        for (int step = 0; step < iterations; ++step)
        {
            // A. Sample four distinct points.
            std::vector<int> sample;
            sample.reserve(4);

            while (sample.size() < 4)
            {
                const int id = candidates[pick(rng)];

                if (std::find(sample.begin(), sample.end(), id)
                    == sample.end())
                    sample.push_back(id);
            }

            // B. Generate sphere hypothesis.
            Sphere candidate;

            if (!fitSphere(points, sample, sceneSize, candidate))
                continue;

            // C. Evaluate its inlier support.
            const int count = countSphereInliers(
                points, candidates, candidate, threshold
            );

            if (count <= bestCount)
                continue;

            bestCount = count;
            best = candidate;

            // D. Update RANSAC iteration limit.
            iterations = ransacLimit(
                bestCount,
                static_cast<int>(candidates.size()),
                4,
                step,
                iterations
            );
        }

        return bestCount >= 4;
    }

    // ========================================================
    // 3. Iterative linear sphere refinement
    // ========================================================

    // --------------------------------------------------------
    // 3.1. Adaptive threshold
    // --------------------------------------------------------

    double sphereThreshold(
        double proposed,
        double sceneSize,
        double radius)
    {
        const double low = std::max(
            0.0004 * sceneSize,
            std::min(
                0.0009 * sceneSize,
                0.035 * radius
            )
        );

        const double high = std::max(
            low,
            std::min(
                0.006 * sceneSize,
                0.12 * radius
            )
        );

        return std::clamp(proposed, low, high);
    }

    // --------------------------------------------------------
    // 3.2. Median absolute deviation (MAD)
    // --------------------------------------------------------

    double median(std::vector<double> values)
    {
        if (values.empty())
            return 0.0;

        const std::size_t mid = values.size() / 2;

        std::nth_element(
            values.begin(),
            values.begin() + mid,
            values.end()
        );

        const double upper = values[mid];

        if (values.size() % 2 != 0)
            return upper;

        std::nth_element(
            values.begin(),
            values.begin() + mid - 1,
            values.begin() + mid
        );

        return 0.5 * (values[mid - 1] + upper);
    }

    double estimateNoise(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        const Sphere& sphere,
        double sceneSize)
    {
        std::vector<double> residuals;
        residuals.reserve(ids.size());

        for (int id : ids)
            residuals.push_back(
                sphereResidual(points[id], sphere)
            );

        const double middle = median(residuals);

        for (double& residual : residuals)
            residual = std::abs(residual - middle);

        return std::max(
            1.4826 * median(std::move(residuals)),
            sceneSize * 1e-7
        );
    }

    // --------------------------------------------------------
    // 3.3. Huber error for validating the linear refit
    // --------------------------------------------------------

    double huber(double residual, double delta)
    {
        const double r = std::abs(residual);

        return (r <= delta)
            ? 0.5 * r * r
            : delta * (r - 0.5 * delta);
    }

    // --------------------------------------------------------
    // 3.4. Linear least-squares sphere refitting
    // --------------------------------------------------------

    // Uses all current inliers.
    // Accepts the new model only if geometric Huber
    // error decreases.
    bool refineSphereLinear(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& ids,
        double sceneSize,
        double threshold,
        Sphere& sphere)
    {
        if (ids.size() < 4)
            return false;

        Sphere improved;

        if (!fitSphere(points, ids, sceneSize, improved))
            return false;

        const double delta = std::max(
            0.75 * threshold,
            1e-8 * sceneSize
        );

        double oldCost = 0.0;
        double newCost = 0.0;

        for (int id : ids)
        {
            oldCost += huber(
                sphereResidual(points[id], sphere),
                delta
            );

            newCost += huber(
                sphereResidual(points[id], improved),
                delta
            );
        }

        if (std::isfinite(newCost) && newCost < oldCost)
            sphere = improved;

        return true;
    }

    // --------------------------------------------------------
    // 3.5. Alternating linear refit and inlier reassignment
    // --------------------------------------------------------

    bool refineIteratively(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& all,
        double sceneSize,
        Sphere& sphere,
        std::vector<int>& inliers)
    {
        double threshold = sphereThreshold(
            sceneSize * INITIAL_THRESHOLD_RATIO,
            sceneSize,
            sphere.radius
        );

        // Reconsider all valid points, including points
        // removed from preliminary plane sampling.
        inliers = sphereInliers(
            points, all, sphere, threshold
        );

        if (inliers.size() < 4)
            return false;

        for (int iteration = 0;
             iteration < MAX_REFINEMENT_ROUNDS;
             ++iteration)
        {
            // A. Estimate noise and propose the next threshold.
            const double target = sphereThreshold(
                3.0 * estimateNoise(
                    points, inliers, sphere, sceneSize
                ),
                sceneSize,
                sphere.radius
            );

            double nextThreshold =
                0.5 * threshold + 0.5 * target;

            // B. Refit sphere using current inliers.
            Sphere improved = sphere;

            if (!refineSphereLinear(
                    points,
                    inliers,
                    sceneSize,
                    threshold,
                    improved))
                break;

            nextThreshold = sphereThreshold(
                nextThreshold,
                sceneSize,
                improved.radius
            );

            // C. Reassign inliers using the updated sphere.
            auto next = sphereInliers(
                points, all, improved, nextThreshold
            );

            // Avoid excessive inlier loss if threshold shrinks.
            if (next.size() < 0.85 * inliers.size() &&
                nextThreshold < threshold)
            {
                nextThreshold = sphereThreshold(
                    threshold,
                    sceneSize,
                    improved.radius
                );

                next = sphereInliers(
                    points, all, improved, nextThreshold
                );
            }

            if (next.size() < 4 ||
                next.size() < 0.85 * inliers.size())
                break;

            // D. Check convergence.
            const double movement =
                cv::norm(improved.center - sphere.center) +
                std::abs(improved.radius - sphere.radius);

            const bool stable = (next == inliers);

            sphere = improved;
            inliers = std::move(next);
            threshold = nextThreshold;

            if (stable && movement < sceneSize * 1e-6)
                break;
        }

        return inliers.size() >= 4;
    }

    // ========================================================
    // 4. Final sphere evaluation
    // ========================================================

    bool evaluateSphere(
        const std::vector<cv::Point3f>& points,
        const std::vector<int>& candidates,
        const std::vector<int>& all,
        double sceneSize,
        unsigned seed,
        SphereResult& result)
    {
        // A. Generate an initial sphere using RANSAC.
        Sphere sphere;

        if (!sphereRansac(
                points,
                candidates,
                sceneSize,
                seed,
                sphere))
            return false;

        // B. Refine the sphere and its inlier set.
        std::vector<int> inliers;

        if (!refineIteratively(
                points,
                all,
                sceneSize,
                sphere,
                inliers))
            return false;

        // C. Require sufficient geometric support.
        const int minimum = std::max(
            150,
            static_cast<int>(0.02 * candidates.size())
        );

        if (inliers.size() < static_cast<std::size_t>(minimum))
            return false;

        // D. Store final sphere parameters and mask.
        result.found = true;

        result.center = cv::Point3f(
            static_cast<float>(sphere.center[0]),
            static_cast<float>(sphere.center[1]),
            static_cast<float>(sphere.center[2])
        );

        result.radius = static_cast<float>(sphere.radius);
        result.pointCount = static_cast<int>(inliers.size());

        for (int id : inliers)
            result.mask[id] = 1;

        return true;
    }

} // namespace


// ============================================================
// 5. Main sphere detection pipeline
// ============================================================

SphereResult detectSphere(
    const std::vector<cv::Point3f>& points)
{
    SphereResult result;
    result.mask.assign(points.size(), 0);

    if (points.size() < 4)
        return result;

    // --------------------------------------------------------
    // Stage 0. Filter invalid points and calculate scene scale
    // --------------------------------------------------------

    std::vector<int> valid;
    valid.reserve(points.size());

    Vec3 minimum, maximum;
    bool first = true;

    for (int i = 0;
         i < static_cast<int>(points.size());
         ++i)
    {
        if (!validPoint(points[i]))
            continue;

        valid.push_back(i);

        const Vec3 p = toVec(points[i]);

        if (first)
        {
            minimum = maximum = p;
            first = false;
        }
        else
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                minimum[axis] =
                    std::min(minimum[axis], p[axis]);

                maximum[axis] =
                    std::max(maximum[axis], p[axis]);
            }
        }
    }

    if (valid.size() < 4)
        return result;

    const double sceneSize =
        cv::norm(maximum - minimum);

    if (!std::isfinite(sceneSize) || sceneSize <= 0.0)
        return result;

    // --------------------------------------------------------
    // Stage 1. Remove large planes from sphere sampling
    // --------------------------------------------------------

    const auto candidates = removePreliminaryPlanes(
        points,
        valid,
        sceneSize
    );

    // --------------------------------------------------------
    // Stages 2-4. Sphere RANSAC, refinement and final mask
    // --------------------------------------------------------

    if (candidates.size() >= 4 &&
        evaluateSphere(
            points,
            candidates,
            valid,
            sceneSize,
            42,
            result))
    {
        return result;
    }

    // --------------------------------------------------------
    // Stage 5. Retry with all valid points if needed
    // --------------------------------------------------------

    evaluateSphere(
        points,
        valid,
        valid,
        sceneSize,
        12345,
        result
    );

    return result;
}