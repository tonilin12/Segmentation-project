// Lecture-based multi-plane detection.
// Theory: RANSAC -> orthogonal least squares/PCA -> iterative assignment
//         -> geometric agglomerative merging -> remove weak segments.
// Spatial consistency: OpenCV FLANN KNN, geometric voting, BFS, adjacency-aware merging.
// No voxelization, custom eigensolver, graph cuts, alpha-expansion, or max-flow.
//
// Keeps the original public API and uses fields already present in
// PlaneDetectionOptions. The original PlaneDetection.h can be reused.
// sphereMask is read-only. Original point indices and coordinates are preserved.

#include "PlaneDetection.h"

#include <opencv2/core.hpp>
#include <opencv2/flann/miniflann.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <iterator>
#include <queue>
#include <utility>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace
{
    using Vec3 = cv::Vec3d;
    constexpr double EPS = 1e-12;
    constexpr double PI = 3.14159265358979323846;

    Vec3 toVec(const cv::Point3f& p)
    {
        return {p.x, p.y, p.z};
    }

    bool isFinite(const cv::Point3f& p)
    {
        return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
    }

    struct Plane
    {
        Vec3 normal{0, 0, 1}; // Always unit length.
        double d = 0.0;

        double distance(const cv::Point3f& p) const
        {
            return std::abs(normal.dot(toVec(p)) + d);
        }

        double distance(const Vec3& p) const
        {
            return std::abs(normal.dot(p) + d);
        }
    };

    // Computer Vision: three non-collinear points define a plane.
    bool planeFromThree(const cv::Point3f& a, const cv::Point3f& b,
                        const cv::Point3f& c, double scale, Plane& out)
    {
        Vec3 n = (toVec(b) - toVec(a)).cross(toVec(c) - toVec(a));
        const double length = cv::norm(n);
        if (length <= 1e-11 * scale * scale) return false;

        n *= 1.0 / length;
        out.normal = n;
        out.d = -n.dot(toVec(a));
        return true;
    }

    // Computer Vision: minimize the sum of squared orthogonal distances.
    // The smallest eigenvector of the centered scatter matrix is the normal.
    // Optional Huber-like weights reduce sensitivity to stray observations.
    bool fitPlane(const std::vector<cv::Point3f>& points,
                  const std::vector<int>& ids, const Plane* previous,
                  double tolerance, Plane& out)
    {
        if (ids.size() < 3) return false;

        const auto weight = [&](int id)
        {
            if (!previous) return 1.0;
            const double r = previous->distance(points[id]);
            return std::min(1.0, tolerance / std::max(tolerance, r));
        };

        Vec3 mean(0, 0, 0);
        double sumWeights = 0.0;
        for (int id : ids)
        {
            const double w = weight(id);
            mean += w * toVec(points[id]);
            sumWeights += w;
        }
        if (sumWeights <= EPS) return false;
        mean *= 1.0 / sumWeights;

        cv::Matx33d scatter = cv::Matx33d::zeros();
        for (int id : ids)
        {
            const Vec3 q = toVec(points[id]) - mean;
            const double w = weight(id);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    scatter(r, c) += w * q[r] * q[c];
        }

        // cv::eigen sorts eigenvalues in descending order.
        // Therefore row 2 of eigenvectors gives the least-variance direction.
        cv::Mat eigenvalues, eigenvectors;
        if (!cv::eigen(cv::Mat(scatter), eigenvalues, eigenvectors))
            return false;

        const double largest = eigenvalues.at<double>(0);
        const double second  = eigenvalues.at<double>(1);
        if (!std::isfinite(largest) || largest <= EPS * EPS ||
            !std::isfinite(second) || second <= largest * 1e-12)
            return false; // Coincident or nearly collinear observations.

        Vec3 n(eigenvectors.at<double>(2, 0),
               eigenvectors.at<double>(2, 1),
               eigenvectors.at<double>(2, 2));
        const double length = cv::norm(n);
        if (length <= EPS) return false;
        n *= 1.0 / length;
        if (previous && n.dot(previous->normal) < 0.0) n *= -1.0;

        out.normal = n;
        out.d = -n.dot(mean);
        return std::isfinite(out.d);
    }

    std::vector<int> inliers(const std::vector<cv::Point3f>& points,
                             const std::vector<int>& ids, const Plane& plane,
                             double tolerance)
    {
        std::vector<int> result;
        result.reserve(ids.size());
        for (int id : ids)
            if (plane.distance(points[id]) <= tolerance)
                result.push_back(id);
        return result;
    }

    int countInliers(const std::vector<cv::Point3f>& points,
                     const std::vector<int>& ids, const Plane& plane,
                     double tolerance)
    {
        int count = 0;
        for (int id : ids)
            count += plane.distance(points[id]) <= tolerance;
        return count;
    }

    // Computer Vision RANSAC lecture: sample -> estimate -> verify -> repeat.
    // Peeling is used only to generate diverse proposals, not final labels.
    std::vector<Plane> ransacPlanes(const std::vector<cv::Point3f>& points,
                                    const std::vector<int>& valid,
                                    const PlaneDetectionOptions& opt,
                                    double scale, double tolerance, int minPoints)
    {
        std::mt19937 rng(12345);
        std::vector<int> remaining = valid;
        std::vector<Plane> models;
        const int limit = opt.maxPlanes > 0
            ? std::min(opt.maxPlanes, opt.maxProposals)
            : opt.maxProposals;

        while (static_cast<int>(remaining.size()) >= minPoints &&
               static_cast<int>(models.size()) < limit)
        {
            // Ranking proposals on a subset saves time on large clouds.
            const int sampleCount = std::min<int>(2500, remaining.size());
            std::vector<int> sample;
            sample.reserve(sampleCount);
            std::sample(remaining.begin(), remaining.end(),
                        std::back_inserter(sample), sampleCount, rng);

            struct Candidate { Plane plane; int votes = 0; };
            std::vector<Candidate> top;
            constexpr int keep = 8;
            std::uniform_int_distribution<int> random(0,
                static_cast<int>(remaining.size()) - 1);

            int iterations = opt.maxIterations;
            for (int step = 0; step < iterations; ++step)
            {
                const int i = random(rng);
                const int j = random(rng);
                const int k = random(rng);
                if (i == j || i == k || j == k) continue;

                Plane guess;
                if (!planeFromThree(points[remaining[i]], points[remaining[j]],
                                    points[remaining[k]], scale, guess))
                    continue;

                const int votes = countInliers(points, sample, guess, tolerance);
                if (static_cast<int>(top.size()) < keep || votes > top.back().votes)
                {
                    top.push_back({guess, votes});
                    std::sort(top.begin(), top.end(),
                        [](const Candidate& a, const Candidate& b)
                        { return a.votes > b.votes; });
                    if (static_cast<int>(top.size()) > keep) top.pop_back();
                }

                // RANSAC iteration bound: log(1-confidence)/log(1-inlierRatio^3).
                if (!top.empty())
                {
                    const double w = static_cast<double>(top.front().votes) / sampleCount;
                    const double probability = w * w * w;
                    if (probability >= 1.0) iterations = step + 1;
                    else if (probability > 0.0)
                    {
                        const double needed = std::ceil(
                            std::log1p(-opt.confidence) / std::log1p(-probability));
                        if (std::isfinite(needed))
                            iterations = std::min(iterations, std::max(step + 1,
                                static_cast<int>(std::min(needed,
                                    static_cast<double>(opt.maxIterations)))));
                    }
                }
            }

            Plane best;
            int support = 0;
            for (const Candidate& c : top)
            {
                const int n = countInliers(points, remaining, c.plane, tolerance);
                if (n > support) { support = n; best = c.plane; }
            }
            if (support < minPoints) break;

            std::vector<int> group = inliers(points, remaining, best, tolerance);
            for (int pass = 0; pass < 2; ++pass)
            {
                Plane improved;
                if (!fitPlane(points, group, &best, tolerance, improved)) break;
                auto next = inliers(points, remaining, improved, tolerance);
                if (next.size() < static_cast<std::size_t>(minPoints) ||
                    next.size() < group.size() * 0.95) break;
                best = improved;
                group = std::move(next);
            }
            if (group.size() < static_cast<std::size_t>(minPoints)) break;

            models.push_back(best);
            if (opt.verbose)
                std::cout << "RANSAC plane " << models.size() - 1
                          << ": " << group.size() << " initial inliers\n";

            std::vector<int> next;
            next.reserve(remaining.size());
            for (int id : remaining)
                if (best.distance(points[id]) > tolerance)
                    next.push_back(id);
            remaining.swap(next);
        }
        return models;
    }

    // Data Science (KNN): find spatially close neighbors once, using OpenCV FLANN.
    // 'near' is directed KNN for voting; 'adjacent' is undirected for BFS.
    struct Neighborhood
    {
        std::vector<std::vector<int>> near;
        std::vector<std::vector<int>> adjacent;
        double radius = 0.0;
    };

    constexpr int K_NEIGHBORS = 16;
    constexpr double MAJORITY_RATIO = 0.70;

    Neighborhood buildNeighborhood(const std::vector<cv::Point3f>& points,
                                   const std::vector<int>& valid,
                                   double tolerance)
    {
        Neighborhood result;
        result.near.resize(points.size());
        result.adjacent.resize(points.size());
        const int n = static_cast<int>(valid.size());
        if (n < 4) return result;

        // OpenCV FLANN needs a CV_32F matrix, with one 3D point per row.
        cv::Mat data(n, 3, CV_32F);
        for (int row = 0; row < n; ++row)
        {
            const auto& p = points[valid[row]];
            data.at<float>(row, 0) = p.x;
            data.at<float>(row, 1) = p.y;
            data.at<float>(row, 2) = p.z;
        }
        cv::flann::Index tree(data, cv::flann::KDTreeIndexParams(4));
        const int queryCount = std::min(n, K_NEIGHBORS + 1);
        cv::Mat indices(1, queryCount, CV_32S);
        cv::Mat distances(1, queryCount, CV_32F);

        // Retain the KNN search results until a robust spatial radius is known.
        // FLANN returns squared Euclidean distances.
        using Candidate = std::pair<int, float>;
        std::vector<std::vector<Candidate>> candidates(n);
        std::vector<double> firstDistances;
        firstDistances.reserve(n);

        for (int row = 0; row < n; ++row)
        {
            tree.knnSearch(data.row(row), indices, distances,
                           queryCount, cv::flann::SearchParams(64));
            double nearest = std::numeric_limits<double>::infinity();
            for (int j = 0; j < queryCount; ++j)
            {
                const int other = indices.at<int>(0, j);
                const float d2 = distances.at<float>(0, j);
                if (other < 0 || other >= n || other == row ||
                    !std::isfinite(d2) || d2 < 0.0f)
                    continue;
                candidates[row].push_back({other, d2});
                if (d2 > 0.0f)
                    nearest = std::min(nearest, std::sqrt(static_cast<double>(d2)));
            }
            if (std::isfinite(nearest)) firstDistances.push_back(nearest);
        }

        double spacing = tolerance;
        if (!firstDistances.empty())
        {
            const std::size_t mid = firstDistances.size() / 2;
            std::nth_element(firstDistances.begin(),
                             firstDistances.begin() + mid, firstDistances.end());
            spacing = firstDistances[mid];
        }
        // Prevent KNN links from jumping across open space. Scale to both
        // sampling density and the RANSAC inlier tolerance.
        result.radius = std::max(3.0 * spacing, 1.8 * tolerance);
        const double radius2 = result.radius * result.radius;

        for (int row = 0; row < n; ++row)
        {
            const int id = valid[row];
            for (const auto& [otherRow, d2] : candidates[row])
            {
                if (d2 > radius2) continue;
                const int otherId = valid[otherRow];
                result.near[id].push_back(otherId);
                result.adjacent[id].push_back(otherId);
                result.adjacent[otherId].push_back(id);
            }
        }
        for (int id : valid)
        {
            auto& list = result.adjacent[id];
            std::sort(list.begin(), list.end());
            list.erase(std::unique(list.begin(), list.end()), list.end());
        }
        return result;
    }

    // Select the geometrically closest plane; keep -1 for unsupported points.
    std::vector<int> assignPoints(const std::vector<cv::Point3f>& points,
                                  const std::vector<int>& valid,
                                  const std::vector<Plane>& planes,
                                  double maxDistance)
    {
        std::vector<int> labels(points.size(), -1);
        for (int id : valid)
        {
            double bestDistance = maxDistance;
            for (int k = 0; k < static_cast<int>(planes.size()); ++k)
            {
                const double distance = planes[k].distance(points[id]);
                if (distance < bestDistance)
                {
                    bestDistance = distance;
                    labels[id] = k;
                }
            }
        }
        return labels;
    }

    // Conservative KNN correction. A neighbor majority can change a label
    // only if the replacement plane also fits the original 3D point.
    std::vector<int> correctLabels(const std::vector<cv::Point3f>& points,
                                   const std::vector<int>& valid,
                                   const std::vector<Plane>& planes,
                                   const Neighborhood& neighbors,
                                   const std::vector<int>& initial,
                                   double maxDistance, double tolerance)
    {
        std::vector<int> labels = initial;
        const int modelCount = static_cast<int>(planes.size());
        if (modelCount == 0) return labels;
        for (int pass = 0; pass < 2; ++pass)
        {
            std::vector<int> updated = labels; // simultaneous voting
            for (int id : valid)
            {
                const auto& nearby = neighbors.near[id];
                if (nearby.size() < 5) continue;

                std::vector<int> votes(modelCount, 0);
                for (int j : nearby)
                    if (labels[j] >= 0 && labels[j] < modelCount)
                        ++votes[labels[j]];

                const int candidate = static_cast<int>(
                    std::max_element(votes.begin(), votes.end()) - votes.begin());
                const int count = votes[candidate];
                if (count < 4 ||
                    static_cast<double>(count) / nearby.size() < MAJORITY_RATIO)
                    continue;
                const int old = labels[id];
                if (old == candidate) continue;
                if (old >= 0 && count < votes[old] + 3) continue;

                const double newDistance = planes[candidate].distance(points[id]);
                if (newDistance > maxDistance) continue;
                if (old >= 0)
                {
                    const double oldDistance = planes[old].distance(points[id]);
                    if (newDistance > oldDistance + 0.15 * tolerance) continue;
                }
                updated[id] = candidate;
            }
            if (updated == labels) break;
            labels.swap(updated);
        }
        return labels;
    }

    std::vector<std::vector<int>> collectGroups(const std::vector<int>& valid,
                                                const std::vector<int>& labels,
                                                int count)
    {
        std::vector<std::vector<int>> groups(count);
        for (int id : valid)
            if (labels[id] >= 0 && labels[id] < count)
                groups[labels[id]].push_back(id);
        return groups;
    }

    // Alternating optimization (like K-means): assign -> correct -> refit.
    // The correction stays conservative; geometric distances remain decisive.
    std::vector<int> refinePlanes(const std::vector<cv::Point3f>& points,
                                  const std::vector<int>& valid,
                                  std::vector<Plane>& planes,
                                  const Neighborhood& neighbors,
                                  double tolerance, double assignmentFactor)
    {
        const double maxDistance = assignmentFactor * tolerance;
        auto labels = correctLabels(points, valid, planes, neighbors,
            assignPoints(points, valid, planes, maxDistance), maxDistance, tolerance);

        for (int pass = 0; pass < 5; ++pass)
        {
            auto groups = collectGroups(valid, labels, static_cast<int>(planes.size()));
            for (int k = 0; k < static_cast<int>(planes.size()); ++k)
            {
                if (groups[k].size() < 3) continue;
                Plane model = planes[k];
                for (int step = 0; step < 2; ++step)
                {
                    Plane improved;
                    if (!fitPlane(points, groups[k], &model, tolerance, improved)) break;
                    model = improved;
                }
                planes[k] = model;
            }
            auto updated = correctLabels(points, valid, planes, neighbors,
                assignPoints(points, valid, planes, maxDistance), maxDistance, tolerance);
            if (updated == labels) break;
            labels.swap(updated);
        }
        return correctLabels(points, valid, planes, neighbors,
            assignPoints(points, valid, planes, maxDistance), maxDistance, tolerance);
    }

    struct Bounds
    {
        Vec3 mean{0, 0, 0};
        Vec3 lo{0, 0, 0};
        Vec3 hi{0, 0, 0};
        double rms = 0.0;
        bool valid = false;
    };

    Bounds calculateBounds(const std::vector<cv::Point3f>& points,
                           const std::vector<int>& ids, const Plane& plane)
    {
        Bounds result;
        if (ids.empty()) return result;
        result.lo = result.hi = toVec(points[ids.front()]);
        double squared = 0.0;
        for (int id : ids)
        {
            const Vec3 p = toVec(points[id]);
            result.mean += p;
            for (int axis = 0; axis < 3; ++axis)
            {
                result.lo[axis] = std::min(result.lo[axis], p[axis]);
                result.hi[axis] = std::max(result.hi[axis], p[axis]);
            }
            const double distance = plane.distance(p);
            squared += distance * distance;
        }
        result.mean *= 1.0 / ids.size();
        result.rms = std::sqrt(squared / ids.size());
        result.valid = true;
        return result;
    }

    double boundingGap(const Bounds& a, const Bounds& b)
    {
        Vec3 gap(0, 0, 0);
        for (int axis = 0; axis < 3; ++axis)
            gap[axis] = std::max({0.0,
                a.lo[axis] - b.hi[axis], b.lo[axis] - a.hi[axis]});
        return cv::norm(gap);
    }

    // Count *actual* neighboring pairs with different plane labels.
    // Uses the same geometric KNN graph as region growing, no voxel graph.
    std::vector<int> contactCounts(const std::vector<int>& valid,
                                   const std::vector<int>& labels,
                                   const Neighborhood& neighbors,
                                   int modelCount)
    {
        std::vector<int> contacts(static_cast<std::size_t>(modelCount) * modelCount, 0);
        for (int id : valid)
        {
            const int a = labels[id];
            if (a < 0) continue;
            for (int other : neighbors.adjacent[id])
            {
                if (other <= id) continue; // undirected edge only once
                const int b = labels[other];
                if (b < 0 || a == b) continue;
                ++contacts[static_cast<std::size_t>(a) * modelCount + b];
                ++contacts[static_cast<std::size_t>(b) * modelCount + a];
            }
        }
        return contacts;
    }

    // Hierarchical-style geometric merging. Only adjacent groups are eligible.
    // Avoid merging separate parallel layers by checking the plane separation
    // and the increase in least-squares RMS, not just the normal directions.
    void mergeCoplanar(const std::vector<cv::Point3f>& points,
                       const std::vector<int>& valid,
                       std::vector<Plane>& planes,
                       const Neighborhood& neighbors,
                       const PlaneDetectionOptions& opt,
                       double tolerance, double scale)
    {
        const double angle = std::clamp(opt.mergeAngleDegrees, 0.0, 90.0);
        const double minCos = std::cos(angle * PI / 180.0);
        const int maxMerges = static_cast<int>(planes.size());

        for (int pass = 0; pass < maxMerges && planes.size() > 1; ++pass)
        {
            const auto labels = refinePlanes(points, valid, planes, neighbors,
                                             tolerance, opt.assignmentFactor);
            const int k = static_cast<int>(planes.size());
            const auto groups = collectGroups(valid, labels, k);
            const auto contacts = contactCounts(valid, labels, neighbors, k);
            std::vector<Bounds> bounds;
            bounds.reserve(k);
            for (int j = 0; j < k; ++j)
                bounds.push_back(calculateBounds(points, groups[j], planes[j]));

            int bestA = -1, bestB = -1;
            Plane bestPlane;
            double bestRms = std::numeric_limits<double>::infinity();
            for (int a = 0; a < k; ++a)
            for (int b = a + 1; b < k; ++b)
            {
                if (groups[a].size() < 3 || groups[b].size() < 3) continue;
                // Require a physical interface, not only overlapping AABBs.
                const int minContacts = std::max(3,
                    std::min(12, static_cast<int>(
                        std::min(groups[a].size(), groups[b].size()) / 30)));
                if (contacts[static_cast<std::size_t>(a) * k + b] < minContacts) continue;
                if (std::abs(planes[a].normal.dot(planes[b].normal)) < minCos) continue;

                const double separation = std::max(
                    planes[a].distance(bounds[b].mean),
                    planes[b].distance(bounds[a].mean));
                if (separation > std::min(opt.mergeDistanceFactor, 0.9) * tolerance)
                    continue;
                if (boundingGap(bounds[a], bounds[b]) >
                    std::max(2.0 * tolerance, opt.mergeGapRatio * scale))
                    continue;

                std::vector<int> joint = groups[a];
                joint.insert(joint.end(), groups[b].begin(), groups[b].end());
                Plane combined;
                if (!fitPlane(points, joint, nullptr, tolerance, combined)) continue;
                const double rms = calculateBounds(points, joint, combined).rms;
                const double oldRms = std::max(bounds[a].rms, bounds[b].rms);
                const double growthLimit =
                    std::min(opt.mergeRmsGrowth, 1.35) *
                    std::max(oldRms, 0.2 * tolerance);
                if (rms > std::min(opt.mergeRmsFactor * tolerance, growthLimit))
                    continue;
                if (rms < bestRms)
                {
                    bestRms = rms;
                    bestA = a;
                    bestB = b;
                    bestPlane = combined;
                }
            }
            if (bestA < 0) break;
            planes[bestA] = bestPlane;
            planes.erase(planes.begin() + bestB);
            if (opt.verbose)
                std::cout << "Merged adjacent compatible planes: "
                          << planes.size() << " left, RMS " << bestRms << '\n';
        }
    }

    void removeSmallPlanes(const std::vector<cv::Point3f>& points,
                           const std::vector<int>& valid,
                           std::vector<Plane>& planes,
                           const Neighborhood& neighbors,
                           double tolerance, double assignmentFactor,
                           int minPoints)
    {
        for (int pass = 0; pass < 3 && !planes.empty(); ++pass)
        {
            const auto labels = refinePlanes(points, valid, planes, neighbors,
                                             tolerance, assignmentFactor);
            const auto groups = collectGroups(valid, labels, static_cast<int>(planes.size()));
            std::vector<Plane> kept;
            for (int k = 0; k < static_cast<int>(planes.size()); ++k)
                if (static_cast<int>(groups[k].size()) >= minPoints)
                    kept.push_back(planes[k]);
            if (kept.size() == planes.size()) break;
            planes.swap(kept);
        }
    }

    // Region growing / connected-components from the Algorithms lectures.
    // Reject only *tiny* disconnected islands; protect the largest component
    // of every plane, and skip cleanup when the cloud is too fragmented.
    void removeTinyComponents(const std::vector<cv::Point3f>& points,
                              const std::vector<int>& valid,
                              const std::vector<Plane>& planes,
                              const Neighborhood& neighbors,
                              std::vector<int>& labels,
                              int minPoints, double tolerance)
    {
        const int modelCount = static_cast<int>(planes.size());
        if (modelCount <= 0) return;
        const auto groups = collectGroups(valid, labels, modelCount);
        std::vector<unsigned char> visited(labels.size(), 0);
        const int minIsland = std::max(5, std::min(24, minPoints / 4));
        for (int k = 0; k < modelCount; ++k)
        {
            std::vector<std::vector<int>> components;
            for (int seed : groups[k])
            {
                if (visited[seed]) continue;
                visited[seed] = 1;
                std::vector<int> component;
                std::queue<int> q;
                q.push(seed);
                while (!q.empty())
                {
                    const int id = q.front();
                    q.pop();
                    component.push_back(id);
                    for (int other : neighbors.adjacent[id])
                    {
                        if (!visited[other] && labels[other] == k)
                        {
                            visited[other] = 1;
                            q.push(other);
                        }
                    }
                }
                components.push_back(std::move(component));
            }
            if (components.empty()) continue;
            const auto largest = std::max_element(
                components.begin(), components.end(),
                [](const auto& a, const auto& b) { return a.size() < b.size(); });
            // If every component is small, the KNN graph may be too sparse;
            // avoid destroying a real low-density plane.
            if (largest->size() * 5 < groups[k].size()) continue;
            // A sparse but accurate patch must not be deleted just because
            // KNN found no connection to the main group. Require elevated
            // point-to-plane residuals as additional evidence of noise.
            std::vector<double> residuals;
            residuals.reserve(groups[k].size());
            for (int id : groups[k])
                residuals.push_back(planes[k].distance(points[id]));
            const auto mid = residuals.begin() + residuals.size() / 2;
            std::nth_element(residuals.begin(), mid, residuals.end());
            const double typicalError = *mid;
            const double noisyThreshold = std::max(2.25 * typicalError,
                                                   0.72 * tolerance);
            for (const auto& component : components)
            {
                if (&component == &*largest) continue;
                if (static_cast<int>(component.size()) >= minIsland ||
                    component.size() * 50 >= groups[k].size())
                    continue;
                double meanError = 0.0;
                for (int id : component)
                    meanError += planes[k].distance(points[id]);
                meanError /= component.size();
                if (meanError <= noisyThreshold) continue;
                for (int id : component) labels[id] = -1;
            }
        }
    }

    // Optional label-only grouping of a mildly rough physical surface.
    // The local plane equations are kept; only the final PLY labels are joined.
    std::vector<int> groupSurfaceLabels(const std::vector<cv::Point3f>& points,
                                        const std::vector<int>& valid,
                                        const std::vector<int>& labels,
                                        const std::vector<Plane>& planes,
                                        const Neighborhood& neighbors,
                                        const PlaneDetectionOptions& opt,
                                        double tolerance)
    {
        const int k = static_cast<int>(planes.size());
        std::vector<int> parent(k);
        std::iota(parent.begin(), parent.end(), 0);
        if (!opt.groupRoughSurfaces) return parent;

        const auto contacts = contactCounts(valid, labels, neighbors, k);
        // Compute all cross-plane boundary errors in one neighbor scan.
        std::vector<double> boundaryErrors(static_cast<std::size_t>(k) * k, 0.0);
        for (int id : valid)
        {
            const int a = labels[id];
            if (a < 0) continue;
            for (int other : neighbors.adjacent[id])
            {
                if (other <= id) continue;
                const int b = labels[other];
                if (b < 0 || a == b) continue;
                const double error = std::max(
                    planes[a].distance(points[other]),
                    planes[b].distance(points[id]));
                boundaryErrors[static_cast<std::size_t>(a) * k + b] += error;
                boundaryErrors[static_cast<std::size_t>(b) * k + a] += error;
            }
        }
        const double pairCos = std::cos(
            std::clamp(opt.surfaceAngleDegrees, 0.0, 90.0) * PI / 180.0);
        const double groupCos = std::cos(
            std::clamp(opt.surfaceGroupAngleDegrees, 0.0, 90.0) * PI / 180.0);
        const auto root = [&](int i)
        {
            while (parent[i] != i) i = parent[i];
            return i;
        };

        for (int a = 0; a < k; ++a)
        for (int b = a + 1; b < k; ++b)
        {
            if (contacts[static_cast<std::size_t>(a) * k + b] < 3) continue;
            if (std::abs(planes[a].normal.dot(planes[b].normal)) < pairCos) continue;
            // Check mutual plane fit at the actual shared boundary.
            const std::size_t pair = static_cast<std::size_t>(a) * k + b;
            if (boundaryErrors[pair] / contacts[pair] >
                opt.surfaceBoundaryFactor * tolerance)
                continue;

            const int ra = root(a), rb = root(b);
            if (ra == rb) continue;
            bool compatible = true;
            // Complete-link: do not form a long chain around a bent corner.
            for (int i = 0; i < k && compatible; ++i)
                if (root(i) == ra)
                    for (int j = 0; j < k; ++j)
                        if (root(j) == rb &&
                            std::abs(planes[i].normal.dot(planes[j].normal)) < groupCos)
                        { compatible = false; break; }
            if (compatible) parent[rb] = ra;
        }
        for (int i = 0; i < k; ++i) parent[i] = root(i);
        return parent;
    }
}

PlaneResult detectPlanes(const std::vector<cv::Point3f>& points,
                         const std::vector<unsigned char>& sphereMask,
                         const PlaneDetectionOptions& options)
{
    PlaneResult result;
    result.labels.assign(points.size(), -1);
    if (points.size() < 3 || sphereMask.size() != points.size()) return result;
    if (!(options.thresholdRatio > 0.0) ||
        !(options.assignmentFactor > 0.0) ||
        !(options.confidence > 0.0 && options.confidence < 1.0) ||
        options.minimumPoints < 3 ||
        !(options.minimumFraction >= 0.0 && options.minimumFraction <= 1.0) ||
        options.maxIterations < 1 || options.maxProposals < 1 ||
        options.maxPlanes < 0 || options.mergeDistanceFactor < 0.0 ||
        options.mergeGapRatio < 0.0 || options.mergeRmsFactor <= 0.0 ||
        options.mergeRmsGrowth <= 0.0 ||
        options.surfaceBoundaryFactor <= 0.0)
    {
        std::cerr << "Invalid PlaneDetectionOptions.\n";
        return result;
    }

    std::vector<int> valid;
    valid.reserve(points.size());
    Vec3 minimum(0, 0, 0), maximum(0, 0, 0);
    for (int id = 0; id < static_cast<int>(points.size()); ++id)
    {
        if (sphereMask[id] != 0 || !isFinite(points[id])) continue;
        const Vec3 p = toVec(points[id]);
        if (valid.empty()) minimum = maximum = p;
        for (int axis = 0; axis < 3; ++axis)
        {
            minimum[axis] = std::min(minimum[axis], p[axis]);
            maximum[axis] = std::max(maximum[axis], p[axis]);
        }
        valid.push_back(id);
    }
    if (valid.size() < 3) return result;

    const double scale = cv::norm(maximum - minimum);
    if (!std::isfinite(scale) || scale <= EPS) return result;
    const double tolerance = scale * options.thresholdRatio;
    if (!std::isfinite(tolerance) || tolerance <= EPS) return result;
    const int minPoints = std::max(options.minimumPoints,
        static_cast<int>(std::ceil(options.minimumFraction * valid.size())));

    // 1. Computer Vision: RANSAC plane hypothesis generation.
    std::vector<Plane> planes = ransacPlanes(
        points, valid, options, scale, tolerance, minPoints);
    if (planes.empty()) return result;

    // 2. one spatial KNN search, reused throughout the pipeline.
    const Neighborhood neighbors = buildNeighborhood(points, valid, tolerance);
    if (options.verbose)
        std::cout << "KNN radius=" << neighbors.radius
                  << ", valid points=" << valid.size() << '\n';

    // 3. K-means-style assignment, conservative KNN correction, PCA refit.
    auto labels = refinePlanes(points, valid, planes, neighbors,
                               tolerance, options.assignmentFactor);


    // 4. Hierarchical-style merges, then eliminate unsupported models.
    mergeCoplanar(points, valid, planes, neighbors, options, tolerance, scale);
    removeSmallPlanes(points, valid, planes, neighbors,
                      tolerance, options.assignmentFactor, minPoints);
    if (planes.empty()) return result;

    // 6. Final point labels and simple BFS component cleanup.
    labels = refinePlanes(points, valid, planes, neighbors,
                          tolerance, options.assignmentFactor);
    removeTinyComponents(points, valid, planes, neighbors, labels,
                         minPoints, tolerance);

    // 5. Optional grouping of locally fitted models on the same rough surface.
    const auto surfaceGroups = groupSurfaceLabels(
        points, valid, labels, planes, neighbors, options, tolerance);

    std::vector<int> counts(planes.size(), 0);
    for (int id : valid)
        if (labels[id] >= 0)
            ++counts[surfaceGroups[labels[id]]];

    std::vector<int> remap(planes.size(), -1);
    for (int k = 0; k < static_cast<int>(planes.size()); ++k)
        if (counts[k] >= minPoints)
            remap[k] = result.planeCount++;

    for (int id : valid)
        if (labels[id] >= 0)
            result.labels[id] = remap[surfaceGroups[labels[id]]];

    // Protected sphere and invalid points were never in 'valid'. They stay -1.
    if (options.verbose)
        std::cout << "Final: " << result.planeCount << " surfaces from "
                  << planes.size() << " fitted plane models\n";
    return result;
}
