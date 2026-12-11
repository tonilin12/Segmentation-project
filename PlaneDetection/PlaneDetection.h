#pragma once

#include <opencv2/core.hpp>
#include <vector>

// KNN-based multi-plane detection on the original point cloud.
// No voxelization is performed; output labels correspond to input points.
struct PlaneDetectionOptions
{
    // RANSAC plane proposal generation.
    double thresholdRatio = 0.005;  // Plane tolerance / scene diagonal.
    double minimumFraction = 0.005;
    int minimumPoints = 500;
    int maxIterations = 10000;
    int maxPlanes = 0;              // 0 = use maxProposals.
    double confidence = 0.99;
    int maxProposals = 14;
    bool verbose = true;

    // Iterative point assignment and orthogonal least-squares refinement.
    double assignmentFactor = 2.6;
    int refinementPasses = 2;

    // KNN neighborhood graph.
    int knn = 12;
    double knnRadiusFactor = 3.0;   // Maximum neighbor distance / point spacing.
    double knnToleranceFactor = 1.8;
    int minimumComponentPoints = 20;

    // KNN-based spatial label correction.
    int labelCorrectionPasses = 2;
    double labelCorrectionThreshold = 0.5;

    // Coplanar plane merging.
    double mergeAngleDegrees = 4.0;
    double mergeDistanceFactor = 4.0;
    double mergeGapRatio = 0.03;
    double mergeRmsFactor = 2.5;
    double mergeRmsGrowth = 4.0;
    int minimumMergeContacts = 3;
    int maxMergeTrials = 3;

    // Remove small planes and disconnected components.
    int minimumPlanePoints = 200;
    int maxDeletionTrials = 3;

    // Optional grouping of neighboring local planes into one physical
    // surface label. Plane equations remain separate internally.
    bool groupRoughSurfaces = true;
    double surfaceAngleDegrees = 15.0;
    double surfaceGroupAngleDegrees = 20.0;
    double surfaceBoundaryFactor = 2.5;
    int surfaceMinBoundaryEdges = 3;
    double surfaceMinimumInterfaceRatio = 0.03;
};

struct PlaneResult
{
    std::vector<int> labels; // -1 = sphere/outlier; 0..planeCount-1 = output surfaces.
    int planeCount = 0;
};

PlaneResult detectPlanes(
    const std::vector<cv::Point3f>& points,
    const std::vector<unsigned char>& sphereMask,
    const PlaneDetectionOptions& options = PlaneDetectionOptions{});