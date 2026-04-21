package edu.laman.omr;

import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.util.*;
import java.util.logging.Logger;

/**
 * Detects the 4 black alignment markers at the corners of the answer sheet.
 */
public class MarkerDetector {
    private static final Logger LOGGER = OMRLogging.getLogger(MarkerDetector.class);
    private static final double MIN_AREA = 500;      // Minimum contour area
    private static final double MAX_AREA = 9000;   // Maximum contour area
    private static final double MIN_ASPECT_RATIO = 1.2;
    private static final double MAX_ASPECT_RATIO = 3.0;
    private static final int MIN_DIMENSION = 2;
    private static final double MIN_EXTENT = 0.20;           // contourArea / boundingRectArea
    private static final double MIN_SOLIDITY = 0.9;         // contourArea / convexHullArea
    private static final double MIN_WHITE_DENSITY = 0.2;    // white pixels inside candidate ROI
    private static final double MIN_BOTTOM_VERTICAL_GAP = 20; // px gap below top row to qualify as bottom
    private static final int MAX_BOTTOM_POOL = 10;
    private static final double DEFAULT_CORNER_SEARCH_RADIUS = 200;
    private static final double DEFAULT_CORNER_SEARCH_STEP = 40.0;
    private static final int DEFAULT_CORNER_SEARCH_MIN_CANDIDATES = 2;
    private List<MatOfPoint> lastContours = Collections.emptyList();
    private List<ContourDebugInfo> lastContourDebugInfo = Collections.emptyList();
    private List<Rect> lastCandidateRects = Collections.emptyList();
    private List<Point> lastCandidateCenters = Collections.emptyList();
    private double cornerSearchRadius = DEFAULT_CORNER_SEARCH_RADIUS;
    private double cornerSearchStepLength = DEFAULT_CORNER_SEARCH_STEP;
    private int cornerSearchMinCandidates = DEFAULT_CORNER_SEARCH_MIN_CANDIDATES;

    /**
     * Detect the 4 black corner markers in a binary image.
     * Returns a list of 4 Point objects in order: [TL, TR, BR, BL]
     */
    public List<Point> detectMarkers(Mat binary, int imageWidth, int imageHeight) {
        LOGGER.info("Marker detection START - image=" + imageWidth + "x" + imageHeight);
        List<MatOfPoint> contours = new ArrayList<>();
        Mat hierarchy = new Mat();
        List<ContourDebugInfo> contourDebugInfo = new ArrayList<>();
        List<Rect> candidateRects = new ArrayList<>();
        List<Point> candidateCenters = new ArrayList<>();
        
        Imgproc.findContours(binary, contours, hierarchy, 
                            Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE);
        LOGGER.fine("Marker detection contours found=" + contours.size());
        
        List<MarkerCandidate> candidates = new ArrayList<>();
        
        // Filter and analyze contours
        for (int i = 0; i < contours.size(); i++) {
            MatOfPoint contour = contours.get(i);
            double area = Imgproc.contourArea(contour);
            Rect boundRect = Imgproc.boundingRect(contour);

            double aspectRatio = (double) boundRect.width / Math.max(boundRect.height, 1);
            double extent = area / Math.max(boundRect.width * (double) boundRect.height, 1.0);
            double solidity = computeSolidity(contour, area);
            double whiteDensity = computeWhiteDensity(binary, boundRect);

            boolean accepted = false;
            String reason = "ok";

            if (area < MIN_AREA || area > MAX_AREA) {
                reason = "area";
                contourDebugInfo.add(new ContourDebugInfo(i, boundRect, area, aspectRatio, extent, solidity, whiteDensity, false, reason));
                continue;
            }

            // Check dimensions
            if (boundRect.width < MIN_DIMENSION || boundRect.height < MIN_DIMENSION) {
                reason = "dimension";
                contourDebugInfo.add(new ContourDebugInfo(i, boundRect, area, aspectRatio, extent, solidity, whiteDensity, false, reason));
                continue;
            }

            // Check aspect ratio (should be roughly square)
            if (aspectRatio < MIN_ASPECT_RATIO || aspectRatio > MAX_ASPECT_RATIO) {
                reason = "aspect";
                contourDebugInfo.add(new ContourDebugInfo(i, boundRect, area, aspectRatio, extent, solidity, whiteDensity, false, reason));
                continue;
            }

            if (!isMarkerQualityValid(extent, solidity, whiteDensity)) {
                reason = "fill/solidity";
                contourDebugInfo.add(new ContourDebugInfo(i, boundRect, area, aspectRatio, extent, solidity, whiteDensity, false, reason));
                continue;
            }

            accepted = true;
            
            // Calculate center point
            Point center = new Point(
                boundRect.x + boundRect.width / 2.0,
                boundRect.y + boundRect.height / 2.0
            );
            
            candidates.add(new MarkerCandidate(center, area, boundRect, extent, solidity, whiteDensity));
            candidateRects.add(boundRect);
            candidateCenters.add(center);
            contourDebugInfo.add(new ContourDebugInfo(i, boundRect, area, aspectRatio, extent, solidity, whiteDensity, accepted, reason));
        }

        // Keep debug data so scanner can render contour/candidate result images.
        lastContours = new ArrayList<>(contours);
        lastContourDebugInfo = new ArrayList<>(contourDebugInfo);
        lastCandidateRects = new ArrayList<>(candidateRects);
        lastCandidateCenters = new ArrayList<>(candidateCenters);
        
        hierarchy.release();
        LOGGER.info("Marker detection candidates=" + candidates.size());
        
        // Assign 4 best candidates to corners
        List<Point> corners = assignToCorners(candidates, imageWidth, imageHeight);
        LOGGER.info("Marker detection END - assigned corners=" + corners.size());
        return corners;
    }

    public List<MatOfPoint> getLastContours() {
        return new ArrayList<>(lastContours);
    }

    public List<Rect> getLastCandidateRects() {
        return new ArrayList<>(lastCandidateRects);
    }

    public List<ContourDebugInfo> getLastContourDebugInfo() {
        return new ArrayList<>(lastContourDebugInfo);
    }

    public List<Point> getLastCandidateCenters() {
        return new ArrayList<>(lastCandidateCenters);
    }

    public void setCornerSearchRadius(double radius) {
        if (radius > 0) {
            this.cornerSearchRadius = radius;
        }
    }

    public void setCornerSearchStepLength(double stepLength) {
        if (stepLength > 0) {
            this.cornerSearchStepLength = stepLength;
        }
    }

    public void setCornerSearchMinCandidates(int minCandidates) {
        if (minCandidates > 0) {
            this.cornerSearchMinCandidates = minCandidates;
        }
    }

    /**
     * Assign marker candidates to the 4 page corners.
     * Returns points in order: [TL, TR, BR, BL]
     */
    private List<Point> assignToCorners(List<MarkerCandidate> candidates, 
                                        int width, int height) {
        if (candidates.size() < 4) {
            LOGGER.warning("Marker assignment failed - fewer than 4 markers: " + candidates.size());
            throw new IllegalArgumentException("Found fewer than 4 markers. Found: " + candidates.size());
        }
        LOGGER.info("Marker assignment strategy=radius-scoped-geometric radius=" + cornerSearchRadius
            + " step=" + cornerSearchStepLength + " minCandidates=" + cornerSearchMinCandidates);
        return assignCornersByGeometry(candidates, width, height);
    }

    /**
     * Priority strategy requested by current sheet profile:
     * C0->BL, C1->BR, C(n-1)->TL, C(n-2)->TR.
     */
    private List<Point> assignCornersByContourOrder(List<MarkerCandidate> candidates,
                                                    int width,
                                                    int height) {
        int n = candidates.size();
        MarkerCandidate brCandidate = candidates.get(0);
        MarkerCandidate blCandidate = candidates.get(1);
        MarkerCandidate trCandidate = candidates.get(n - 1);
        MarkerCandidate tlCandidate = candidates.get(n - 2);

        Point tl = tlCandidate.center;
        Point tr = trCandidate.center;
        Point br = brCandidate.center;
        Point bl = blCandidate.center;

        List<Point> result = new ArrayList<>();
        result.add(tl);
        result.add(tr);
        result.add(br);
        result.add(bl);

        LOGGER.info("Marker assignment strategy=contour-order [TL,TR,BR,BL]=[C" + (n - 1) + ",C" + (n - 2) + ",C1,C0]");
        return result;
    }


    private List<Point> assignCornersByGeometry(List<MarkerCandidate> candidates,
                                                int width,
                                                int height) {
        
        // Sort by distance to each corner and pick best match
        Set<MarkerCandidate> used = new HashSet<>();

        MarkerCandidate tlCandidate = findClosestToCorner(candidates, 0, 0, used);          // Top-left
        used.add(tlCandidate);
        MarkerCandidate trCandidate = findClosestToCorner(candidates, width, 0, used);      // Top-right
        used.add(trCandidate);

        Point tl = tlCandidate.center;
        Point tr = trCandidate.center;
        // Bottom corners now follow nearest-corner strategy instead of pair scoring.
        MarkerCandidate blCandidate = findClosestToCorner(candidates, 0, height, used);
        used.add(blCandidate);
        MarkerCandidate brCandidate = findClosestToCorner(candidates, width, height, used);
        Point bl = blCandidate.center;
        Point br = brCandidate.center;

        List<Point> result = new ArrayList<>();
        result.add(tl);
        result.add(tr);
        result.add(br);
        result.add(bl);

        LOGGER.fine("Marker assignment complete - TL=" + pointToString(tl)
            + ", TR=" + pointToString(tr)
            + ", BR=" + pointToString(br)
            + ", BL=" + pointToString(bl));
        
        return result;
    }

    /**
     * Find the candidate closest to a given corner.
     */
    private MarkerCandidate findClosestToCorner(List<MarkerCandidate> candidates,
                                                int cornerX,
                                                int cornerY,
                                                Set<MarkerCandidate> used) {
        List<MarkerCandidate> scopedCandidates = collectCornerScopedCandidates(candidates, cornerX, cornerY, used);
        if (!scopedCandidates.isEmpty()) {
            return nearestCandidate(scopedCandidates, cornerX, cornerY);
        }

        LOGGER.warning("Corner scoped search empty at corner=" + cornerX + "," + cornerY + ", fallback to full candidate pool");
        return nearestCandidate(candidates, cornerX, cornerY, used);
    }

    private List<MarkerCandidate> collectCornerScopedCandidates(List<MarkerCandidate> candidates,
                                                                int cornerX,
                                                                int cornerY,
                                                                Set<MarkerCandidate> used) {
        List<MarkerCandidate> scoped = new ArrayList<>();
        double radius = cornerSearchRadius;
        double maxRadius = maxDistanceToAnyCandidate(candidates, cornerX, cornerY, used);
        if (maxRadius <= 0.0) {
            return scoped;
        }

        while (radius <= maxRadius + 1e-6) {
            scoped.clear();
            for (MarkerCandidate candidate : candidates) {
                if (used.contains(candidate)) {
                    continue;
                }
                double distance = distance(candidate.center, new Point(cornerX, cornerY));
                if (distance <= radius) {
                    scoped.add(candidate);
                }
            }

            // Stop as soon as we have enough local candidates.
            if (scoped.size() >= cornerSearchMinCandidates) {
                return new ArrayList<>(scoped);
            }
            radius += cornerSearchStepLength;
        }

        return scoped;
    }

    private MarkerCandidate nearestCandidate(List<MarkerCandidate> candidates,
                                             int cornerX,
                                             int cornerY,
                                             Set<MarkerCandidate> used) {
        double minDistance = Double.MAX_VALUE;
        MarkerCandidate closest = null;

        for (MarkerCandidate candidate : candidates) {
            if (used.contains(candidate)) {
                continue;
            }
            double dx = candidate.center.x - cornerX;
            double dy = candidate.center.y - cornerY;
            double distance = Math.sqrt(dx * dx + dy * dy);
            
            if (distance < minDistance) {
                minDistance = distance;
                closest = candidate;
            }
        }
        
        if (closest == null) {
            LOGGER.warning("Marker assignment failed for corner=" + cornerX + "," + cornerY);
            throw new IllegalArgumentException("Could not find marker for corner");
        }

        return closest;
    }

    private MarkerCandidate nearestCandidate(List<MarkerCandidate> candidates,
                                             int cornerX,
                                             int cornerY) {
        double minDistance = Double.MAX_VALUE;
        MarkerCandidate closest = null;
        for (MarkerCandidate candidate : candidates) {
            double dx = candidate.center.x - cornerX;
            double dy = candidate.center.y - cornerY;
            double distance = Math.sqrt(dx * dx + dy * dy);
            if (distance < minDistance) {
                minDistance = distance;
                closest = candidate;
            }
        }
        if (closest == null) {
            LOGGER.warning("Marker assignment failed for corner=" + cornerX + "," + cornerY + " (empty scoped candidates)");
            throw new IllegalArgumentException("Could not find marker for corner");
        }
        return closest;
    }

    private double maxDistanceToAnyCandidate(List<MarkerCandidate> candidates,
                                             int cornerX,
                                             int cornerY,
                                             Set<MarkerCandidate> used) {
        double max = 0.0;
        Point corner = new Point(cornerX, cornerY);
        for (MarkerCandidate candidate : candidates) {
            if (used.contains(candidate)) {
                continue;
            }
            max = Math.max(max, distance(candidate.center, corner));
        }
        return max;
    }

    private BottomPair findBottomPair(List<MarkerCandidate> candidates,
                                      MarkerCandidate tl,
                                      MarkerCandidate tr,
                                      Set<MarkerCandidate> used,
                                      int width,
                                      int height) {
        double topY = Math.max(tl.center.y, tr.center.y);
        List<MarkerCandidate> pool = new ArrayList<>();

        for (MarkerCandidate candidate : candidates) {
            if (used.contains(candidate)) {
                continue;
            }
            if (candidate.center.y > topY + MIN_BOTTOM_VERTICAL_GAP) {
                pool.add(candidate);
            }
        }

        if (pool.size() < 2) {
            LOGGER.warning("Bottom pair pool too small, fallback to nearest bottom corners");
            MarkerCandidate blFallback = findClosestToCorner(candidates, 0, height, used);
            used.add(blFallback);
            MarkerCandidate brFallback = findClosestToCorner(candidates, width, height, used);
            return orderBottomPair(blFallback, brFallback);
        }

        pool.sort((a, b) -> Double.compare(b.center.y, a.center.y));
        if (pool.size() > MAX_BOTTOM_POOL) {
            pool = new ArrayList<>(pool.subList(0, MAX_BOTTOM_POOL));
        }

        BottomPair bestPair = null;
        double bestScore = -Double.MAX_VALUE;
        for (int i = 0; i < pool.size(); i++) {
            for (int j = i + 1; j < pool.size(); j++) {
                BottomPair pair = orderBottomPair(pool.get(i), pool.get(j));
                if (!isBottomPairValid(pair, tl, tr)) {
                    continue;
                }

                double score = scoreBottomPair(pair, tl, tr, width, height);
                if (score > bestScore) {
                    bestScore = score;
                    bestPair = pair;
                }
            }
        }

        if (bestPair == null) {
            LOGGER.warning("No valid bottom pair from parallelogram scoring, fallback to nearest bottom corners");
            MarkerCandidate blFallback = findClosestToCorner(candidates, 0, height, used);
            used.add(blFallback);
            MarkerCandidate brFallback = findClosestToCorner(candidates, width, height, used);
            return orderBottomPair(blFallback, brFallback);
        }

        return bestPair;
    }

    private BottomPair orderBottomPair(MarkerCandidate a, MarkerCandidate b) {
        if (a.center.x <= b.center.x) {
            return new BottomPair(a, b);
        }
        return new BottomPair(b, a);
    }

    private boolean isBottomPairValid(BottomPair pair, MarkerCandidate tl, MarkerCandidate tr) {
        return pair.bl.center.y > tl.center.y
            && pair.br.center.y > tr.center.y
            && pair.bl.center.x < pair.br.center.x;
    }

    private double scoreBottomPair(BottomPair pair,
                                   MarkerCandidate tl,
                                   MarkerCandidate tr,
                                   int width,
                                   int height) {
        double topWidth = distance(tl.center, tr.center);
        double bottomWidth = distance(pair.bl.center, pair.br.center);

        Point predictedBR = new Point(
            tr.center.x + (pair.bl.center.x - tl.center.x),
            tr.center.y + (pair.bl.center.y - tl.center.y)
        );
        Point predictedBL = new Point(
            tl.center.x + (pair.br.center.x - tr.center.x),
            tl.center.y + (pair.br.center.y - tr.center.y)
        );

        double parallelogramError = (distance(pair.br.center, predictedBR)
            + distance(pair.bl.center, predictedBL)) / 2.0;
        double normalizedParaError = parallelogramError / Math.max(width, height);

        double widthPenalty = Math.abs(bottomWidth - topWidth) / Math.max(topWidth, 1.0);

        double bottomness = (pair.bl.center.y + pair.br.center.y) / 2.0;
        double normalizedBottomness = bottomness / Math.max(height, 1.0);

        // Higher is better: favor bottom-most pair that still matches top edge geometry.
        return normalizedBottomness * 2.0 - widthPenalty - normalizedParaError * 3.0;
    }

    private double distance(Point a, Point b) {
        double dx = a.x - b.x;
        double dy = a.y - b.y;
        return Math.sqrt(dx * dx + dy * dy);
    }

    private boolean isMarkerQualityValid(double extent, double solidity, double whiteDensity) {
        return extent >= MIN_EXTENT
            && solidity >= MIN_SOLIDITY
            && whiteDensity >= MIN_WHITE_DENSITY;
    }

    private double computeWhiteDensity(Mat binary, Rect rect) {
        Mat roi = binary.submat(rect);
        try {
            double whitePixels = Core.countNonZero(roi);
            return whitePixels / (rect.width * (double) rect.height);
        } finally {
            roi.release();
        }
    }

    private double computeSolidity(MatOfPoint contour, double area) {
        MatOfInt hull = new MatOfInt();
        MatOfPoint hullPoints = new MatOfPoint();
        try {
            Imgproc.convexHull(contour, hull);
            Point[] contourArray = contour.toArray();
            int[] hullIndices = hull.toArray();
            Point[] points = new Point[hullIndices.length];
            for (int i = 0; i < hullIndices.length; i++) {
                points[i] = contourArray[hullIndices[i]];
            }
            hullPoints.fromArray(points);
            double hullArea = Imgproc.contourArea(hullPoints);
            if (hullArea <= 0.0) {
                return 0.0;
            }
            return area / hullArea;
        } finally {
            hull.release();
            hullPoints.release();
        }
    }

    private String pointToString(Point point) {
        return String.format("(%.1f,%.1f)", point.x, point.y);
    }

    /**
     * Inner class to hold marker candidate information.
     */
    private static class MarkerCandidate {
        Point center;
        double area;
        Rect boundRect;
        double extent;
        double solidity;
        double whiteDensity;
        
        MarkerCandidate(Point center,
                        double area,
                        Rect boundRect,
                        double extent,
                        double solidity,
                        double whiteDensity) {
            this.center = center;
            this.area = area;
            this.boundRect = boundRect;
            this.extent = extent;
            this.solidity = solidity;
            this.whiteDensity = whiteDensity;
        }
    }

    private static class BottomPair {
        MarkerCandidate bl;
        MarkerCandidate br;

        BottomPair(MarkerCandidate bl, MarkerCandidate br) {
            this.bl = bl;
            this.br = br;
        }
    }

    public static class ContourDebugInfo {
        private final int contourIndex;
        private final Rect boundingRect;
        private final double area;
        private final double aspectRatio;
        private final double extent;
        private final double solidity;
        private final double whiteDensity;
        private final boolean accepted;
        private final String reason;

        ContourDebugInfo(int contourIndex,
                         Rect boundingRect,
                         double area,
                         double aspectRatio,
                         double extent,
                         double solidity,
                         double whiteDensity,
                         boolean accepted,
                         String reason) {
            this.contourIndex = contourIndex;
            this.boundingRect = boundingRect;
            this.area = area;
            this.aspectRatio = aspectRatio;
            this.extent = extent;
            this.solidity = solidity;
            this.whiteDensity = whiteDensity;
            this.accepted = accepted;
            this.reason = reason;
        }

        public int getContourIndex() {
            return contourIndex;
        }

        public Rect getBoundingRect() {
            return boundingRect;
        }

        public double getArea() {
            return area;
        }

        public double getAspectRatio() {
            return aspectRatio;
        }

        public double getExtent() {
            return extent;
        }

        public double getSolidity() {
            return solidity;
        }

        public double getWhiteDensity() {
            return whiteDensity;
        }

        public boolean isAccepted() {
            return accepted;
        }

        public String getReason() {
            return reason;
        }
    }
}

