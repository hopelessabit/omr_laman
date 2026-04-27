package edu.laman.omr_v2.debug;

import edu.laman.omr.MarkerDetector;
import edu.laman.omr.SheetLayout;
import edu.laman.omr.ImagePreprocessor;
import edu.laman.omr.model.QuestionRegion;
import edu.laman.omr_v2.ScanConfig;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.logging.Logger;
import java.util.logging.Level;

/**
 * Owns all optional debug image generation / file I/O.
 *
 * v2 goal: keep scan logic free of disk I/O decisions.
 */
public class DebugArtifactWriter {
    private static final Logger LOGGER = Logger.getLogger(DebugArtifactWriter.class.getName());

    // Marker candidate grouping constants (ported from v1; used for marker internals visualization)
    private static final double GUIDE_CLUSTER_TOLERANCE = 10.0;
    private static final int GUIDE_CLUSTER_MIN_SIZE = 3;
    private static final int HORIZONTAL_GROUP_MIN_SIZE = 2;
    private static final double VERTICAL_SPACING_TOLERANCE = 20.0;
    private static final double HORIZONTAL_SPACING_TOLERANCE = 20.0;
    private static final double HORIZONTAL_ROW_ATTACH_TOLERANCE = 30.0;
    private static final double HORIZONTAL_ROW_GROUP_TOLERANCE = GUIDE_CLUSTER_TOLERANCE * 10.0;
    private static final double HORIZONTAL_ROW_MERGE_TOLERANCE = 100;
    private static final double HORIZONTAL_ROW_SIGNATURE_TOLERANCE = 100;
    private static final boolean MULTI_ROW_ATTACH_ENABLED = true;

    private final ScanConfig config;

    public DebugArtifactWriter(ScanConfig config) {
        this.config = config;
    }

    /**
     * Equivalent to v1's "shouldSaveDebugOutputs": allows saving debug artifacts when either
     * debug is enabled or preprocess stage saving is enabled.
     */
    public boolean shouldSaveDebugOutputs() {
        return config != null && (config.isDebugEnabled() || config.isSavePreprocessStages());
    }

    public boolean isDebugEnabled() {
        return config != null && config.isDebugEnabled();
    }

    public boolean shouldSaveFinalResultImage() {
        return config != null
            && config.getFinalResultOutputDirectory() != null
            && !config.getFinalResultOutputDirectory().trim().isEmpty();
    }

    public void savePreprocessStages(ImagePreprocessor.PreprocessStages stages) {
        if (!shouldSaveDebugOutputs() || stages == null) {
            return;
        }
        if (config.isSavePreprocessStages()) {
            saveImage("01_gray.png", stages.getGray());
            saveImage("02_blurred.png", stages.getBlurred());
            saveImage("03_binary.png", stages.getBinary());
        } else {
            saveImage("01_binary.png", stages.getBinary());
        }
    }

    public void saveWarped(Mat warped) {
        if (!shouldSaveDebugOutputs()) {
            return;
        }
        saveImage("02_warped.png", warped);
    }

    public void saveWarpedBinary(Mat warpedBinary) {
        if (!shouldSaveDebugOutputs()) {
            return;
        }
        saveImage("03_warped_binary.png", warpedBinary);
    }

    public void saveMarkerArtifacts(Mat binary,
                                    List<Point> corners,
                                    int imageWidth,
                                    int imageHeight,
                                    MarkerDetector markerDetector) {
        if (!shouldSaveDebugOutputs()) {
            return;
        }
        saveMarkerDetectionImage("04_marker_detection.png", binary, corners, imageWidth, imageHeight);
        saveMarkerDebugImages(binary, corners, markerDetector);
    }

    public void saveLayoutArtifacts(Mat warpedBinary,
                                    Mat sourceBinary,
                                    List<QuestionRegion> questions,
                                    SheetLayout.LayoutCalibrationDebug calibrationDebug,
                                    List<Point> corners) {
        saveQuestionLayoutModelImage(
            "07_question_layout_model.png",
            warpedBinary,
            sourceBinary,
            questions,
            calibrationDebug,
            corners
        );
    }

    public void saveFinalArtifacts(String inputFilePath,
                                   Mat warpedBinary,
                                   ImagePreprocessor.PreprocessStages sourceStages,
                                   List<Point> corners,
                                   List<QuestionRegion> questions,
                                   Map<Integer, String> answers,
                                   Map<Integer, String> answerDiagnostics) {
        if ((questions == null || questions.isEmpty()) || warpedBinary == null || warpedBinary.empty()) {
            return;
        }

        if (shouldSaveDebugOutputs()) {
            saveFinalAnswerDebugImage("08_final_answers.png", warpedBinary, questions, answers, answerDiagnostics);
        }

        String finalResultOutputPath = resolveFinalResultImagePath(inputFilePath);
        Mat sourceGray = (sourceStages != null) ? sourceStages.getGray() : null;
        saveFinalAnswerCompareImage(
            "09_final_answers_compare.png",
            finalResultOutputPath,
            warpedBinary,
            sourceGray,
            corners,
            questions,
            answers
        );
    }

    public void saveImage(String filename, Mat image) {
        if (!shouldSaveDebugOutputs() || image == null || image.empty() || filename == null || filename.trim().isEmpty()) {
            return;
        }

        File outputDir = new File(config.getDebugOutputPath() == null ? "./debug" : config.getDebugOutputPath());
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create debug output directory: " + outputDir.getAbsolutePath());
            return;
        }

        String outputPath = new File(outputDir, filename).getAbsolutePath();
        if (!Imgcodecs.imwrite(outputPath, image)) {
            LOGGER.warning("Failed to save debug image: " + outputPath);
        }
    }

    private void saveImageAbsolute(String outputPath, Mat image) {
        if (outputPath == null || outputPath.trim().isEmpty() || image == null || image.empty()) {
            return;
        }

        File outputFile = new File(outputPath.trim());
        File outputDir = outputFile.getParentFile();
        if (outputDir != null && !outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create final result output directory: " + outputDir.getAbsolutePath());
            return;
        }

        if (!Imgcodecs.imwrite(outputFile.getAbsolutePath(), image)) {
            LOGGER.warning("Failed to save final result image: " + outputFile.getAbsolutePath());
        }
    }

    private String resolveFinalResultImagePath(String inputFilePath) {
        if (!shouldSaveFinalResultImage() || inputFilePath == null || inputFilePath.trim().isEmpty()) {
            return null;
        }

        File inputFile = new File(inputFilePath);
        String fileName = inputFile.getName();
        int dot = fileName.lastIndexOf('.');
        String baseName = dot > 0 ? fileName.substring(0, dot) : fileName;
        String outputName = baseName + "_result.png";

        File outputDir = new File(config.getFinalResultOutputDirectory().trim());
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create final result directory: " + outputDir.getAbsolutePath());
        }
        return new File(outputDir, outputName).getAbsolutePath();
    }

    /**
     * Save marker detection results as an annotated image.
     */
    private void saveMarkerDetectionImage(String filename,
                                          Mat binary,
                                          List<Point> corners,
                                          int imageWidth,
                                          int imageHeight) {
        if (!shouldSaveDebugOutputs() || binary == null || binary.empty()) {
            return;
        }

        Mat annotatedImage = new Mat();
        try {
            Imgproc.cvtColor(binary, annotatedImage, Imgproc.COLOR_GRAY2BGR);

            String[] cornerLabels = {"TL (Top-Left)", "TR (Top-Right)", "BR (Bottom-Right)", "BL (Bottom-Left)"};
            Scalar[] cornerColors = {
                new Scalar(0, 255, 0),
                new Scalar(0, 165, 255),
                new Scalar(255, 0, 0),
                new Scalar(255, 0, 255)
            };

            if (corners != null && corners.size() == 4) {
                for (int i = 0; i < 4; i++) {
                    Point corner = corners.get(i);
                    Scalar color = cornerColors[i];
                    String label = cornerLabels[i];

                    Imgproc.circle(annotatedImage, corner, 30, color, 3);
                    Imgproc.circle(annotatedImage, corner, 3, color, -1);

                    Imgproc.putText(
                        annotatedImage,
                        label,
                        new Point(corner.x + 40, corner.y - 10),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2
                    );

                    String coords = String.format(Locale.ROOT, "(%.0f, %.0f)", corner.x, corner.y);
                    Imgproc.putText(
                        annotatedImage,
                        coords,
                        new Point(corner.x + 40, corner.y + 20),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        color,
                        1
                    );
                }

                Imgproc.line(annotatedImage, corners.get(0), corners.get(1), new Scalar(200, 200, 200), 2);
                Imgproc.line(annotatedImage, corners.get(1), corners.get(2), new Scalar(200, 200, 200), 2);
                Imgproc.line(annotatedImage, corners.get(2), corners.get(3), new Scalar(200, 200, 200), 2);
                Imgproc.line(annotatedImage, corners.get(3), corners.get(0), new Scalar(200, 200, 200), 2);
            } else {
                String status = "Marker Detection FAILED - Expected 4 markers, found " + (corners != null ? corners.size() : 0);
                Imgproc.putText(
                    annotatedImage,
                    status,
                    new Point(20, 50),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    new Scalar(0, 0, 255),
                    2
                );
            }

            Imgproc.putText(
                annotatedImage,
                "Image: " + imageWidth + "x" + imageHeight,
                new Point(20, Math.max(20, annotatedImage.rows() - 20)),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.6,
                new Scalar(255, 255, 255),
                2
            );

            saveImage(filename, annotatedImage);
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Error saving marker detection image", e);
        } finally {
            annotatedImage.release();
        }
    }

    /**
     * Save marker detector internals: all contours and accepted candidates.
     */
    private void saveMarkerDebugImages(Mat binary, List<Point> corners, MarkerDetector markerDetector) {
        if (!shouldSaveDebugOutputs() || binary == null || binary.empty() || markerDetector == null) {
            return;
        }

        List<org.opencv.core.MatOfPoint> contours = markerDetector.getLastContours();
        List<MarkerDetector.ContourDebugInfo> contourInfo = markerDetector.getLastContourDebugInfo();
        List<Rect> candidateRects = markerDetector.getLastCandidateRects();
        List<Point> candidateCenters = markerDetector.getLastCandidateCenters();

        Set<Integer> excludedCornerIndices = findCornerCandidateIndices(candidateCenters, corners);
        CandidateGuideGrouping guideGrouping = analyzeCandidateGuideGrouping(candidateCenters, excludedCornerIndices);

        Mat contourImage = new Mat();
        Mat candidateImage = new Mat();
        try {
            final double contourScale = 2.0;
            final int scaledWidth = (int) Math.round(binary.cols() * contourScale);
            final int scaledHeight = (int) Math.round(binary.rows() * contourScale);
            final int panelTop = 28;
            final int panelBottomMargin = 20;
            final int lineHeight = 18;
            final int columnWidth = 630;
            int linesPerColumn = Math.max(1, (scaledHeight - panelTop - panelBottomMargin) / lineHeight);
            int totalMetricLines = (contourInfo != null ? contourInfo.size() : 0) + 1;
            int requiredColumns = Math.max(1, (int) Math.ceil((double) totalMetricLines / (double) linesPerColumn));
            final int panelWidth = Math.max(1300, requiredColumns * columnWidth + 30);

            Mat contourBase = new Mat();
            Imgproc.cvtColor(binary, contourBase, Imgproc.COLOR_GRAY2BGR);
            Mat contourBaseScaled = new Mat();
            Imgproc.resize(contourBase, contourBaseScaled, new Size(scaledWidth, scaledHeight), 0, 0, Imgproc.INTER_NEAREST);

            contourImage = Mat.zeros(scaledHeight, scaledWidth + panelWidth, CvType.CV_8UC3);
            Mat contourImageLeft = contourImage.submat(new Rect(0, 0, scaledWidth, scaledHeight));
            contourBaseScaled.copyTo(contourImageLeft);
            contourImageLeft.release();
            contourBase.release();
            contourBaseScaled.release();

            Imgproc.cvtColor(binary, candidateImage, Imgproc.COLOR_GRAY2BGR);

            Scalar verticalLineColor = new Scalar(255, 120, 0);
            Scalar horizontalLineColor = new Scalar(0, 200, 255);
            Scalar bothColor = new Scalar(255, 0, 255);
            Scalar noneColor = new Scalar(0, 255, 0);
            Scalar excludedColor = new Scalar(160, 160, 160);

            Map<Integer, Integer> verticalGroupByCandidate = buildGroupMembershipMap(guideGrouping.verticalClusters);
            Map<Integer, Integer> horizontalGroupByCandidate = buildGroupMembershipMap(guideGrouping.horizontalClusters);
            List<SectionOverlay> sectionOverlays = buildSectionOverlays(
                candidateCenters,
                guideGrouping,
                candidateImage.cols(),
                candidateImage.rows()
            );

            int sectionIntersectionCount = 0;
            for (SectionOverlay section : sectionOverlays) {
                Scalar sectionColor = getZoneColor(section.sectionIndex);
                int left = section.left;
                int right = section.right;
                int top = section.top;
                int bottom = section.bottom;

                Imgproc.rectangle(candidateImage, new Point(left, top), new Point(right, bottom), sectionColor, 2);
                Imgproc.putText(
                    candidateImage,
                    "S" + (section.sectionIndex + 1)
                        + " V=" + section.verticalClusters.size()
                        + " H=" + section.horizontalClusters.size(),
                    new Point(Math.max(6, left + 4), Math.max(18, top - 4)),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    sectionColor,
                    1
                );

                List<Integer> sectionXCenters = extractUniqueAxisCenters(candidateCenters, section.horizontalClusters, true);
                List<Integer> sectionYCenters = extractUniqueAxisCenters(candidateCenters, section.verticalClusters, false);

                for (Integer x : sectionXCenters) {
                    Imgproc.line(candidateImage, new Point(x, top), new Point(x, bottom), horizontalLineColor, 2);
                }
                for (Integer y : sectionYCenters) {
                    Imgproc.line(candidateImage, new Point(left, y), new Point(right, y), verticalLineColor, 2);
                }
                for (Integer x : sectionXCenters) {
                    for (Integer y : sectionYCenters) {
                        Imgproc.circle(candidateImage, new Point(x, y), 2, sectionColor, -1);
                        sectionIntersectionCount++;
                    }
                }
            }

            if (contours != null) {
                for (int i = 0; i < contours.size(); i++) {
                    org.opencv.core.MatOfPoint contour = contours.get(i);
                    Point[] points = contour.toArray();
                    Point[] scaledPoints = new Point[points.length];
                    for (int p = 0; p < points.length; p++) {
                        scaledPoints[p] = new Point(points[p].x * contourScale, points[p].y * contourScale);
                    }
                    org.opencv.core.MatOfPoint scaledContour = new org.opencv.core.MatOfPoint();
                    scaledContour.fromArray(scaledPoints);
                    Imgproc.drawContours(
                        contourImage,
                        Collections.singletonList(scaledContour),
                        0,
                        new Scalar(0, 255, 255),
                        1
                    );
                    if (contourInfo != null && i < contourInfo.size()) {
                        MarkerDetector.ContourDebugInfo info = contourInfo.get(i);
                        Rect rect = info.getBoundingRect();
                        Point labelPt = new Point(rect.x * contourScale, Math.max(14, rect.y * contourScale - 4));
                        Imgproc.putText(
                            contourImage,
                            "#" + info.getContourIndex(),
                            labelPt,
                            Imgproc.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            info.isAccepted() ? new Scalar(0, 255, 0) : new Scalar(0, 140, 255),
                            1
                        );
                    }
                    scaledContour.release();
                }
            }

            Imgproc.rectangle(
                contourImage,
                new Point(scaledWidth, 0),
                new Point(scaledWidth + panelWidth - 1, scaledHeight - 1),
                new Scalar(30, 30, 30),
                -1
            );

            int panelX = scaledWidth + 15;
            int panelY = panelTop;
            int maxPanelY = scaledHeight - panelBottomMargin;
            int maxColumns = Math.max(1, panelWidth / columnWidth);
            int currentColumn = 0;

            Imgproc.putText(
                contourImage,
                "Contour Metrics: idx area ar ext sol wd status(reason)",
                new Point(panelX, panelY),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.45,
                new Scalar(220, 220, 220),
                1
            );
            panelY += lineHeight;

            if (contourInfo != null) {
                for (MarkerDetector.ContourDebugInfo info : contourInfo) {
                    if (panelY > maxPanelY) {
                        currentColumn++;
                        if (currentColumn >= maxColumns) {
                            Imgproc.putText(
                                contourImage,
                                "...truncated " + (contourInfo.size() - info.getContourIndex()) + " lines",
                                new Point(panelX + currentColumn * columnWidth - columnWidth, maxPanelY),
                                Imgproc.FONT_HERSHEY_SIMPLEX,
                                0.45,
                                new Scalar(200, 200, 200),
                                1
                            );
                            break;
                        }
                        panelY = panelTop;
                    }

                    String line = String.format(
                        Locale.ROOT,
                        "#%d A=%.0f ar=%.2f ex=%.2f so=%.2f wd=%.2f %s(%s)",
                        info.getContourIndex(),
                        info.getArea(),
                        info.getAspectRatio(),
                        info.getExtent(),
                        info.getSolidity(),
                        info.getWhiteDensity(),
                        info.isAccepted() ? "OK" : "REJ",
                        info.getReason()
                    );
                    Imgproc.putText(
                        contourImage,
                        line,
                        new Point(panelX + currentColumn * columnWidth, panelY),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        info.isAccepted() ? new Scalar(120, 255, 120) : new Scalar(120, 190, 255),
                        1
                    );
                    panelY += lineHeight;
                }
            }

            Imgproc.putText(
                contourImage,
                "Contours: " + (contours != null ? contours.size() : 0) + "  Accepted: " + (candidateRects != null ? candidateRects.size() : 0),
                new Point(20, 30),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new Scalar(0, 255, 255),
                2
            );

            if (candidateRects != null && candidateCenters != null) {
                for (int i = 0; i < candidateRects.size(); i++) {
                    Rect rect = candidateRects.get(i);
                    Point center = candidateCenters.get(i);
                    boolean isExcluded = excludedCornerIndices.contains(i);
                    boolean inVertical = guideGrouping.verticalCandidateIndices.contains(i);
                    boolean inHorizontal = guideGrouping.horizontalCandidateIndices.contains(i);
                    int verticalGroup = verticalGroupByCandidate.getOrDefault(i, -1);
                    int horizontalGroup = horizontalGroupByCandidate.getOrDefault(i, -1);

                    String guideTag = isExcluded
                        ? "CORNER"
                        : (inVertical && inHorizontal
                            ? "V" + (verticalGroup + 1) + "/H" + (horizontalGroup + 1)
                            : (inVertical ? "V" + (verticalGroup + 1) : (inHorizontal ? "H" + (horizontalGroup + 1) : "N")));
                    Scalar stroke = isExcluded
                        ? excludedColor
                        : resolveCandidateGroupColor(inVertical, inHorizontal, verticalGroup, horizontalGroup, noneColor, bothColor);

                    Imgproc.rectangle(candidateImage, rect.tl(), rect.br(), stroke, 2);
                    Imgproc.circle(candidateImage, center, 3, stroke, -1);
                    Imgproc.putText(
                        candidateImage,
                        "C" + i + "[" + guideTag + "]",
                        new Point(rect.x, Math.max(15, rect.y - 5)),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        stroke,
                        1
                    );
                }
            }

            Imgproc.putText(
                candidateImage,
                "Candidates: " + (candidateRects != null ? candidateRects.size() : 0),
                new Point(20, 30),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new Scalar(0, 255, 0),
                2
            );
            Imgproc.putText(
                candidateImage,
                "Guide Groups - VLines=" + guideGrouping.verticalClusters.size()
                    + " HLines=" + guideGrouping.horizontalClusters.size()
                    + " VMembers=" + guideGrouping.verticalCandidateIndices.size()
                    + " HMembers=" + guideGrouping.horizontalCandidateIndices.size()
                    + " Sections=" + sectionOverlays.size()
                    + " Intersections=" + sectionIntersectionCount
                    + " ExcludedCorners=" + excludedCornerIndices.size(),
                new Point(20, 58),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.55,
                new Scalar(255, 255, 255),
                2
            );
            Imgproc.putText(
                candidateImage,
                "Legend: S#=section, orange=horizontal-from-vertical-members, cyan=vertical-from-horizontal-members",
                new Point(20, 84),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.50,
                new Scalar(230, 230, 230),
                1
            );

            saveImage("05_marker_contours.png", contourImage);
            saveImage("06_marker_candidates.png", candidateImage);
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save marker debug images", e);
        } finally {
            contourImage.release();
            candidateImage.release();
        }
    }

    /**
     * Save step-6 visualization: question layout and all bubble ROIs.
     */
    private void saveQuestionLayoutModelImage(String filename,
                                              Mat warpedBinary,
                                              Mat sourceBinary,
                                              List<QuestionRegion> questions,
                                              SheetLayout.LayoutCalibrationDebug calibrationDebug,
                                              List<Point> corners) {
        if (!shouldSaveDebugOutputs()
            || warpedBinary == null || warpedBinary.empty()
            || sourceBinary == null || sourceBinary.empty()
            || questions == null
            || corners == null || corners.size() != 4) {
            return;
        }

        Mat layoutImage = new Mat();
        try {
            Imgproc.cvtColor(warpedBinary, layoutImage, Imgproc.COLOR_GRAY2BGR);

            if (calibrationDebug != null) {
                boolean bothMarkerDerived = calibrationDebug.isRowGuidesUsed() && calibrationDebug.isColumnGuidesUsed();
                Scalar intersectionColor = bothMarkerDerived
                    ? new Scalar(0, 255, 0)
                    : new Scalar(0, 165, 255);

                int intersections = 0;
                List<SheetLayout.SectionGuideDebug> sectionGuides = calibrationDebug.getSections();

                if (sectionGuides != null && !sectionGuides.isEmpty()) {
                    for (int sectionIndex = 0; sectionIndex < sectionGuides.size(); sectionIndex++) {
                        SheetLayout.SectionGuideDebug section = sectionGuides.get(sectionIndex);
                        List<Integer> sectionRows = section.getRowYs();
                        List<List<Integer>> sectionBlocks = section.getBlockChoiceXs();
                        List<List<Integer>> sectionBlockRows = section.getBlockRowYs();
                        List<Point> verticalCandidates = section.getVerticalCandidates();
                        List<Point> horizontalCandidates = section.getHorizontalCandidates();

                        boolean hasGroupCandidates = verticalCandidates != null && !verticalCandidates.isEmpty()
                            && horizontalCandidates != null && !horizontalCandidates.isEmpty();

                        int minY = Integer.MAX_VALUE;
                        int maxY = Integer.MIN_VALUE;
                        int minX = Integer.MAX_VALUE;
                        int maxX = Integer.MIN_VALUE;

                        if (hasGroupCandidates) {
                            for (Point p : verticalCandidates) {
                                int y = (int) Math.round(p.y);
                                minY = Math.min(minY, y);
                                maxY = Math.max(maxY, y);
                            }
                            for (Point p : horizontalCandidates) {
                                int x = (int) Math.round(p.x);
                                minX = Math.min(minX, x);
                                maxX = Math.max(maxX, x);
                            }

                            int padX = 24;
                            int padY = 18;
                            int zoneLeft = clamp(minX - padX, 0, layoutImage.cols() - 1);
                            int zoneRight = clamp(maxX + padX, 0, layoutImage.cols() - 1);
                            int zoneTop = clamp(minY - padY, 0, layoutImage.rows() - 1);
                            int zoneBottom = clamp(maxY + padY, 0, layoutImage.rows() - 1);

                            for (Point p : horizontalCandidates) {
                                int x = clamp((int) Math.round(p.x), 0, layoutImage.cols() - 1);
                                Imgproc.line(layoutImage, new Point(x, zoneTop), new Point(x, zoneBottom), new Scalar(160, 0, 255), 3);
                            }
                            for (Point p : verticalCandidates) {
                                int y = clamp((int) Math.round(p.y), 0, layoutImage.rows() - 1);
                                Imgproc.line(layoutImage, new Point(zoneLeft, y), new Point(zoneRight, y), new Scalar(255, 120, 0), 3);
                            }

                            for (Point hPoint : horizontalCandidates) {
                                int x = clamp((int) Math.round(hPoint.x), 0, layoutImage.cols() - 1);
                                for (Point vPoint : verticalCandidates) {
                                    int y = clamp((int) Math.round(vPoint.y), 0, layoutImage.rows() - 1);
                                    Imgproc.circle(layoutImage, new Point(x, y), 3, intersectionColor, -1);
                                    intersections++;
                                }
                            }
                        } else {
                            for (Integer y : sectionRows) {
                                Imgproc.line(layoutImage, new Point(0, y), new Point(layoutImage.cols() - 1, y), new Scalar(255, 120, 0), 1);
                            }

                            Set<Integer> sectionXs = new java.util.TreeSet<>();
                            for (List<Integer> blockChoiceXs : sectionBlocks) {
                                sectionXs.addAll(blockChoiceXs);
                            }
                            for (Integer x : sectionXs) {
                                Imgproc.line(layoutImage, new Point(x, 0), new Point(x, layoutImage.rows() - 1), new Scalar(160, 0, 255), 1);
                            }

                            for (Integer y : sectionRows) {
                                minY = Math.min(minY, y);
                                maxY = Math.max(maxY, y);
                            }
                            for (List<Integer> blockChoiceXs : sectionBlocks) {
                                for (Integer x : blockChoiceXs) {
                                    minX = Math.min(minX, x);
                                    maxX = Math.max(maxX, x);
                                }
                            }
                        }

                        int zoneBottomY = Integer.MIN_VALUE;
                        for (int blockIndex = 0; blockIndex < sectionBlocks.size(); blockIndex++) {
                            List<Integer> blockChoiceXs = sectionBlocks.get(blockIndex);
                            List<Integer> blockRows = blockIndex < sectionBlockRows.size()
                                ? sectionBlockRows.get(blockIndex)
                                : sectionRows;

                            int blockMinX = Integer.MAX_VALUE;
                            int blockMaxX = Integer.MIN_VALUE;
                            for (Integer x : blockChoiceXs) {
                                blockMinX = Math.min(blockMinX, x);
                                blockMaxX = Math.max(blockMaxX, x);
                            }
                            int anchorY = Integer.MIN_VALUE;
                            for (Integer y : blockRows) {
                                anchorY = Math.max(anchorY, y);
                            }

                            if (!hasGroupCandidates) {
                                for (Integer x : blockChoiceXs) {
                                    for (Integer y : blockRows) {
                                        Imgproc.circle(layoutImage, new Point(x, y), 2, intersectionColor, -1);
                                        intersections++;
                                    }
                                }
                            }

                            if (anchorY > Integer.MIN_VALUE) {
                                zoneBottomY = Math.max(zoneBottomY, anchorY);
                            }

                            if (blockMinX < Integer.MAX_VALUE && anchorY > Integer.MIN_VALUE) {
                                int anchorX = (int) Math.round((blockMinX + blockMaxX) / 2.0);
                                Imgproc.circle(layoutImage, new Point(anchorX, anchorY), 5, new Scalar(255, 255, 0), 2);
                                String anchorLabel = String.format(Locale.ROOT, "B%d anchorY=%d", blockIndex + 1, anchorY);
                                Imgproc.putText(
                                    layoutImage,
                                    anchorLabel,
                                    new Point(Math.max(6, blockMinX - 12), Math.min(layoutImage.rows() - 6, anchorY + 22)),
                                    Imgproc.FONT_HERSHEY_SIMPLEX,
                                    0.42,
                                    new Scalar(255, 255, 0),
                                    1
                                );
                            }
                        }

                        if (minX < Integer.MAX_VALUE && minY < Integer.MAX_VALUE) {
                            int padX = 22;
                            int padY = 16;
                            int zoneMaxY = zoneBottomY > Integer.MIN_VALUE ? zoneBottomY : maxY;
                            Point tl = new Point(Math.max(0, minX - padX), Math.max(0, minY - padY));
                            Point br = new Point(Math.min(layoutImage.cols() - 1, maxX + padX), Math.min(layoutImage.rows() - 1, zoneMaxY + padY));
                            Imgproc.rectangle(layoutImage, tl, br, new Scalar(0, 215, 255), 2);

                            int choicesPerRow = 0;
                            for (List<Integer> block : sectionBlocks) {
                                choicesPerRow += block.size();
                            }
                            String sectionLabel = String.format(
                                Locale.ROOT,
                                "Z%d %s rows=%d blocks=%d choices/row=%d",
                                sectionIndex + 1,
                                section.getType(),
                                sectionRows.size(),
                                sectionBlocks.size(),
                                choicesPerRow
                            );
                            Imgproc.putText(
                                layoutImage,
                                sectionLabel,
                                new Point(Math.max(8, tl.x), Math.max(18, tl.y - 6)),
                                Imgproc.FONT_HERSHEY_SIMPLEX,
                                0.48,
                                new Scalar(0, 215, 255),
                                1
                            );
                        }
                    }
                } else {
                    for (Integer y : calibrationDebug.getRowYs()) {
                        Imgproc.line(layoutImage, new Point(0, y), new Point(layoutImage.cols() - 1, y), new Scalar(255, 120, 0), 1);
                    }

                    Set<Integer> uniqueColumnXs = new java.util.TreeSet<>();
                    for (List<Integer> blockChoiceXs : calibrationDebug.getBlockChoiceXs()) {
                        uniqueColumnXs.addAll(blockChoiceXs);
                    }
                    for (Integer x : uniqueColumnXs) {
                        Imgproc.line(layoutImage, new Point(x, 0), new Point(x, layoutImage.rows() - 1), new Scalar(160, 0, 255), 1);
                    }

                    for (List<Integer> blockChoiceXs : calibrationDebug.getBlockChoiceXs()) {
                        for (Integer x : blockChoiceXs) {
                            for (Integer y : calibrationDebug.getRowYs()) {
                                Imgproc.circle(layoutImage, new Point(x, y), 2, intersectionColor, -1);
                                intersections++;
                            }
                        }
                    }
                }

                Imgproc.putText(
                    layoutImage,
                    "Guide Intersections: " + intersections + " (" + (bothMarkerDerived ? "marker-derived" : "fallback-included") + ")",
                    new Point(20, 86),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    new Scalar(255, 255, 255),
                    2
                );
            }

            int bubbleCount = 0;
            for (QuestionRegion region : questions) {
                List<edu.laman.omr.model.Bubble> bubbles = region.getBubbles();
                if (bubbles == null || bubbles.isEmpty()) {
                    continue;
                }

                edu.laman.omr.model.Bubble firstBubble = bubbles.get(0);
                Rect anchor = firstBubble.getRoi();
                Imgproc.putText(
                    layoutImage,
                    formatQuestionLabel(region),
                    new Point(Math.max(2, anchor.x - 52), anchor.y + 18),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    new Scalar(0, 255, 255),
                    1
                );

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    Rect roi = bubble.getRoi();
                    Imgproc.rectangle(layoutImage, roi.tl(), roi.br(), new Scalar(0, 255, 0), 2);
                    Point center = new Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
                    Imgproc.circle(layoutImage, center, 3, new Scalar(0, 255, 255), -1);
                    Imgproc.putText(
                        layoutImage,
                        bubble.getChoice(),
                        new Point(roi.x + 4, Math.max(12, roi.y - 4)),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        new Scalar(255, 200, 0),
                        1
                    );
                    bubbleCount++;
                }
            }

            Imgproc.putText(
                layoutImage,
                "Layout Model - Questions: " + questions.size() + ", Bubbles: " + bubbleCount,
                new Point(20, 30),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new Scalar(255, 255, 255),
                2
            );
            if (calibrationDebug != null) {
                Imgproc.putText(
                    layoutImage,
                    "RowGuides=" + calibrationDebug.isRowGuidesUsed() + ", ColGuides=" + calibrationDebug.isColumnGuidesUsed(),
                    new Point(20, 58),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    new Scalar(255, 255, 255),
                    2
                );
            }

            saveImage(filename, layoutImage);
            Mat layoutOnSource = projectWarpedLayoutToSource(layoutImage, sourceBinary, corners);
            saveImage(appendFilenameSuffix(filename, "_source"), layoutOnSource);
            layoutOnSource.release();
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save question layout model image", e);
        } finally {
            layoutImage.release();
        }
    }

    private Mat projectWarpedLayoutToSource(Mat warpedLayout, Mat sourceBinary, List<Point> corners) {
        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            new Point(0, 0),
            new Point(config.getNormalizedWidth() - 1, 0),
            new Point(config.getNormalizedWidth() - 1, config.getNormalizedHeight() - 1),
            new Point(0, config.getNormalizedHeight() - 1)
        );
        org.opencv.core.MatOfPoint2f dstPts = new org.opencv.core.MatOfPoint2f(
            corners.get(0),
            corners.get(1),
            corners.get(2),
            corners.get(3)
        );

        Mat transform = new Mat();
        Mat projected = new Mat();
        try {
            transform = Imgproc.getPerspectiveTransform(srcPts, dstPts);
            Imgproc.warpPerspective(
                warpedLayout,
                projected,
                transform,
                new Size(sourceBinary.cols(), sourceBinary.rows()),
                Imgproc.INTER_LINEAR,
                org.opencv.core.Core.BORDER_CONSTANT,
                new Scalar(0, 0, 0)
            );
            return projected;
        } finally {
            transform.release();
            srcPts.release();
            dstPts.release();
        }
    }

    private String appendFilenameSuffix(String filename, String suffix) {
        if (filename == null || filename.isEmpty() || suffix == null || suffix.isEmpty()) {
            return filename;
        }
        int dot = filename.lastIndexOf('.');
        if (dot <= 0 || dot == filename.length() - 1) {
            return filename + suffix;
        }
        return filename.substring(0, dot) + suffix + filename.substring(dot);
    }

    /**
     * Save final step visualization with interpreted answers highlighted in blue.
     */
    private void saveFinalAnswerDebugImage(String filename,
                                           Mat warpedBinary,
                                           List<QuestionRegion> questions,
                                           Map<Integer, String> answers,
                                           Map<Integer, String> answerDiagnostics) {
        if (!shouldSaveDebugOutputs() || warpedBinary == null || warpedBinary.empty() || questions == null) {
            return;
        }

        Mat finalImage = new Mat();
        try {
            Imgproc.cvtColor(warpedBinary, finalImage, Imgproc.COLOR_GRAY2BGR);

            int answeredCount = 0;
            int bubbleCount = 0;

            for (QuestionRegion region : questions) {
                int qNum = region.getQuestionNumber();
                String answer = answers != null ? answers.get(qNum) : null;
                String diagnostic = answerDiagnostics != null ? answerDiagnostics.get(qNum) : null;
                List<edu.laman.omr.model.Bubble> bubbles = region.getBubbles();
                if (bubbles == null || bubbles.isEmpty()) {
                    continue;
                }
                boolean shortAnswerRegion = isShortAnswerRegion(bubbles);
                String expected = expectedAnswerForRegion(region, shortAnswerRegion);
                Map<Integer, String> selectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(answer)
                    : Collections.emptyMap();

                if (answer != null && !answer.trim().isEmpty() && !"BLANK".equalsIgnoreCase(answer)) {
                    answeredCount++;
                }

                edu.laman.omr.model.Bubble firstBubble = bubbles.get(0);
                Rect firstRoi = firstBubble.getRoi();
                String label = formatQuestionLabel(region) + "=" + (answer == null ? "-" : answer);
                if (diagnostic != null && !diagnostic.trim().isEmpty()) {
                    label = label + " [" + diagnostic + "]";
                }
                Imgproc.putText(
                    finalImage,
                    label,
                    new Point(Math.max(4, firstRoi.x - 60), Math.max(14, firstRoi.y - 4)),
                    Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    new Scalar(0, 255, 255),
                    1
                );

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    Rect roi = bubble.getRoi();
                    boolean selected;
                    if (shortAnswerRegion) {
                        ParsedShortBubbleChoice parsedChoice = parseShortBubbleChoice(bubble.getChoice());
                        if (parsedChoice == null) {
                            selected = false;
                        } else {
                            String selectedSymbol = selectedShortByColumn.get(parsedChoice.column);
                            selected = parsedChoice.symbol.equals(selectedSymbol);
                        }
                    } else {
                        selected = isSelectedChoice(answer, bubble.getChoice());
                    }

                    Scalar stroke = selected
                        ? new Scalar(255, 0, 0)
                        : new Scalar(0, 220, 0);

                    Imgproc.rectangle(finalImage, roi.tl(), roi.br(), stroke, 2);

                    Point center = new Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
                    Imgproc.circle(finalImage, center, 2, stroke, -1);
                    Imgproc.putText(
                        finalImage,
                        bubble.getChoice(),
                        new Point(roi.x + 4, Math.max(12, roi.y - 3)),
                        Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        stroke,
                        1
                    );
                    bubbleCount++;
                }

                Point expectedCenter = findExpectedBubbleCenter(bubbles, expected);
                if (expectedCenter != null) {
                    Imgproc.circle(finalImage, expectedCenter, 7, new Scalar(0, 255, 0), 2);
                }
            }

            Imgproc.putText(
                finalImage,
                "Final Result - Questions: " + questions.size() + ", Answered: " + answeredCount + ", Bubbles: " + bubbleCount,
                new Point(20, 30),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.75,
                new Scalar(255, 255, 255),
                2
            );
            Imgproc.putText(
                finalImage,
                "Blue = interpreted answer, Green = expected answer",
                new Point(20, 58),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.62,
                new Scalar(255, 0, 0),
                2
            );

            saveImage(filename, finalImage);
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save final answer image", e);
        } finally {
            finalImage.release();
        }
    }

    /**
     * Save compare-focused final visualization with only filled circles.
     */
    private void saveFinalAnswerCompareImage(String filename,
                                             String finalResultOutputPath,
                                             Mat warpedBinary,
                                             Mat sourceGray,
                                             List<Point> corners,
                                             List<QuestionRegion> questions,
                                             Map<Integer, String> answers) {
        boolean saveDebugOutputs = shouldSaveDebugOutputs();
        boolean saveFinalResultImage = finalResultOutputPath != null && !finalResultOutputPath.trim().isEmpty();
        if ((!saveDebugOutputs && !saveFinalResultImage) || warpedBinary == null || warpedBinary.empty() || questions == null) {
            return;
        }

        Mat compareImage = new Mat();
        Mat warpedToSource = null;
        try {
            boolean drawOnSource = sourceGray != null && !sourceGray.empty() && corners != null && corners.size() == 4;
            if (drawOnSource) {
                Imgproc.cvtColor(sourceGray, compareImage, Imgproc.COLOR_GRAY2BGR);
                warpedToSource = buildWarpedToSourceTransform(corners);
            } else {
                Imgproc.cvtColor(warpedBinary, compareImage, Imgproc.COLOR_GRAY2BGR);
            }

            int wrongCount = 0;
            int expectedCount = 0;
            int expectedMissingCount = 0;
            int expectedRadius = config.getCompareOverlayCircleRadius();
            int wrongRadius = Math.max(1, config.getCompareOverlayCircleRadius() - 1);

            for (QuestionRegion region : questions) {
                if (region == null || region.getBubbles() == null || region.getBubbles().isEmpty()) {
                    continue;
                }

                String answer = answers != null ? answers.get(region.getQuestionNumber()) : null;
                List<edu.laman.omr.model.Bubble> bubbles = region.getBubbles();

                boolean shortAnswerRegion = isShortAnswerRegion(bubbles);
                String expected = expectedAnswerForRegion(region, shortAnswerRegion);
                if (!hasExpectedAnswer(expected)) {
                    continue;
                }
                boolean missingScannedAnswer = isMissingScannedAnswer(answer);
                Map<Integer, String> expectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(expected)
                    : Collections.emptyMap();
                Map<Integer, String> selectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(answer)
                    : Collections.emptyMap();

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    Rect roi = bubble.getRoi();
                    Point center = new Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
                    if (warpedToSource != null) {
                        center = mapPointWithHomography(center, warpedToSource, compareImage.cols(), compareImage.rows());
                        if (center == null) {
                            continue;
                        }
                    }

                    boolean expectedSelected = false;
                    boolean answerSelected = false;
                    if (shortAnswerRegion) {
                        ParsedShortBubbleChoice parsedChoice = parseShortBubbleChoice(bubble.getChoice());
                        if (parsedChoice != null) {
                            String expectedSymbol = expectedShortByColumn.get(parsedChoice.column);
                            String selectedSymbol = selectedShortByColumn.get(parsedChoice.column);
                            expectedSelected = parsedChoice.symbol.equals(expectedSymbol);
                            answerSelected = parsedChoice.symbol.equals(selectedSymbol);
                        }
                    } else {
                        String bubbleChoice = bubble.getChoice() != null
                            ? bubble.getChoice().trim().toUpperCase(Locale.ROOT)
                            : "";
                        String normalizedExpected = expected != null
                            ? expected.trim().toUpperCase(Locale.ROOT)
                            : "";
                        expectedSelected = !normalizedExpected.isEmpty() && normalizedExpected.equals(bubbleChoice);
                        answerSelected = isSelectedChoice(answer, bubble.getChoice());
                    }

                    if (expectedSelected) {
                        Scalar expectedColor = missingScannedAnswer
                            ? new Scalar(255, 0, 0)
                            : new Scalar(0, 255, 0);
                        Imgproc.circle(compareImage, center, expectedRadius, expectedColor, -1);
                        expectedCount++;
                        if (missingScannedAnswer) {
                            expectedMissingCount++;
                        }
                    }

                    if (answerSelected && !expectedSelected) {
                        Imgproc.circle(compareImage, center, wrongRadius, new Scalar(0, 0, 255), -1);
                        wrongCount++;
                    }
                }
            }

            Imgproc.putText(
                compareImage,
                "Compare - Green: Expected, Blue: Expected (Missing SA), Red: Wrong",
                new Point(20, 30),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.75,
                new Scalar(255, 255, 255),
                2
            );
            Imgproc.putText(
                compareImage,
                "Wrong=" + wrongCount + ", Expected=" + expectedCount + ", MissingSAExpected=" + expectedMissingCount
                    + ", Radius=" + config.getCompareOverlayCircleRadius(),
                new Point(20, 58),
                Imgproc.FONT_HERSHEY_SIMPLEX,
                0.62,
                new Scalar(255, 255, 255),
                2
            );

            if (saveDebugOutputs) {
                saveImage(filename, compareImage);
            }

            savePointSummaryImage("10_point.png", finalResultOutputPath, compareImage, warpedToSource, corners, questions, answers);
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save final compare image", e);
        } finally {
            compareImage.release();
            if (warpedToSource != null) {
                warpedToSource.release();
            }
        }
    }

    private Mat buildWarpedToSourceTransform(List<Point> corners) {
        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            new Point(0, 0),
            new Point(config.getNormalizedWidth() - 1, 0),
            new Point(config.getNormalizedWidth() - 1, config.getNormalizedHeight() - 1),
            new Point(0, config.getNormalizedHeight() - 1)
        );
        org.opencv.core.MatOfPoint2f dstPts = new org.opencv.core.MatOfPoint2f(
            corners.get(0),
            corners.get(1),
            corners.get(2),
            corners.get(3)
        );
        try {
            return Imgproc.getPerspectiveTransform(srcPts, dstPts);
        } finally {
            srcPts.release();
            dstPts.release();
        }
    }

    private Point mapPointWithHomography(Point point, Mat homography, int maxCols, int maxRows) {
        if (point == null || homography == null || homography.empty()) {
            return null;
        }

        double h00 = homography.get(0, 0)[0];
        double h01 = homography.get(0, 1)[0];
        double h02 = homography.get(0, 2)[0];
        double h10 = homography.get(1, 0)[0];
        double h11 = homography.get(1, 1)[0];
        double h12 = homography.get(1, 2)[0];
        double h20 = homography.get(2, 0)[0];
        double h21 = homography.get(2, 1)[0];
        double h22 = homography.get(2, 2)[0];

        double w = h20 * point.x + h21 * point.y + h22;
        if (Math.abs(w) < 1e-6) {
            return null;
        }

        double x = (h00 * point.x + h01 * point.y + h02) / w;
        double y = (h10 * point.x + h11 * point.y + h12) / w;

        double clampedX = Math.max(0, Math.min(maxCols - 1, x));
        double clampedY = Math.max(0, Math.min(maxRows - 1, y));
        return new Point(clampedX, clampedY);
    }

    private String formatQuestionLabel(QuestionRegion region) {
        return buildSectionQuestionLabel(region);
    }

    private String buildSectionQuestionLabel(QuestionRegion region) {
        if (region == null) {
            return "Q?";
        }
        int section = region.getSectionIndex() > 0 ? region.getSectionIndex() : 1;
        if (region.getGroupedQuestionNumber() > 0) {
            String grouped = "S" + section + "-Q" + region.getGroupedQuestionNumber();
            if (region.getGroupedQuestionSuffix() != null && !region.getGroupedQuestionSuffix().trim().isEmpty()) {
                grouped = grouped + "-" + region.getGroupedQuestionSuffix().toUpperCase(Locale.ROOT);
            }
            return grouped;
        }
        if (region.getSectionIndex() > 0 && region.getSectionQuestionNumber() > 0) {
            return "S" + section + "-Q" + region.getSectionQuestionNumber();
        }
        return "Q" + region.getQuestionNumber();
    }

    private String expectedAnswerForRegion(QuestionRegion region, boolean shortAnswerRegion) {
        Map<String, String> expectedAnswersByLabel = config != null ? config.getExpectedAnswersByLabel() : null;
        if (region == null || expectedAnswersByLabel == null || expectedAnswersByLabel.isEmpty()) {
            return null;
        }

        String label = buildSectionQuestionLabel(region);
        String expected = findExpectedAnswerByLabel(label);

        if ((expected == null || expected.trim().isEmpty()) && shortAnswerRegion) {
            int shortQuestionNumber = region.getGroupedQuestionNumber() > 0
                ? region.getGroupedQuestionNumber()
                : region.getSectionQuestionNumber();
            if (shortQuestionNumber <= 0) {
                shortQuestionNumber = region.getQuestionNumber();
            }
            expected = findExpectedAnswerByLabel("S3-Q" + shortQuestionNumber);
        }

        if (expected != null && !expected.trim().isEmpty()) {
            return expected.trim().toUpperCase(Locale.ROOT);
        }
        return null;
    }

    private String findExpectedAnswerByLabel(String label) {
        Map<String, String> expectedAnswersByLabel = config != null ? config.getExpectedAnswersByLabel() : null;
        if (label == null || label.trim().isEmpty() || expectedAnswersByLabel == null || expectedAnswersByLabel.isEmpty()) {
            return null;
        }
        String trimmed = label.trim();
        String direct = expectedAnswersByLabel.get(trimmed);
        if (direct != null && !direct.trim().isEmpty()) {
            return direct;
        }

        for (Map.Entry<String, String> entry : expectedAnswersByLabel.entrySet()) {
            String key = entry.getKey();
            String value = entry.getValue();
            if (key == null || value == null || value.trim().isEmpty()) {
                continue;
            }
            if (trimmed.equalsIgnoreCase(key.trim())) {
                return value;
            }
        }
        return null;
    }

    private Point findExpectedBubbleCenter(List<edu.laman.omr.model.Bubble> bubbles, String expected) {
        if (bubbles == null || bubbles.isEmpty() || expected == null || expected.trim().isEmpty()) {
            return null;
        }
        String expectedChoice = expected.trim().toUpperCase(Locale.ROOT);
        for (edu.laman.omr.model.Bubble bubble : bubbles) {
            if (bubble == null || bubble.getChoice() == null) {
                continue;
            }
            if (!expectedChoice.equals(bubble.getChoice().trim().toUpperCase(Locale.ROOT))) {
                continue;
            }
            Rect roi = bubble.getRoi();
            return new Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
        }
        return null;
    }

    private boolean isShortAnswerRegion(List<edu.laman.omr.model.Bubble> bubbles) {
        if (bubbles == null || bubbles.isEmpty()) {
            return false;
        }
        for (edu.laman.omr.model.Bubble bubble : bubbles) {
            ParsedShortBubbleChoice parsed = parseShortBubbleChoice(bubble != null ? bubble.getChoice() : null);
            if (parsed != null) {
                return true;
            }
        }
        return false;
    }

    private Map<Integer, String> parseShortAnswerValueByColumn(String value) {
        Map<Integer, String> byColumn = new HashMap<>();
        if (value == null) {
            return byColumn;
        }
        String normalized = value.trim();
        if (normalized.isEmpty()) {
            return byColumn;
        }
        String upper = normalized.toUpperCase(Locale.ROOT);
        if ("BLANK".equals(upper) || "NO_ANSWER".equals(upper)
            || "INVALID_SHORT".equals(upper) || "MULTI".equals(upper)) {
            return byColumn;
        }
        normalized = normalized.replace('.', ',');

        int column = 1;
        for (int i = 0; i < normalized.length() && column <= 4; i++) {
            char raw = normalized.charAt(i);
            if (Character.isWhitespace(raw)) {
                continue;
            }

            char ch = normalizeShortAnswerSymbol(raw);
            if (ch == '-' || ch == ',' || Character.isDigit(ch)) {
                byColumn.put(column, String.valueOf(ch));
            }
            column++;
        }
        return byColumn;
    }

    private char normalizeShortAnswerSymbol(char symbol) {
        if (symbol == '.') {
            return ',';
        }
        if (symbol == 'o' || symbol == 'O') {
            return '0';
        }
        return symbol;
    }

    private ParsedShortBubbleChoice parseShortBubbleChoice(String bubbleChoice) {
        if (bubbleChoice == null) {
            return null;
        }
        String normalized = bubbleChoice.trim();
        if (!normalized.startsWith("C") || !normalized.contains(":")) {
            return null;
        }
        int sep = normalized.indexOf(':');
        if (sep <= 1 || sep >= normalized.length() - 1) {
            return null;
        }
        try {
            int column = Integer.parseInt(normalized.substring(1, sep));
            String symbol = normalized.substring(sep + 1);
            if (symbol.length() != 1) {
                return null;
            }
            return new ParsedShortBubbleChoice(column, symbol);
        } catch (NumberFormatException ex) {
            return null;
        }
    }

    private static class ParsedShortBubbleChoice {
        final int column;
        final String symbol;

        ParsedShortBubbleChoice(int column, String symbol) {
            this.column = column;
            this.symbol = symbol;
        }
    }

    private boolean isSelectedChoice(String interpretedAnswer, String choice) {
        if (interpretedAnswer == null || choice == null) {
            return false;
        }
        String normalizedAnswer = interpretedAnswer.trim().toUpperCase(Locale.ROOT);
        String normalizedChoice = choice.trim().toUpperCase(Locale.ROOT);
        if (normalizedAnswer.equals(normalizedChoice)) {
            return true;
        }
        String[] tokens = normalizedAnswer.split("[^A-Z]+");
        for (String token : tokens) {
            if (token.equals(normalizedChoice)) {
                return true;
            }
        }
        return false;
    }

    private boolean isMissingScannedAnswer(String interpretedAnswer) {
        if (interpretedAnswer == null) {
            return true;
        }
        String normalized = interpretedAnswer.trim().toUpperCase(Locale.ROOT);
        return normalized.isEmpty() || "BLANK".equals(normalized) || "NO_ANSWER".equals(normalized);
    }

    private boolean hasExpectedAnswer(String expectedAnswer) {
        if (expectedAnswer == null) {
            return false;
        }
        String normalized = expectedAnswer.trim().toUpperCase(Locale.ROOT);
        return !normalized.isEmpty() && !"NO_ANSWER".equals(normalized) && !"NO_ANSWER_KEY".equals(normalized);
    }

    private void savePointSummaryImage(String filename,
                                       String finalResultOutputPath,
                                       Mat compareImage,
                                       Mat warpedToSource,
                                       List<Point> corners,
                                       List<QuestionRegion> questions,
                                       Map<Integer, String> answers) {
        boolean saveDebugOutputs = shouldSaveDebugOutputs();
        boolean saveFinalResultImage = finalResultOutputPath != null && !finalResultOutputPath.trim().isEmpty();
        if ((!saveDebugOutputs && !saveFinalResultImage) || compareImage == null || compareImage.empty() || questions == null || questions.isEmpty()) {
            return;
        }

        Mat summary = compareImage.clone();
        try {
            ScoreCounter section1 = new ScoreCounter();
            ScoreCounter section3 = new ScoreCounter();
            Map<Integer, ScoreCounter> section2ByQuestion = new TreeMap<>();

            Map<Integer, Double> anchorYBySection = new HashMap<>();
            Map<Integer, Double> anchorYByTfGroup = new TreeMap<>();

            for (QuestionRegion region : questions) {
                if (region == null || region.getBubbles() == null || region.getBubbles().isEmpty()) {
                    continue;
                }

                List<edu.laman.omr.model.Bubble> bubbles = region.getBubbles();
                boolean shortAnswer = isShortAnswerRegion(bubbles);
                boolean trueFalse = isTrueFalseRegion(bubbles);
                int canonicalSection = shortAnswer ? 3 : (trueFalse ? 2 : 1);

                String expected = expectedAnswerForRegion(region, shortAnswer);
                if (!hasExpectedAnswer(expected)) {
                    continue;
                }

                String scanned = answers != null ? answers.get(region.getQuestionNumber()) : null;
                boolean correct = isCorrectBySectionType(scanned, expected, shortAnswer);

                if (canonicalSection == 1) {
                    section1.total++;
                    if (correct) {
                        section1.correct++;
                    }
                } else if (canonicalSection == 2) {
                    int groupQuestion = region.getGroupedQuestionNumber() > 0
                        ? region.getGroupedQuestionNumber()
                        : Math.max(1, region.getSectionQuestionNumber());
                    ScoreCounter counter = section2ByQuestion.computeIfAbsent(groupQuestion, k -> new ScoreCounter());
                    counter.total++;
                    if (correct) {
                        counter.correct++;
                    }
                } else {
                    section3.total++;
                    if (correct) {
                        section3.correct++;
                    }
                }

                double anchorY = resolveRegionAnchorY(region, warpedToSource, summary.rows());
                anchorYBySection.merge(canonicalSection, anchorY, Math::min);
                if (canonicalSection == 2) {
                    int groupQuestion = region.getGroupedQuestionNumber() > 0
                        ? region.getGroupedQuestionNumber()
                        : Math.max(1, region.getSectionQuestionNumber());
                    anchorYByTfGroup.merge(groupQuestion, anchorY, Math::min);
                }
            }

            if (section1.total > 0 && anchorYBySection.containsKey(1)) {
                drawPointText(summary, corners,
                    "S1 " + section1.correct + "/" + section1.total,
                    anchorYBySection.get(1),
                    0);
            }

            int tfLine = 0;
            for (Map.Entry<Integer, ScoreCounter> entry : section2ByQuestion.entrySet()) {
                int q = entry.getKey();
                ScoreCounter c = entry.getValue();
                Double baseY = anchorYByTfGroup.get(q);
                if (c == null || c.total <= 0 || baseY == null) {
                    continue;
                }
                drawPointText(summary, corners,
                    "S2-Q" + q + " " + c.correct + "/" + c.total,
                    baseY,
                    tfLine++);
            }

            if (section3.total > 0 && anchorYBySection.containsKey(3)) {
                drawPointText(summary, corners,
                    "S3 " + section3.correct + "/" + section3.total,
                    anchorYBySection.get(3),
                    0);
            }

            if (saveDebugOutputs) {
                saveImage(filename, summary);
            }
            if (saveFinalResultImage) {
                saveImageAbsolute(finalResultOutputPath, summary);
            }
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save point summary image", e);
        } finally {
            summary.release();
        }
    }

    private void drawPointText(Mat image,
                               List<Point> corners,
                               String text,
                               double anchorY,
                               int lineOffset) {
        if (image == null || image.empty() || text == null || text.trim().isEmpty()) {
            return;
        }
        double lineGap = 32.0 * Math.max(0.6, config.getPointOverlayTextScale());
        double y = clamp(anchorY + (lineOffset * lineGap), 20.0, image.rows() - 12.0);
        double x = 20.0;
        if (corners != null && corners.size() == 4) {
            Point tl = corners.get(0);
            Point bl = corners.get(3);
            x = leftEdgeXAtY(tl, bl, y) + 10.0;
        }
        x = clamp(x, 4.0, image.cols() - 260.0);

        Imgproc.putText(
            image,
            text,
            new Point(x, y),
            Imgproc.FONT_HERSHEY_SIMPLEX,
            config.getPointOverlayTextScale(),
            new Scalar(config.getPointOverlayTextBlue(), config.getPointOverlayTextGreen(), config.getPointOverlayTextRed()),
            Math.max(1, (int) Math.round((config.isPointOverlayTextBold() ? 2.0 : 1.0) * config.getPointOverlayTextThicknessScale()))
        );
    }

    private boolean isTrueFalseRegion(List<edu.laman.omr.model.Bubble> bubbles) {
        if (bubbles == null || bubbles.isEmpty()) {
            return false;
        }
        int tfCount = 0;
        int validCount = 0;
        for (edu.laman.omr.model.Bubble bubble : bubbles) {
            if (bubble == null || bubble.getChoice() == null) {
                continue;
            }
            String choice = bubble.getChoice().trim().toUpperCase(Locale.ROOT);
            if (choice.isEmpty() || choice.startsWith("C") && choice.contains(":")) {
                continue;
            }
            validCount++;
            if ("T".equals(choice) || "F".equals(choice) || "TRUE".equals(choice) || "FALSE".equals(choice)) {
                tfCount++;
            }
        }
        return validCount > 0 && tfCount == validCount;
    }

    private boolean isCorrectBySectionType(String scanned, String expected, boolean shortAnswerRegion) {
        if (!hasExpectedAnswer(expected)) {
            return false;
        }
        if (isMissingScannedAnswer(scanned)) {
            return false;
        }
        if (shortAnswerRegion) {
            String normalizedScanned = normalizeShortAnswerValue(scanned);
            String normalizedExpected = normalizeShortAnswerValue(expected);
            return !normalizedScanned.isEmpty() && normalizedScanned.equals(normalizedExpected);
        }
        return normalizeSimpleAnswer(scanned).equals(normalizeSimpleAnswer(expected));
    }

    private String normalizeSimpleAnswer(String value) {
        if (value == null) {
            return "";
        }
        return value.trim().toUpperCase(Locale.ROOT);
    }

    private String normalizeShortAnswerValue(String value) {
        if (value == null) {
            return "";
        }
        String raw = value.trim();
        if (raw.isEmpty()) {
            return "";
        }
        StringBuilder normalized = new StringBuilder();
        for (int i = 0; i < raw.length(); i++) {
            char c = raw.charAt(i);
            if (Character.isWhitespace(c)) {
                continue;
            }
            char n = normalizeShortAnswerSymbol(c);
            if (n == '-' || n == ',' || Character.isDigit(n)) {
                normalized.append(n);
            }
        }
        return normalized.toString();
    }

    private double resolveRegionAnchorY(QuestionRegion region, Mat warpedToSource, int maxRows) {
        if (region == null || region.getBubbles() == null || region.getBubbles().isEmpty()) {
            return 20.0;
        }
        edu.laman.omr.model.Bubble bubble = region.getBubbles().get(0);
        Rect roi = bubble.getRoi();
        Point center = new Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
        if (warpedToSource != null) {
            Point mapped = mapPointWithHomography(center, warpedToSource, Integer.MAX_VALUE / 4, maxRows);
            if (mapped != null) {
                return clamp(mapped.y, 20.0, maxRows - 12.0);
            }
        }
        return clamp(center.y, 20.0, maxRows - 12.0);
    }

    private double leftEdgeXAtY(Point tl, Point bl, double y) {
        if (tl == null || bl == null) {
            return 10.0;
        }
        double dy = bl.y - tl.y;
        if (Math.abs(dy) < 1e-6) {
            return Math.min(tl.x, bl.x);
        }
        double t = clamp((y - tl.y) / dy, 0.0, 1.0);
        return tl.x + t * (bl.x - tl.x);
    }

    private double clamp(double v, double min, double max) {
        return Math.max(min, Math.min(max, v));
    }

    private static class ScoreCounter {
        int correct;
        int total;
    }

    // -----------------------------
    // Marker-candidate visualization helpers (ported from v1)
    // -----------------------------

    private static class GuideCluster {
        final double value;
        final List<Integer> indices;

        GuideCluster(double value, List<Integer> indices) {
            this.value = value;
            this.indices = indices;
        }
    }

    private static class CandidateGuideGrouping {
        final List<GuideCluster> verticalClusters;
        final List<GuideCluster> horizontalClusters;
        final Set<Integer> verticalCandidateIndices;
        final Set<Integer> horizontalCandidateIndices;

        CandidateGuideGrouping(List<GuideCluster> verticalClusters,
                               List<GuideCluster> horizontalClusters,
                               Set<Integer> verticalCandidateIndices,
                               Set<Integer> horizontalCandidateIndices) {
            this.verticalClusters = verticalClusters;
            this.horizontalClusters = horizontalClusters;
            this.verticalCandidateIndices = verticalCandidateIndices;
            this.horizontalCandidateIndices = horizontalCandidateIndices;
        }
    }

    private CandidateGuideGrouping analyzeCandidateGuideGrouping(List<Point> candidateCenters,
                                                                 Set<Integer> excludedCandidateIndices) {
        List<Integer> includedIndices = new ArrayList<>();
        if (candidateCenters != null) {
            for (int i = 0; i < candidateCenters.size(); i++) {
                if (excludedCandidateIndices == null || !excludedCandidateIndices.contains(i)) {
                    includedIndices.add(i);
                }
            }
        }

        List<GuideCluster> verticalClusters = clusterCandidatesByAxis(candidateCenters, includedIndices, true, GUIDE_CLUSTER_TOLERANCE, GUIDE_CLUSTER_MIN_SIZE);
        verticalClusters = splitVerticalClustersBySpacing(candidateCenters, verticalClusters, VERTICAL_SPACING_TOLERANCE);
        List<GuideCluster> horizontalClusters = clusterCandidatesByAxis(candidateCenters, includedIndices, false, GUIDE_CLUSTER_TOLERANCE, HORIZONTAL_GROUP_MIN_SIZE);
        horizontalClusters = splitHorizontalClustersBySpacing(candidateCenters, horizontalClusters, HORIZONTAL_SPACING_TOLERANCE);

        Set<Integer> verticalIndices = new LinkedHashSet<>();
        for (GuideCluster cluster : verticalClusters) {
            verticalIndices.addAll(cluster.indices);
        }

        Set<Integer> horizontalIndices = new LinkedHashSet<>();
        for (GuideCluster cluster : horizontalClusters) {
            horizontalIndices.addAll(cluster.indices);
        }

        return new CandidateGuideGrouping(verticalClusters, horizontalClusters, verticalIndices, horizontalIndices);
    }

    private List<GuideCluster> splitVerticalClustersBySpacing(List<Point> centers,
                                                              List<GuideCluster> verticalClusters,
                                                              double spacingTolerance) {
        List<GuideCluster> splitClusters = new ArrayList<>();
        if (centers == null || verticalClusters == null || verticalClusters.isEmpty()) {
            return splitClusters;
        }

        for (GuideCluster cluster : verticalClusters) {
            if (cluster.indices == null || cluster.indices.size() < GUIDE_CLUSTER_MIN_SIZE) {
                continue;
            }

            List<Integer> sortedByYDesc = new ArrayList<>(cluster.indices);
            sortedByYDesc.sort((a, b) -> Double.compare(centers.get(b).y, centers.get(a).y));

            List<Integer> current = new ArrayList<>();
            current.add(sortedByYDesc.get(0));

            double expectedGap = -1.0;
            int gapCount = 0;
            for (int i = 1; i < sortedByYDesc.size(); i++) {
                int prevIdx = sortedByYDesc.get(i - 1);
                int idx = sortedByYDesc.get(i);
                double gap = Math.abs(centers.get(prevIdx).y - centers.get(idx).y);

                if (expectedGap < 0.0) {
                    current.add(idx);
                    expectedGap = gap;
                    gapCount = 1;
                    continue;
                }

                if (Math.abs(gap - expectedGap) <= spacingTolerance) {
                    current.add(idx);
                    gapCount++;
                    expectedGap = ((expectedGap * (gapCount - 1)) + gap) / gapCount;
                    continue;
                }

                addClusterIfValid(splitClusters, centers, current, true, GUIDE_CLUSTER_MIN_SIZE);
                current = new ArrayList<>();
                current.add(idx);
                expectedGap = -1.0;
                gapCount = 0;
            }

            addClusterIfValid(splitClusters, centers, current, true, GUIDE_CLUSTER_MIN_SIZE);
        }

        return splitClusters;
    }

    private List<GuideCluster> splitHorizontalClustersBySpacing(List<Point> centers,
                                                                List<GuideCluster> horizontalClusters,
                                                                double spacingTolerance) {
        List<GuideCluster> splitClusters = new ArrayList<>();
        if (centers == null || horizontalClusters == null || horizontalClusters.isEmpty()) {
            return splitClusters;
        }

        for (GuideCluster cluster : horizontalClusters) {
            if (cluster.indices == null || cluster.indices.size() < HORIZONTAL_GROUP_MIN_SIZE) {
                continue;
            }

            List<Integer> sortedByXAsc = new ArrayList<>(cluster.indices);
            sortedByXAsc.sort((a, b) -> Double.compare(centers.get(a).x, centers.get(b).x));

            List<Integer> current = new ArrayList<>();
            current.add(sortedByXAsc.get(0));

            double expectedGap = -1.0;
            int gapCount = 0;
            for (int i = 1; i < sortedByXAsc.size(); i++) {
                int prevIdx = sortedByXAsc.get(i - 1);
                int idx = sortedByXAsc.get(i);
                double gap = Math.abs(centers.get(prevIdx).x - centers.get(idx).x);

                if (expectedGap < 0.0) {
                    current.add(idx);
                    expectedGap = gap;
                    gapCount = 1;
                    continue;
                }

                if (Math.abs(gap - expectedGap) <= spacingTolerance) {
                    current.add(idx);
                    gapCount++;
                    expectedGap = ((expectedGap * (gapCount - 1)) + gap) / gapCount;
                    continue;
                }

                addClusterIfValid(splitClusters, centers, current, false, HORIZONTAL_GROUP_MIN_SIZE);
                current = new ArrayList<>();
                current.add(idx);
                expectedGap = -1.0;
                gapCount = 0;
            }

            addClusterIfValid(splitClusters, centers, current, false, HORIZONTAL_GROUP_MIN_SIZE);
        }

        return splitClusters;
    }

    private List<GuideCluster> clusterCandidatesByAxis(List<Point> centers,
                                                       List<Integer> candidateIndices,
                                                       boolean useX,
                                                       double tolerance,
                                                       int minClusterSize) {
        List<GuideCluster> clusters = new ArrayList<>();
        if (centers == null || centers.isEmpty() || candidateIndices == null || candidateIndices.isEmpty()) {
            return clusters;
        }

        List<Integer> sortedIndices = new ArrayList<>(candidateIndices);
        sortedIndices.sort((a, b) -> {
            double va = useX ? centers.get(a).x : centers.get(a).y;
            double vb = useX ? centers.get(b).x : centers.get(b).y;
            return Double.compare(va, vb);
        });

        List<Integer> current = new ArrayList<>();
        for (int i = 0; i < sortedIndices.size(); i++) {
            int idx = sortedIndices.get(i);
            if (current.isEmpty()) {
                current.add(idx);
                continue;
            }

            int prevIdx = current.get(current.size() - 1);
            double prevValue = useX ? centers.get(prevIdx).x : centers.get(prevIdx).y;
            double currentValue = useX ? centers.get(idx).x : centers.get(idx).y;

            if (Math.abs(currentValue - prevValue) <= tolerance) {
                current.add(idx);
            } else {
                addClusterIfValid(clusters, centers, current, useX, minClusterSize);
                current = new ArrayList<>();
                current.add(idx);
            }
        }
        addClusterIfValid(clusters, centers, current, useX, minClusterSize);
        return clusters;
    }

    private void addClusterIfValid(List<GuideCluster> out,
                                   List<Point> centers,
                                   List<Integer> indices,
                                   boolean useX,
                                   int minClusterSize) {
        if (indices.size() < minClusterSize) {
            return;
        }

        double sum = 0.0;
        for (Integer index : indices) {
            sum += useX ? centers.get(index).x : centers.get(index).y;
        }
        out.add(new GuideCluster(sum / indices.size(), new ArrayList<>(indices)));
    }

    private Set<Integer> findCornerCandidateIndices(List<Point> candidateCenters, List<Point> corners) {
        Set<Integer> excluded = new HashSet<>();
        if (candidateCenters == null || candidateCenters.isEmpty() || corners == null || corners.isEmpty()) {
            return excluded;
        }

        final double maxDistance = 12.0;
        for (Point corner : corners) {
            int nearest = findNearestCandidateIndex(candidateCenters, corner, excluded);
            if (nearest < 0) {
                continue;
            }
            Point center = candidateCenters.get(nearest);
            double dx = center.x - corner.x;
            double dy = center.y - corner.y;
            double distance = Math.sqrt(dx * dx + dy * dy);
            if (distance <= maxDistance || excluded.size() < 4) {
                excluded.add(nearest);
            }
        }

        return excluded;
    }

    private int findNearestCandidateIndex(List<Point> candidateCenters, Point target, Set<Integer> skipIndices) {
        int bestIndex = -1;
        double bestDist = Double.MAX_VALUE;
        for (int i = 0; i < candidateCenters.size(); i++) {
            if (skipIndices != null && skipIndices.contains(i)) {
                continue;
            }
            Point center = candidateCenters.get(i);
            double dx = center.x - target.x;
            double dy = center.y - target.y;
            double dist = dx * dx + dy * dy;
            if (dist < bestDist) {
                bestDist = dist;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private Map<Integer, Integer> buildGroupMembershipMap(List<GuideCluster> clusters) {
        Map<Integer, Integer> memberships = new HashMap<>();
        if (clusters == null) {
            return memberships;
        }
        for (int group = 0; group < clusters.size(); group++) {
            GuideCluster cluster = clusters.get(group);
            for (Integer index : cluster.indices) {
                memberships.put(index, group);
            }
        }
        return memberships;
    }

    private Scalar resolveCandidateGroupColor(boolean inVertical,
                                              boolean inHorizontal,
                                              int verticalGroup,
                                              int horizontalGroup,
                                              Scalar fallback,
                                              Scalar bothFallback) {
        if (inVertical && inHorizontal && verticalGroup >= 0 && horizontalGroup >= 0) {
            return blendColors(getVerticalGroupColor(verticalGroup), getHorizontalGroupColor(horizontalGroup));
        }
        if (inVertical && verticalGroup >= 0) {
            return getVerticalGroupColor(verticalGroup);
        }
        if (inHorizontal && horizontalGroup >= 0) {
            return getHorizontalGroupColor(horizontalGroup);
        }
        return (inVertical || inHorizontal) ? bothFallback : fallback;
    }

    private Scalar blendColors(Scalar a, Scalar b) {
        return new Scalar((a.val[0] + b.val[0]) / 2.0, (a.val[1] + b.val[1]) / 2.0, (a.val[2] + b.val[2]) / 2.0);
    }

    private Scalar getVerticalGroupColor(int groupIndex) {
        Scalar[] palette = new Scalar[] {
            new Scalar(255, 100, 0),
            new Scalar(255, 0, 200),
            new Scalar(80, 220, 80),
            new Scalar(0, 210, 255),
            new Scalar(200, 120, 255),
            new Scalar(180, 255, 0)
        };
        return palette[Math.floorMod(groupIndex, palette.length)];
    }

    private Scalar getHorizontalGroupColor(int groupIndex) {
        Scalar[] palette = new Scalar[] {
            new Scalar(0, 255, 255),
            new Scalar(120, 255, 0),
            new Scalar(255, 180, 0),
            new Scalar(255, 0, 120),
            new Scalar(80, 200, 255),
            new Scalar(220, 120, 120)
        };
        return palette[Math.floorMod(groupIndex, palette.length)];
    }

    private Scalar getZoneColor(int zoneIndex) {
        Scalar[] palette = new Scalar[] {
            new Scalar(0, 255, 80),
            new Scalar(255, 180, 40),
            new Scalar(255, 80, 220),
            new Scalar(80, 220, 255),
            new Scalar(160, 255, 0),
            new Scalar(255, 130, 130)
        };
        return palette[Math.floorMod(zoneIndex, palette.length)];
    }

    private int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private static class SectionOverlay {
        final int sectionIndex;
        final List<GuideCluster> verticalClusters;
        final List<GuideCluster> horizontalClusters;
        final int left;
        final int right;
        final int top;
        final int bottom;

        SectionOverlay(int sectionIndex,
                       List<GuideCluster> verticalClusters,
                       List<GuideCluster> horizontalClusters,
                       int left,
                       int right,
                       int top,
                       int bottom) {
            this.sectionIndex = sectionIndex;
            this.verticalClusters = verticalClusters;
            this.horizontalClusters = horizontalClusters;
            this.left = left;
            this.right = right;
            this.top = top;
            this.bottom = bottom;
        }
    }

    private List<SectionOverlay> buildSectionOverlays(List<Point> candidateCenters,
                                                      CandidateGuideGrouping guideGrouping,
                                                      int imageWidth,
                                                      int imageHeight) {
        List<SectionOverlay> overlays = new ArrayList<>();
        if (candidateCenters == null || candidateCenters.isEmpty()
            || guideGrouping == null
            || guideGrouping.verticalClusters == null || guideGrouping.verticalClusters.isEmpty()
            || guideGrouping.horizontalClusters == null || guideGrouping.horizontalClusters.isEmpty()) {
            return overlays;
        }

        List<GuideCluster> sortedVerticalClusters = new ArrayList<>(guideGrouping.verticalClusters);
        sortedVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(candidateCenters, cluster.indices))));

        List<GuideCluster> sortedHorizontalClusters = new ArrayList<>(guideGrouping.horizontalClusters);
        sortedHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(candidateCenters, cluster.indices))));
        if (sortedHorizontalClusters.isEmpty()) {
            return overlays;
        }

        List<List<GuideCluster>> horizontalRows = groupHorizontalClustersByY(sortedHorizontalClusters, candidateCenters);
        if (horizontalRows.isEmpty()) {
            return overlays;
        }

        Map<Integer, List<GuideCluster>> rowAssignments = assignVerticalClustersToHorizontalRows(
            sortedVerticalClusters,
            horizontalRows,
            candidateCenters
        );

        int sectionIndex = 0;
        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            List<GuideCluster> sectionVerticalClusters = rowAssignments.get(rowIndex);
            if (sectionVerticalClusters == null || sectionVerticalClusters.isEmpty()) {
                continue;
            }

            sectionVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(candidateCenters, cluster.indices))));
            List<GuideCluster> sectionHorizontalClusters = new ArrayList<>(horizontalRows.get(rowIndex));
            sectionHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanX(indicesToPoints(candidateCenters, cluster.indices))));

            List<Integer> xCenters = extractUniqueAxisCenters(candidateCenters, sectionHorizontalClusters, true);
            List<Integer> yCenters = extractUniqueAxisCenters(candidateCenters, sectionVerticalClusters, false);
            if (xCenters.isEmpty() || yCenters.isEmpty()) {
                continue;
            }

            int minX = Integer.MAX_VALUE;
            int maxX = Integer.MIN_VALUE;
            for (Integer x : xCenters) {
                minX = Math.min(minX, x);
                maxX = Math.max(maxX, x);
            }

            int minY = Integer.MAX_VALUE;
            int maxY = Integer.MIN_VALUE;
            for (Integer y : yCenters) {
                minY = Math.min(minY, y);
                maxY = Math.max(maxY, y);
            }

            if (minX == Integer.MAX_VALUE || minY == Integer.MAX_VALUE) {
                continue;
            }

            int left = clamp(minX - 18, 0, imageWidth - 1);
            int right = clamp(maxX + 18, 0, imageWidth - 1);
            int top = clamp(minY - 16, 0, imageHeight - 1);
            int bottom = clamp(maxY + 16, 0, imageHeight - 1);

            overlays.add(new SectionOverlay(sectionIndex, sectionVerticalClusters, sectionHorizontalClusters, left, right, top, bottom));
            sectionIndex++;
        }

        return overlays;
    }

    private List<List<GuideCluster>> groupHorizontalClustersByY(List<GuideCluster> horizontalClusters,
                                                                List<Point> candidateCenters) {
        List<List<GuideCluster>> rows = new ArrayList<>();
        if (horizontalClusters == null || horizontalClusters.isEmpty()) {
            return rows;
        }

        List<GuideCluster> current = new ArrayList<>();
        GuideCluster first = horizontalClusters.get(0);
        current.add(first);
        double currentY = meanYForCluster(first, candidateCenters);

        for (int i = 1; i < horizontalClusters.size(); i++) {
            GuideCluster cluster = horizontalClusters.get(i);
            double y = meanYForCluster(cluster, candidateCenters);
            if (Math.abs(y - currentY) <= HORIZONTAL_ROW_GROUP_TOLERANCE) {
                current.add(cluster);
                currentY = (currentY * (current.size() - 1) + y) / current.size();
            } else {
                rows.add(new ArrayList<>(current));
                current = new ArrayList<>();
                current.add(cluster);
                currentY = y;
            }
        }
        if (!current.isEmpty()) {
            rows.add(current);
        }
        return mergeNearDuplicateHorizontalRows(rows, candidateCenters);
    }

    private List<List<GuideCluster>> mergeNearDuplicateHorizontalRows(List<List<GuideCluster>> rows,
                                                                      List<Point> candidateCenters) {
        List<List<GuideCluster>> merged = new ArrayList<>();
        if (rows == null || rows.isEmpty()) {
            return merged;
        }

        List<GuideCluster> current = new ArrayList<>(rows.get(0));
        for (int i = 1; i < rows.size(); i++) {
            List<GuideCluster> next = rows.get(i);
            double currentY = meanYForHorizontalRow(current, candidateCenters);
            double nextY = meanYForHorizontalRow(next, candidateCenters);
            boolean closeByY = Math.abs(nextY - currentY) <= HORIZONTAL_ROW_MERGE_TOLERANCE;
            if (closeByY && horizontalRowsHaveSimilarSignature(current, next, candidateCenters)) {
                current.addAll(next);
                continue;
            }
            merged.add(current);
            current = new ArrayList<>(next);
        }
        merged.add(current);
        return merged;
    }

    private boolean horizontalRowsHaveSimilarSignature(List<GuideCluster> rowA,
                                                       List<GuideCluster> rowB,
                                                       List<Point> candidateCenters) {
        List<Double> xA = extractHorizontalRowClusterXs(rowA, candidateCenters);
        List<Double> xB = extractHorizontalRowClusterXs(rowB, candidateCenters);
        if (xA.isEmpty() || xB.isEmpty()) {
            return false;
        }
        if (Math.abs(xA.size() - xB.size()) > 1) {
            return false;
        }

        int matched = 0;
        for (Double x : xA) {
            if (hasNeighborWithinTolerance(x, xB, HORIZONTAL_ROW_SIGNATURE_TOLERANCE)) {
                matched++;
            }
        }
        int required = Math.max(1, Math.min(xA.size(), xB.size()) - 1);
        return matched >= required;
    }

    private List<Double> extractHorizontalRowClusterXs(List<GuideCluster> row, List<Point> candidateCenters) {
        List<Double> xs = new ArrayList<>();
        if (row == null || candidateCenters == null) {
            return xs;
        }
        for (GuideCluster cluster : row) {
            if (cluster == null || cluster.indices == null || cluster.indices.isEmpty()) {
                continue;
            }
            xs.add(meanX(indicesToPoints(candidateCenters, cluster.indices)));
        }
        xs.sort(Double::compareTo);
        return xs;
    }

    private boolean hasNeighborWithinTolerance(double value, List<Double> points, double tolerance) {
        for (Double point : points) {
            if (point != null && Math.abs(point - value) <= tolerance) {
                return true;
            }
        }
        return false;
    }

    private Map<Integer, List<GuideCluster>> assignVerticalClustersToHorizontalRows(List<GuideCluster> verticalClusters,
                                                                                   List<List<GuideCluster>> horizontalRows,
                                                                                   List<Point> candidateCenters) {
        Map<Integer, List<GuideCluster>> assignments = new LinkedHashMap<>();
        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            assignments.put(rowIndex, new ArrayList<>());
        }

        for (GuideCluster verticalCluster : verticalClusters) {
            List<Point> sourceVerticalPoints = indicesToPoints(candidateCenters, verticalCluster.indices);
            if (sourceVerticalPoints.size() < 2) {
                continue;
            }
            double verticalBottom = maxY(sourceVerticalPoints);
            List<Integer> attachedRows = findAttachedHorizontalRows(horizontalRows, candidateCenters, verticalBottom);
            if (attachedRows.isEmpty()) {
                continue;
            }
            for (Integer horizontalRowIndex : attachedRows) {
                if (horizontalRowIndex == null || horizontalRowIndex < 0) {
                    continue;
                }
                assignments.computeIfAbsent(horizontalRowIndex, key -> new ArrayList<>()).add(verticalCluster);
            }
        }
        return assignments;
    }

    private List<Integer> findAttachedHorizontalRows(List<List<GuideCluster>> horizontalRows,
                                                     List<Point> candidateCenters,
                                                     double verticalBottom) {
        List<Integer> attached = new ArrayList<>();
        int anchorIndex = findClosestHorizontalRowBelowStrict(horizontalRows, candidateCenters, verticalBottom);
        if (anchorIndex < 0) {
            return attached;
        }

        attached.add(anchorIndex);
        if (!MULTI_ROW_ATTACH_ENABLED) {
            return attached;
        }
        double anchorY = meanYForHorizontalRow(horizontalRows.get(anchorIndex), candidateCenters);

        for (int rowIndex = anchorIndex + 1; rowIndex < horizontalRows.size(); rowIndex++) {
            double rowY = meanYForHorizontalRow(horizontalRows.get(rowIndex), candidateCenters);
            if (rowY - anchorY > HORIZONTAL_ROW_ATTACH_TOLERANCE) {
                break;
            }
            attached.add(rowIndex);
        }

        return attached;
    }

    private int findClosestHorizontalRowBelowStrict(List<List<GuideCluster>> horizontalRows,
                                                    List<Point> candidateCenters,
                                                    double bottomY) {
        int bestIndex = -1;
        double bestDelta = Double.MAX_VALUE;

        for (int i = 0; i < horizontalRows.size(); i++) {
            double rowY = meanYForHorizontalRow(horizontalRows.get(i), candidateCenters);
            if (rowY < bottomY) {
                continue;
            }
            double delta = rowY - bottomY;
            if (delta < bestDelta) {
                bestDelta = delta;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private double meanYForHorizontalRow(List<GuideCluster> row, List<Point> candidateCenters) {
        double sum = 0.0;
        int count = 0;
        for (GuideCluster cluster : row) {
            sum += meanYForCluster(cluster, candidateCenters);
            count++;
        }
        return count == 0 ? 0.0 : (sum / count);
    }

    private double meanYForCluster(GuideCluster cluster, List<Point> candidateCenters) {
        if (cluster == null || cluster.indices == null || cluster.indices.isEmpty()) {
            return 0.0;
        }
        return meanY(indicesToPoints(candidateCenters, cluster.indices));
    }

    private List<Integer> extractUniqueAxisCenters(List<Point> candidateCenters,
                                                   List<GuideCluster> clusters,
                                                   boolean useX) {
        List<Double> rawValues = new ArrayList<>();
        if (candidateCenters == null || clusters == null) {
            return new ArrayList<>();
        }

        for (GuideCluster cluster : clusters) {
            if (cluster == null || cluster.indices == null) {
                continue;
            }
            for (Integer idx : cluster.indices) {
                if (idx == null || idx < 0 || idx >= candidateCenters.size()) {
                    continue;
                }
                Point p = candidateCenters.get(idx);
                rawValues.add(useX ? p.x : p.y);
            }
        }

        rawValues.sort(Double::compareTo);
        List<Integer> unique = new ArrayList<>();
        double last = Double.NEGATIVE_INFINITY;
        for (Double value : rawValues) {
            if (unique.isEmpty() || Math.abs(value - last) > GUIDE_CLUSTER_TOLERANCE) {
                unique.add((int) Math.round(value));
                last = value;
            }
        }
        return unique;
    }

    private List<Point> indicesToPoints(List<Point> allPoints, List<Integer> indices) {
        List<Point> points = new ArrayList<>();
        if (allPoints == null || indices == null) {
            return points;
        }
        for (Integer idx : indices) {
            if (idx == null || idx < 0 || idx >= allPoints.size()) {
                continue;
            }
            points.add(allPoints.get(idx));
        }
        return points;
    }

    private double meanY(List<Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (Point p : points) {
            sum += p.y;
        }
        return sum / points.size();
    }

    private double meanX(List<Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (Point p : points) {
            sum += p.x;
        }
        return sum / points.size();
    }

    private double maxY(List<Point> points) {
        double max = Double.NEGATIVE_INFINITY;
        for (Point p : points) {
            max = Math.max(max, p.y);
        }
        return max;
    }
}
