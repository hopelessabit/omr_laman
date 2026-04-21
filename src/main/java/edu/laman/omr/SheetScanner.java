package edu.laman.omr;

import edu.laman.omr.model.QuestionRegion;
import edu.laman.omr.model.ScanResult;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Main scanner orchestrator.
 * Coordinates the full OMR scanning pipeline:
 * 1. Load image
 * 2. Preprocess
 * 3. Detect markers
 * 4. Warp perspective
 * 5. Build layout
 * 6. Analyze bubbles
 * 7. Interpret answers
 * 8. Return result
 */
public class SheetScanner {
    private static final Logger LOGGER = OMRLogging.getLogger(SheetScanner.class);
    private static final Logger RESULT_LOGGER = OMRLogging.getResultLogger(SheetScanner.class);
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
    private static final int SECTION3_H_RANGE_START = 9;
    private static final int SECTION3_H_RANGE_END = 14;

    private ImagePreprocessor preprocessor;
    private MarkerDetector markerDetector;
    private PerspectiveCorrector perspectiveCorrector;
    private SheetLayout sheetLayout;
    private BubbleAnalyzer bubbleAnalyzer;
    private AnswerInterpreter answerInterpreter;

    // Configuration
    private int normalizedWidth = 2000;
    private int normalizedHeight = 1400;
    private boolean saveDebugImages = false;
    private boolean savePreprocessStages = true;
    private String debugOutputPath = "./debug";
    private String processLogPath = "./logs/omr-process.log";
    private String resultLogPath = "./logs/omr-result.log";
    private String finalResultOutputDirectory;
    private Map<String, String> expectedAnswersByLabel = new java.util.HashMap<>();
    private int compareOverlayCircleRadius = 10;
    private double pointOverlayTextScale = 0.90;
    private int pointOverlayTextBlue = 0;
    private int pointOverlayTextGreen = 255;
    private int pointOverlayTextRed = 255;
    private boolean pointOverlayTextBold = true;
    private double pointOverlayTextThicknessScale = 1.0;

    // Per-scan caches for grouping/mapping hot paths. Cleared in finally.
    private final java.util.Map<String, List<org.opencv.core.Point>> scanCachedPointsByIndices = new java.util.HashMap<>();
    private final java.util.Map<String, Double> scanCachedMeanXByIndices = new java.util.HashMap<>();
    private final java.util.Map<String, Double> scanCachedMeanYByIndices = new java.util.HashMap<>();
    private final java.util.IdentityHashMap<List<org.opencv.core.Point>, List<org.opencv.core.Point>> scanCachedWarpedPointsBySource = new java.util.IdentityHashMap<>();
    private final java.util.IdentityHashMap<GuideCluster, Double> scanCachedClusterMeanX = new java.util.IdentityHashMap<>();
    private final java.util.IdentityHashMap<GuideCluster, Double> scanCachedClusterMeanY = new java.util.IdentityHashMap<>();

    public SheetScanner() {
        this.preprocessor = new ImagePreprocessor();
        this.markerDetector = new MarkerDetector();
        this.perspectiveCorrector = new PerspectiveCorrector();
        this.sheetLayout = new SheetLayout();
        this.bubbleAnalyzer = new BubbleAnalyzer();
        this.answerInterpreter = new AnswerInterpreter();
        configureLogger();
    }

    /**
     * Scan a single answer sheet image.
     *
     * @param filePath Path to the sheet image
     * @return ScanResult with detected answers
     */
    public ScanResult scan(String filePath) {
        ScanResult result = new ScanResult(filePath);
        long scanStart = System.currentTimeMillis();
        initScanCaches();

        Mat src = null;
        Mat binary = null;
        Mat warped = null;
        Mat warpedBinary = null;
        ImagePreprocessor.PreprocessStages sourceStages = null;

        LOGGER.info("Scan START - file=" + filePath);

        try {
            long stepStart = logStepStart(1, "Load image");
            src = Imgcodecs.imread(filePath);
            if (src.empty()) {
                throw new RuntimeException("Failed to load image: " + filePath);
            }
            logStepEnd(1, "Loaded image " + src.cols() + "x" + src.rows(), stepStart);
            logResult("STEP_RESULT step=1 file=" + filePath + " image=" + src.cols() + "x" + src.rows());

            stepStart = logStepStart(2, "Preprocess source image to binary");
            sourceStages = preprocessor.preprocessWithStages(src);
            binary = sourceStages.getBinary();
            if (savePreprocessStages) {
                saveImage("01_gray.png", sourceStages.getGray());
                saveImage("02_blurred.png", sourceStages.getBlurred());
                saveImage("03_binary.png", sourceStages.getBinary());
            } else {
                saveDebugImage("01_binary.png", binary);
            }
            logStepEnd(2, "Source image converted to binary", stepStart);
            logResult("STEP_RESULT step=2 file=" + filePath + " binary=" + binary.cols() + "x" + binary.rows());

            stepStart = logStepStart(3, "Detect corner markers");
            List<org.opencv.core.Point> corners = markerDetector.detectMarkers(binary, src.cols(), src.rows());
            logMarkerResult(filePath, corners, scanStart);

            // Save marker detection result image with annotations
            saveMarkerDetectionImage("04_marker_detection.png", binary, corners, src.cols(), src.rows());
            saveMarkerDebugImages(binary, corners);

            logStepEnd(3, "Detected " + corners.size() + " markers", stepStart);
            logResult("STEP_RESULT step=3 file=" + filePath + " markers=" + corners.size());

            stepStart = logStepStart(4, "Warp perspective to normalized sheet");
            warped = perspectiveCorrector.warpPerspective(src, corners, normalizedWidth, normalizedHeight);
            saveDebugImage("02_warped.png", warped);
            logStepEnd(4, "Warped to " + warped.cols() + "x" + warped.rows(), stepStart);

            stepStart = logStepStart(5, "Preprocess warped image to binary");
            warpedBinary = preprocessor.preprocess(warped);
            saveDebugImage("03_warped_binary.png", warpedBinary);
            logStepEnd(5, "Warped image converted to binary", stepStart);

            stepStart = logStepStart(6, "Build question layout model");
            List<org.opencv.core.Point> sourceCandidateCenters = markerDetector.getLastCandidateCenters();
            java.util.Set<Integer> excludedCornerIndices = findCornerCandidateIndices(sourceCandidateCenters, corners);
            CandidateGuideGrouping guideGrouping = analyzeCandidateGuideGrouping(sourceCandidateCenters, excludedCornerIndices);
            long groupingStart = System.currentTimeMillis();
            List<SheetLayout.SectionGroup> warpedSectionGroups = buildWarpedAnswerGroups(sourceCandidateCenters, guideGrouping, corners);
            long groupingElapsed = elapsedMs(groupingStart);
            long layoutStart = System.currentTimeMillis();
            List<QuestionRegion> questions = sheetLayout.buildLayoutFromAnswerGroups(warpedSectionGroups);
            long layoutElapsed = elapsedMs(layoutStart);
            LOGGER.info("BENCH step=6 groupingMs=" + groupingElapsed + " layoutMs=" + layoutElapsed);
            saveQuestionLayoutModelImage(
                "07_question_layout_model.png",
                warpedBinary,
                binary,
                questions,
                sheetLayout.getLastCalibrationDebug(),
                corners
            );
            logStepEnd(6, "Layout built with " + questions.size() + " questions", stepStart);

            stepStart = logStepStart(7, "Analyze all question bubbles");
            Map<Integer, Map<String, Double>> allScores = bubbleAnalyzer.analyzeAllQuestions(warpedBinary, questions);
            logStepEnd(7, "Analyzed " + allScores.size() + " question score sets", stepStart);

            stepStart = logStepStart(8, "Interpret answers from bubble scores");
            Map<Integer, String> answers = answerInterpreter.interpretAllQuestions(allScores);
            Map<Integer, String> answerDiagnostics = answerInterpreter.getLastInvalidReasons();
            logStepEnd(8, "Interpreted answers for " + answers.size() + " questions", stepStart);

            // Final visualization: full sheet model with interpreted answers highlighted.
            saveFinalAnswerDebugImage("08_final_answers.png", warpedBinary, questions, answers, answerDiagnostics);
            Mat sourceGrayBase = sourceStages.getGray();
            String finalResultImagePath = resolveFinalResultImagePath(filePath);
            saveFinalAnswerCompareImage(
                "09_final_answers_compare.png",
                finalResultImagePath,
                warpedBinary,
                sourceGrayBase,
                corners,
                questions,
                answers
            );

            long step9Start = logStepStart(9, "Store scan result output");
            for (Map.Entry<Integer, String> entry : answers.entrySet()) {
                result.addAnswer(entry.getKey(), entry.getValue());
            }
            for (QuestionRegion region : questions) {
                if (region == null) {
                    continue;
                }
                result.addQuestionLabel(region.getQuestionNumber(), buildSectionQuestionLabel(region));
            }
            for (Map.Entry<Integer, Map<String, Double>> entry : allScores.entrySet()) {
                result.addScores(entry.getKey(), entry.getValue());
            }
            for (Map.Entry<Integer, String> entry : answerDiagnostics.entrySet()) {
                result.addAnswerDiagnostic(entry.getKey(), entry.getValue());
                logResult("SHORT_DIAG q=" + entry.getKey() + " reason=" + entry.getValue());
            }
            result.setSuccessful(true);
            logStepEnd(9, "Result object populated", step9Start);

            LOGGER.info("Scan SUCCESS - file=" + filePath + ", elapsed=" + elapsedMs(scanStart) + " ms");

        } catch (Exception e) {
            result.setErrorMessage("Scanning failed: " + e.getMessage());
            logResult("SCAN_RESULT file=" + filePath + " success=false error=\"" + sanitizeForLog(e.getMessage()) + "\" elapsedMs=" + elapsedMs(scanStart));
            LOGGER.log(Level.SEVERE, "Scan FAILED - file=" + filePath + ", elapsed=" + elapsedMs(scanStart) + " ms", e);
        } finally {
            if (sourceStages != null) {
                sourceStages.releaseIntermediate();
            }
            releaseMat(src, "src");
            releaseMat(binary, "binary");
            releaseMat(warped, "warped");
            releaseMat(warpedBinary, "warpedBinary");
            clearScanCaches();
            LOGGER.info("Scan END - file=" + filePath);
        }

        if (result.isSuccessful()) {
            logResult("SCAN_RESULT file=" + filePath + " success=true elapsedMs=" + elapsedMs(scanStart));
        }

        return result;
    }

    /**
     * Set expected answers by question label (for example S2-Q1-A) used in debug overlays.
     */
    public void setExpectedAnswersForOverlay(Map<String, String> expectedByLabel) {
        this.expectedAnswersByLabel = new java.util.HashMap<>();
        if (expectedByLabel == null) {
            return;
        }
        for (Map.Entry<String, String> entry : expectedByLabel.entrySet()) {
            if (entry.getKey() == null || entry.getValue() == null) {
                continue;
            }
            String key = entry.getKey().trim();
            String value = entry.getValue().trim();
            if (!key.isEmpty() && !value.isEmpty()) {
                this.expectedAnswersByLabel.put(key, value.toUpperCase(java.util.Locale.ROOT));
            }
        }
    }

    /**
     * Scan multiple sheets from a folder.
     */
    public List<ScanResult> scanFolder(String folderPath) throws Exception {
        List<ScanResult> results = new ArrayList<>();

        File folder = new File(folderPath);
        File[] files = folder.listFiles((dir, name) ->
            name.toLowerCase().matches(".*\\.(png|jpg|jpeg|bmp)$"));

        if (files == null) {
            throw new Exception("Folder not found or is not a directory: " + folderPath);
        }

        LOGGER.info("Folder scan START - path=" + folderPath + ", files=" + files.length);

        for (int i = 0; i < files.length; i++) {
            File file = files[i];
            LOGGER.info("Folder scan file " + (i + 1) + "/" + files.length + " - " + file.getName());
            ScanResult result = scan(file.getAbsolutePath());
            results.add(result);
            if (result.isSuccessful()) {
                LOGGER.info("Folder scan file SUCCESS - " + file.getName());
            } else {
                LOGGER.warning("Folder scan file FAILED - " + file.getName() + " - " + result.getErrorMessage());
            }
        }

        LOGGER.info("Folder scan END - path=" + folderPath + ", processed=" + results.size());
        return results;
    }

    // Configuration methods
    public void setSaveDebugImages(boolean save) {
        this.saveDebugImages = save;
        LOGGER.info("Configuration updated - saveDebugImages=" + save);
    }

    public void setSavePreprocessStages(boolean save) {
        this.savePreprocessStages = save;
        LOGGER.info("Configuration updated - savePreprocessStages=" + save);
    }

    public void setDebugOutputPath(String path) {
        this.debugOutputPath = path;
        new File(path).mkdirs();
        LOGGER.info("Configuration updated - debugOutputPath=" + path);
    }

    public void setFinalResultOutputDirectory(String directoryPath) {
        if (directoryPath == null || directoryPath.trim().isEmpty()) {
            this.finalResultOutputDirectory = null;
            LOGGER.info("Configuration updated - finalResultOutputDirectory=<input-folder>");
            return;
        }
        this.finalResultOutputDirectory = directoryPath;
        File outputDir = new File(directoryPath);
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create final result output directory: " + outputDir.getAbsolutePath());
        }
        LOGGER.info("Configuration updated - finalResultOutputDirectory=" + directoryPath);
    }

    public void setProcessLogPath(String path) {
        this.processLogPath = path;
        configureLogger();
        LOGGER.info("Configuration updated - processLogPath=" + path);
    }

    public void setResultLogPath(String path) {
        this.resultLogPath = path;
        configureLogger();
        LOGGER.info("Configuration updated - resultLogPath=" + path);
    }

    public void setNormalizedSize(int width, int height) {
        this.normalizedWidth = width;
        this.normalizedHeight = height;
        LOGGER.info("Configuration updated - normalizedSize=" + width + "x" + height);
    }

    public SheetLayout getSheetLayout() {
        return sheetLayout;
    }

    public AnswerInterpreter getAnswerInterpreter() {
        return answerInterpreter;
    }

    public void setThresholds(double absoluteThreshold, double marginThreshold) {
        answerInterpreter.setAbsoluteThreshold(absoluteThreshold);
        answerInterpreter.setMarginThreshold(marginThreshold);
        LOGGER.info("Configuration updated - thresholds absolute=" + absoluteThreshold + ", margin=" + marginThreshold);
    }

    public void setCompareOverlayCircleRadius(int radius) {
        if (radius <= 0) {
            LOGGER.warning("Ignored compareOverlayCircleRadius <= 0: " + radius);
            return;
        }
        this.compareOverlayCircleRadius = radius;
        LOGGER.info("Configuration updated - compareOverlayCircleRadius=" + radius);
    }

    public void setPointOverlayTextScale(double scale) {
        if (scale <= 0) {
            LOGGER.warning("Ignored pointOverlayTextScale <= 0: " + scale);
            return;
        }
        this.pointOverlayTextScale = scale;
        LOGGER.info("Configuration updated - pointOverlayTextScale=" + scale);
    }

    public void setPointOverlayTextColor(int blue, int green, int red) {
        if (!isValidColorChannel(blue) || !isValidColorChannel(green) || !isValidColorChannel(red)) {
            LOGGER.warning("Ignored point overlay text color out of range: b=" + blue + ", g=" + green + ", r=" + red);
            return;
        }
        this.pointOverlayTextBlue = blue;
        this.pointOverlayTextGreen = green;
        this.pointOverlayTextRed = red;
        LOGGER.info("Configuration updated - pointOverlayTextColor(BGR)=" + blue + "," + green + "," + red);
    }

    public void setPointOverlayTextBold(boolean bold) {
        this.pointOverlayTextBold = bold;
        LOGGER.info("Configuration updated - pointOverlayTextBold=" + bold);
    }

    public void setPointOverlayTextThicknessScale(double scale) {
        if (scale <= 0) {
            LOGGER.warning("Ignored pointOverlayTextThicknessScale <= 0: " + scale);
            return;
        }
        this.pointOverlayTextThicknessScale = scale;
        LOGGER.info("Configuration updated - pointOverlayTextThicknessScale=" + scale);
    }

    // Preprocessor configuration passthroughs.
    public void setPreprocessUseAdaptiveThreshold(boolean enabled) {
        preprocessor.setUseAdaptiveThreshold(enabled);
        LOGGER.info("Configuration updated - preprocess.useAdaptiveThreshold=" + enabled);
    }

    public void setPreprocessUseGammaCorrection(boolean enabled) {
        preprocessor.setUseGammaCorrection(enabled);
        LOGGER.info("Configuration updated - preprocess.useGammaCorrection=" + enabled);
    }

    public void setPreprocessContrastAndBrightness(double alpha, double beta) {
        preprocessor.setContrastAndBrightness(alpha, beta);
        LOGGER.info("Configuration updated - preprocess.alpha=" + alpha + ", beta=" + beta);
    }

    public void setPreprocessGamma(double gamma) {
        preprocessor.setGamma(gamma);
        LOGGER.info("Configuration updated - preprocess.gamma=" + gamma);
    }

    public void setPreprocessClahe(double clipLimit, org.opencv.core.Size tileGrid) {
        preprocessor.setClahe(clipLimit, tileGrid);
        LOGGER.info("Configuration updated - preprocess.clahe clip=" + clipLimit + ", tile=" + tileGrid.width + "x" + tileGrid.height);
    }

    public void setPreprocessAdaptiveThreshold(int blockSize, double c) {
        preprocessor.setAdaptiveThresholdParams(blockSize, c);
        LOGGER.info("Configuration updated - preprocess.adaptive blockSize=" + blockSize + ", c=" + c);
    }

    public void setPreprocessMorphKernel(int kernelSize) {
        preprocessor.setMorphKernelSize(kernelSize);
        LOGGER.info("Configuration updated - preprocess.morphKernel=" + kernelSize);
    }

    public void setMarkerCornerSearchRadius(double radius) {
        markerDetector.setCornerSearchRadius(radius);
        LOGGER.info("Configuration updated - marker.cornerSearchRadius=" + radius);
    }

    public void setMarkerCornerSearchStepLength(double stepLength) {
        markerDetector.setCornerSearchStepLength(stepLength);
        LOGGER.info("Configuration updated - marker.cornerSearchStepLength=" + stepLength);
    }

    public void setMarkerCornerSearchMinCandidates(int minCandidates) {
        markerDetector.setCornerSearchMinCandidates(minCandidates);
        LOGGER.info("Configuration updated - marker.cornerSearchMinCandidates=" + minCandidates);
    }

    private synchronized void configureLogger() {
        OMRLogging.configure(processLogPath, resultLogPath);
    }

    private void logMarkerResult(String filePath, List<org.opencv.core.Point> corners, long scanId) {
        List<MarkerDetector.ContourDebugInfo> contourInfo = markerDetector.getLastContourDebugInfo();
        List<org.opencv.core.Point> candidateCenters = markerDetector.getLastCandidateCenters();
        List<Integer> acceptedIndices = new ArrayList<>();
        for (MarkerDetector.ContourDebugInfo info : contourInfo) {
            if (info.isAccepted()) {
                acceptedIndices.add(info.getContourIndex());
            }
        }

        String acceptedRanges = toRanges(acceptedIndices);
        String cornerText = formatCorners(corners);
        logResult(
            "MARKER_RESULT scanId=" + scanId
                + " file=" + filePath
                + " contours=" + contourInfo.size()
                + " candidates=" + acceptedIndices.size()
                + " acceptedIdx=" + acceptedRanges
                + " corners=" + cornerText
        );

        for (MarkerDetector.ContourDebugInfo info : contourInfo) {
            org.opencv.core.Rect rect = info.getBoundingRect();
            logResult(
                "MARKER_CONTOUR scanId=" + scanId
                    + " file=" + filePath
                    + " idx=" + info.getContourIndex()
                    + " area=" + formatMetric(info.getArea(), 1)
                    + " ar=" + formatMetric(info.getAspectRatio(), 3)
                    + " ex=" + formatMetric(info.getExtent(), 3)
                    + " so=" + formatMetric(info.getSolidity(), 3)
                    + " wd=" + formatMetric(info.getWhiteDensity(), 3)
                    + " status=" + (info.isAccepted() ? "OK" : "REJ")
                    + " reason=" + sanitizeForLog(info.getReason())
                    + " rect=(" + rect.x + "," + rect.y + "," + rect.width + "," + rect.height + ")"
            );
        }

        java.util.Set<Integer> excludedCornerIndices = findCornerCandidateIndices(candidateCenters, corners);
        CandidateGuideGrouping guideGrouping = analyzeCandidateGuideGrouping(candidateCenters, excludedCornerIndices);
        logGuideGroups(filePath, scanId, candidateCenters, excludedCornerIndices, guideGrouping);
    }

    private String formatMetric(double value, int decimals) {
        return String.format(java.util.Locale.US, "%1$." + decimals + "f", value);
    }

    private String formatCorners(List<org.opencv.core.Point> corners) {
        if (corners == null || corners.size() != 4) {
            return "[]";
        }
        return "[TL=" + pointToText(corners.get(0))
            + ",TR=" + pointToText(corners.get(1))
            + ",BR=" + pointToText(corners.get(2))
            + ",BL=" + pointToText(corners.get(3))
            + "]";
    }

    private String pointToText(org.opencv.core.Point p) {
        return String.format("(%.1f,%.1f)", p.x, p.y);
    }

    private String toRanges(List<Integer> values) {
        if (values.isEmpty()) {
            return "none";
        }

        java.util.Collections.sort(values);
        StringBuilder sb = new StringBuilder();
        int start = values.get(0);
        int prev = start;

        for (int i = 1; i < values.size(); i++) {
            int current = values.get(i);
            if (current == prev + 1) {
                prev = current;
                continue;
            }
            appendRange(sb, start, prev);
            sb.append(",");
            start = current;
            prev = current;
        }
        appendRange(sb, start, prev);
        return sb.toString();
    }

    private void appendRange(StringBuilder sb, int start, int end) {
        if (start == end) {
            sb.append(start);
        } else {
            sb.append(start).append("-").append(end);
        }
    }

    private String sanitizeForLog(String text) {
        if (text == null) {
            return "unknown";
        }
        return text.replace("\"", "'").replace("\n", " ").replace("\r", " ");
    }

    private void logResult(String message) {
        RESULT_LOGGER.info(message);
    }

    private long logStepStart(int stepNumber, String description) {
        LOGGER.info("Step " + stepNumber + " START - " + description);
        return System.currentTimeMillis();
    }

    private void logStepEnd(int stepNumber, String detail, long stepStart) {
        LOGGER.info("Step " + stepNumber + " END - " + detail + " (" + elapsedMs(stepStart) + " ms)");
    }

    private void saveDebugImage(String filename, Mat image) {
        if (!saveDebugImages) {
            return;
        }

        saveImage(filename, image);
    }

    private void saveImage(String filename, Mat image) {
        File outputDir = new File(debugOutputPath);
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create debug output directory: " + outputDir.getAbsolutePath());
            return;
        }

        String output = debugOutputPath + "/" + filename;
        if (Imgcodecs.imwrite(output, image)) {
            LOGGER.fine("Debug image saved - " + output);
        } else {
            LOGGER.warning("Failed to save debug image - " + output);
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

        if (Imgcodecs.imwrite(outputFile.getAbsolutePath(), image)) {
            LOGGER.fine("Final result image saved - " + outputFile.getAbsolutePath());
        } else {
            LOGGER.warning("Failed to save final result image - " + outputFile.getAbsolutePath());
        }
    }

    private String resolveFinalResultImagePath(String inputFilePath) {
        File inputFile = new File(inputFilePath);
        String fileName = inputFile.getName();
        int dot = fileName.lastIndexOf('.');
        String baseName = dot > 0 ? fileName.substring(0, dot) : fileName;
        String outputName = baseName + "_result.png";

        File outputDir;
        if (finalResultOutputDirectory == null || finalResultOutputDirectory.trim().isEmpty()) {
            outputDir = inputFile.getParentFile();
        } else {
            outputDir = new File(finalResultOutputDirectory);
        }

        if (outputDir == null) {
            outputDir = new File(".");
        }
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create final result directory: " + outputDir.getAbsolutePath());
        }
        return new File(outputDir, outputName).getAbsolutePath();
    }

    private long elapsedMs(long startedAt) {
        return System.currentTimeMillis() - startedAt;
    }

    private void initScanCaches() {
        clearScanCaches();
    }

    private void clearScanCaches() {
        scanCachedPointsByIndices.clear();
        scanCachedMeanXByIndices.clear();
        scanCachedMeanYByIndices.clear();
        scanCachedWarpedPointsBySource.clear();
        scanCachedClusterMeanX.clear();
        scanCachedClusterMeanY.clear();
    }

    private String indicesCacheKey(List<Integer> indices) {
        if (indices == null || indices.isEmpty()) {
            return "[]";
        }
        StringBuilder sb = new StringBuilder(indices.size() * 4);
        for (int i = 0; i < indices.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(indices.get(i));
        }
        return sb.toString();
    }

    private List<org.opencv.core.Point> indicesToPointsCached(List<org.opencv.core.Point> allPoints, List<Integer> indices) {
        String key = indicesCacheKey(indices);
        List<org.opencv.core.Point> cached = scanCachedPointsByIndices.get(key);
        if (cached != null) {
            return cached;
        }
        List<org.opencv.core.Point> points = indicesToPoints(allPoints, indices);
        scanCachedPointsByIndices.put(key, points);
        return points;
    }

    private double meanXByIndicesCached(List<org.opencv.core.Point> allPoints, List<Integer> indices) {
        String key = indicesCacheKey(indices);
        Double cached = scanCachedMeanXByIndices.get(key);
        if (cached != null) {
            return cached;
        }
        double value = meanX(indicesToPointsCached(allPoints, indices));
        scanCachedMeanXByIndices.put(key, value);
        return value;
    }

    private double meanYByIndicesCached(List<org.opencv.core.Point> allPoints, List<Integer> indices) {
        String key = indicesCacheKey(indices);
        Double cached = scanCachedMeanYByIndices.get(key);
        if (cached != null) {
            return cached;
        }
        double value = meanY(indicesToPointsCached(allPoints, indices));
        scanCachedMeanYByIndices.put(key, value);
        return value;
    }

    private double meanXForClusterCached(GuideCluster cluster, List<org.opencv.core.Point> allPoints) {
        Double cached = scanCachedClusterMeanX.get(cluster);
        if (cached != null) {
            return cached;
        }
        double value = meanXByIndicesCached(allPoints, cluster.indices);
        scanCachedClusterMeanX.put(cluster, value);
        return value;
    }

    private double meanYForClusterCached(GuideCluster cluster, List<org.opencv.core.Point> allPoints) {
        Double cached = scanCachedClusterMeanY.get(cluster);
        if (cached != null) {
            return cached;
        }
        double value = meanYByIndicesCached(allPoints, cluster.indices);
        scanCachedClusterMeanY.put(cluster, value);
        return value;
    }

    private List<org.opencv.core.Point> mapCandidateCentersToWarpedCached(List<org.opencv.core.Point> sourcePoints,
                                                                           List<org.opencv.core.Point> corners,
                                                                           int outputWidth,
                                                                           int outputHeight) {
        List<org.opencv.core.Point> cached = scanCachedWarpedPointsBySource.get(sourcePoints);
        if (cached != null) {
            return cached;
        }
        List<org.opencv.core.Point> mapped = mapCandidateCentersToWarped(sourcePoints, corners, outputWidth, outputHeight);
        scanCachedWarpedPointsBySource.put(sourcePoints, mapped);
        return mapped;
    }

    // Prevent mixed runs where early preprocess files refresh but later debug stages stay stale.
    private boolean shouldSaveDebugOutputs() {
        return saveDebugImages || savePreprocessStages;
    }

    /**
     * Save marker detection results as an annotated image.
     * Displays detected corner markers with labels and annotations.
     */
    private void saveMarkerDetectionImage(String filename, Mat binary, 
                                         List<org.opencv.core.Point> corners, 
                                         int imageWidth, int imageHeight) {
        if (!shouldSaveDebugOutputs()) {
            return;
        }

        try {
            // Convert binary to color for drawing annotations
            Mat annotatedImage = new Mat();
            org.opencv.imgproc.Imgproc.cvtColor(binary, annotatedImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);
            
            // Define corner positions and labels
            String[] cornerLabels = {"TL (Top-Left)", "TR (Top-Right)", "BR (Bottom-Right)", "BL (Bottom-Left)"};
            org.opencv.core.Scalar[] cornerColors = {
                new org.opencv.core.Scalar(0, 255, 0),    // Green for TL
                new org.opencv.core.Scalar(0, 165, 255),  // Orange for TR
                new org.opencv.core.Scalar(255, 0, 0),    // Blue for BR
                new org.opencv.core.Scalar(255, 0, 255)   // Magenta for BL
            };
            
            LOGGER.info("Marker Detection Visualization START - " + filename);
            
            // Draw detected markers
            if (corners != null && corners.size() == 4) {
                for (int i = 0; i < 4; i++) {
                    org.opencv.core.Point corner = corners.get(i);
                    org.opencv.core.Scalar color = cornerColors[i];
                    String label = cornerLabels[i];
                    
                    // Draw circle at marker center
                    org.opencv.imgproc.Imgproc.circle(annotatedImage, corner, 30, color, 3);
                    org.opencv.imgproc.Imgproc.circle(annotatedImage, corner, 3, color, -1);
                    
                    // Draw label
                    org.opencv.imgproc.Imgproc.putText(annotatedImage, label, 
                        new org.opencv.core.Point(corner.x + 40, corner.y - 10),
                        org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
                    
                    // Draw coordinates
                    String coords = String.format("(%.0f, %.0f)", corner.x, corner.y);
                    org.opencv.imgproc.Imgproc.putText(annotatedImage, coords,
                        new org.opencv.core.Point(corner.x + 40, corner.y + 20),
                        org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
                    
                    LOGGER.info("Marker " + i + " DETECTED - " + label + " at " + coords);
                }
                
                // Draw lines connecting all 4 corners to form the sheet boundary
                org.opencv.imgproc.Imgproc.line(annotatedImage, corners.get(0), corners.get(1), 
                    new org.opencv.core.Scalar(200, 200, 200), 2);
                org.opencv.imgproc.Imgproc.line(annotatedImage, corners.get(1), corners.get(2), 
                    new org.opencv.core.Scalar(200, 200, 200), 2);
                org.opencv.imgproc.Imgproc.line(annotatedImage, corners.get(2), corners.get(3), 
                    new org.opencv.core.Scalar(200, 200, 200), 2);
                org.opencv.imgproc.Imgproc.line(annotatedImage, corners.get(3), corners.get(0), 
                    new org.opencv.core.Scalar(200, 200, 200), 2);
                
                LOGGER.info("Marker Detection Status - ALL 4 MARKERS DETECTED");
            } else {
                String status = "Marker Detection FAILED - Expected 4 markers, found " + 
                    (corners != null ? corners.size() : 0);
                org.opencv.imgproc.Imgproc.putText(annotatedImage, status,
                    new org.opencv.core.Point(20, 50),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, 
                    new org.opencv.core.Scalar(0, 0, 255), 2);
                LOGGER.warning(status);
            }
            
            // Save the annotated image
            File outputDir = new File(debugOutputPath);
            if (!outputDir.exists() && !outputDir.mkdirs()) {
                LOGGER.warning("Could not create debug output directory: " + outputDir.getAbsolutePath());
                annotatedImage.release();
                return;
            }
            
            String output = debugOutputPath + "/" + filename;
            if (Imgcodecs.imwrite(output, annotatedImage)) {
                LOGGER.fine("Marker detection image saved - " + output);
                LOGGER.info("Marker Detection Visualization END - " + filename);
            } else {
                LOGGER.warning("Failed to save marker detection image - " + output);
            }
            
            annotatedImage.release();
        } catch (Exception e) {
            LOGGER.log(java.util.logging.Level.WARNING, "Error saving marker detection image", e);
        }
    }

    /**
     * Save marker detector internals: all contours and accepted candidates.
     */
    private void saveMarkerDebugImages(Mat binary, List<org.opencv.core.Point> corners) {
        if (!shouldSaveDebugOutputs()) {
            return;
        }

        List<org.opencv.core.MatOfPoint> contours = markerDetector.getLastContours();
        List<MarkerDetector.ContourDebugInfo> contourInfo = markerDetector.getLastContourDebugInfo();
        List<org.opencv.core.Rect> candidateRects = markerDetector.getLastCandidateRects();
        List<org.opencv.core.Point> candidateCenters = markerDetector.getLastCandidateCenters();
        java.util.Set<Integer> excludedCornerIndices = findCornerCandidateIndices(candidateCenters, corners);
        CandidateGuideGrouping guideGrouping = analyzeCandidateGuideGrouping(candidateCenters, excludedCornerIndices);

        Mat contourImage = new Mat();
        Mat candidateImage = new Mat();
        try {
            // Upscale contour debug view and auto-expand right panel so all contour lines can be displayed.
            final double contourScale = 2.0;
            final int scaledWidth = (int) Math.round(binary.cols() * contourScale);
            final int scaledHeight = (int) Math.round(binary.rows() * contourScale);
            final int panelTop = 28;
            final int panelBottomMargin = 20;
            final int lineHeight = 18;
            final int columnWidth = 630;
            int linesPerColumn = Math.max(1, (scaledHeight - panelTop - panelBottomMargin) / lineHeight);
            int totalMetricLines = contourInfo.size() + 1; // +1 header line
            int requiredColumns = Math.max(1, (int) Math.ceil((double) totalMetricLines / (double) linesPerColumn));
            final int panelWidth = Math.max(1300, requiredColumns * columnWidth + 30);

            Mat contourBase = new Mat();
            org.opencv.imgproc.Imgproc.cvtColor(binary, contourBase, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);
            Mat contourBaseScaled = new Mat();
            org.opencv.imgproc.Imgproc.resize(
                contourBase,
                contourBaseScaled,
                new org.opencv.core.Size(scaledWidth, scaledHeight),
                0,
                0,
                org.opencv.imgproc.Imgproc.INTER_NEAREST
            );

            contourImage = org.opencv.core.Mat.zeros(scaledHeight, scaledWidth + panelWidth, org.opencv.core.CvType.CV_8UC3);
            Mat contourImageLeft = contourImage.submat(new org.opencv.core.Rect(0, 0, scaledWidth, scaledHeight));
            contourBaseScaled.copyTo(contourImageLeft);
            contourImageLeft.release();
            contourBase.release();
            contourBaseScaled.release();

            org.opencv.imgproc.Imgproc.cvtColor(binary, candidateImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);

            org.opencv.core.Scalar verticalLineColor = new org.opencv.core.Scalar(255, 120, 0);
            org.opencv.core.Scalar horizontalLineColor = new org.opencv.core.Scalar(0, 200, 255);
            org.opencv.core.Scalar bothColor = new org.opencv.core.Scalar(255, 0, 255);
            org.opencv.core.Scalar noneColor = new org.opencv.core.Scalar(0, 255, 0);
            org.opencv.core.Scalar excludedColor = new org.opencv.core.Scalar(160, 160, 160);

            java.util.Map<Integer, Integer> verticalGroupByCandidate = buildGroupMembershipMap(guideGrouping.verticalClusters);
            java.util.Map<Integer, Integer> horizontalGroupByCandidate = buildGroupMembershipMap(guideGrouping.horizontalClusters);
            List<SectionOverlay> sectionOverlays = buildSectionOverlays(
                candidateCenters,
                guideGrouping,
                candidateImage.cols(),
                candidateImage.rows()
            );

            int sectionIntersectionCount = 0;
            for (SectionOverlay section : sectionOverlays) {
                org.opencv.core.Scalar sectionColor = getZoneColor(section.sectionIndex);
                int left = section.left;
                int right = section.right;
                int top = section.top;
                int bottom = section.bottom;

                org.opencv.imgproc.Imgproc.rectangle(
                    candidateImage,
                    new org.opencv.core.Point(left, top),
                    new org.opencv.core.Point(right, bottom),
                    sectionColor,
                    2
                );
                org.opencv.imgproc.Imgproc.putText(
                    candidateImage,
                    "S" + (section.sectionIndex + 1)
                        + " V=" + section.verticalClusters.size()
                        + " H=" + section.horizontalClusters.size(),
                    new org.opencv.core.Point(Math.max(6, left + 4), Math.max(18, top - 4)),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    sectionColor,
                    1
                );

                List<Integer> sectionXCenters = extractUniqueAxisCenters(candidateCenters, section.horizontalClusters, true);
                List<Integer> sectionYCenters = extractUniqueAxisCenters(candidateCenters, section.verticalClusters, false);

                for (Integer x : sectionXCenters) {
                    org.opencv.imgproc.Imgproc.line(
                        candidateImage,
                        new org.opencv.core.Point(x, top),
                        new org.opencv.core.Point(x, bottom),
                        horizontalLineColor,
                        2
                    );
                }

                for (Integer y : sectionYCenters) {
                    org.opencv.imgproc.Imgproc.line(
                        candidateImage,
                        new org.opencv.core.Point(left, y),
                        new org.opencv.core.Point(right, y),
                        verticalLineColor,
                        2
                    );
                }

                for (Integer x : sectionXCenters) {
                    for (Integer y : sectionYCenters) {
                        org.opencv.imgproc.Imgproc.circle(
                            candidateImage,
                            new org.opencv.core.Point(x, y),
                            2,
                            sectionColor,
                            -1
                        );
                        sectionIntersectionCount++;
                    }
                }
            }

            for (int i = 0; i < contours.size(); i++) {
                org.opencv.core.MatOfPoint contour = contours.get(i);
                org.opencv.core.Point[] points = contour.toArray();
                org.opencv.core.Point[] scaledPoints = new org.opencv.core.Point[points.length];
                for (int p = 0; p < points.length; p++) {
                    scaledPoints[p] = new org.opencv.core.Point(points[p].x * contourScale, points[p].y * contourScale);
                }
                org.opencv.core.MatOfPoint scaledContour = new org.opencv.core.MatOfPoint();
                scaledContour.fromArray(scaledPoints);
                org.opencv.imgproc.Imgproc.drawContours(
                    contourImage,
                    java.util.Collections.singletonList(scaledContour),
                    0,
                    new org.opencv.core.Scalar(0, 255, 255),
                    1
                );
                if (i < contourInfo.size()) {
                    MarkerDetector.ContourDebugInfo info = contourInfo.get(i);
                    org.opencv.core.Rect rect = info.getBoundingRect();
                    org.opencv.core.Point labelPt = new org.opencv.core.Point(
                        rect.x * contourScale,
                        Math.max(14, rect.y * contourScale - 4)
                    );
                    org.opencv.imgproc.Imgproc.putText(
                        contourImage,
                        "#" + info.getContourIndex(),
                        labelPt,
                        org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        info.isAccepted() ? new org.opencv.core.Scalar(0, 255, 0) : new org.opencv.core.Scalar(0, 140, 255),
                        1
                    );
                }
                scaledContour.release();
            }

            org.opencv.imgproc.Imgproc.rectangle(
                contourImage,
                new org.opencv.core.Point(scaledWidth, 0),
                new org.opencv.core.Point(scaledWidth + panelWidth - 1, scaledHeight - 1),
                new org.opencv.core.Scalar(30, 30, 30),
                -1
            );

            int panelX = scaledWidth + 15;
            int panelY = panelTop;
            int maxPanelY = scaledHeight - panelBottomMargin;
            int maxColumns = Math.max(1, panelWidth / columnWidth);
            int currentColumn = 0;

            org.opencv.imgproc.Imgproc.putText(
                contourImage,
                "Contour Metrics: idx area ar ext sol wd status(reason)",
                new org.opencv.core.Point(panelX, panelY),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.45,
                new org.opencv.core.Scalar(220, 220, 220),
                1
            );
            panelY += lineHeight;

            for (MarkerDetector.ContourDebugInfo info : contourInfo) {
                if (panelY > maxPanelY) {
                    currentColumn++;
                    if (currentColumn >= maxColumns) {
                        org.opencv.imgproc.Imgproc.putText(
                            contourImage,
                            "...truncated " + (contourInfo.size() - info.getContourIndex()) + " lines",
                            new org.opencv.core.Point(panelX + currentColumn * columnWidth - columnWidth, maxPanelY),
                            org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            new org.opencv.core.Scalar(200, 200, 200),
                            1
                        );
                        break;
                    }
                    panelY = panelTop;
                }

                String line = String.format(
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
                org.opencv.imgproc.Imgproc.putText(
                    contourImage,
                    line,
                    new org.opencv.core.Point(panelX + currentColumn * columnWidth, panelY),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    info.isAccepted() ? new org.opencv.core.Scalar(120, 255, 120) : new org.opencv.core.Scalar(120, 190, 255),
                    1
                );
                panelY += lineHeight;
            }

            org.opencv.imgproc.Imgproc.putText(
                contourImage,
                "Contours: " + contours.size() + "  Accepted: " + candidateRects.size(),
                new org.opencv.core.Point(20, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new org.opencv.core.Scalar(0, 255, 255),
                2
            );

            for (int i = 0; i < candidateRects.size(); i++) {
                org.opencv.core.Rect rect = candidateRects.get(i);
                org.opencv.core.Point center = candidateCenters.get(i);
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
                org.opencv.core.Scalar stroke = isExcluded
                    ? excludedColor
                    : resolveCandidateGroupColor(inVertical, inHorizontal, verticalGroup, horizontalGroup, noneColor, bothColor);
                org.opencv.imgproc.Imgproc.rectangle(
                    candidateImage,
                    rect.tl(),
                    rect.br(),
                    stroke,
                    2
                );
                org.opencv.imgproc.Imgproc.circle(
                    candidateImage,
                    center,
                    3,
                    stroke,
                    -1
                );
                org.opencv.imgproc.Imgproc.putText(
                    candidateImage,
                    "C" + i + "[" + guideTag + "]",
                    new org.opencv.core.Point(rect.x, Math.max(15, rect.y - 5)),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    stroke,
                    1
                );
            }
            org.opencv.imgproc.Imgproc.putText(
                candidateImage,
                "Candidates: " + candidateRects.size(),
                new org.opencv.core.Point(20, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new org.opencv.core.Scalar(0, 255, 0),
                2
            );
            org.opencv.imgproc.Imgproc.putText(
                candidateImage,
                "Guide Groups - VLines=" + guideGrouping.verticalClusters.size()
                    + " HLines=" + guideGrouping.horizontalClusters.size()
                    + " VMembers=" + guideGrouping.verticalCandidateIndices.size()
                    + " HMembers=" + guideGrouping.horizontalCandidateIndices.size()
                    + " Sections=" + sectionOverlays.size()
                    + " Intersections=" + sectionIntersectionCount
                    + " ExcludedCorners=" + excludedCornerIndices.size(),
                new org.opencv.core.Point(20, 58),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.55,
                new org.opencv.core.Scalar(255, 255, 255),
                2
            );
            org.opencv.imgproc.Imgproc.putText(
                candidateImage,
                "Legend: S#=section, orange=horizontal-from-vertical-members, cyan=vertical-from-horizontal-members",
                new org.opencv.core.Point(20, 84),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.50,
                new org.opencv.core.Scalar(230, 230, 230),
                1
            );

            saveImage("05_marker_contours.png", contourImage);
            saveImage("06_marker_candidates.png", candidateImage);
            LOGGER.info("Marker debug images saved - contours=" + contours.size() + ", candidates=" + candidateRects.size());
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
                                              List<org.opencv.core.Point> corners) {
        if (!shouldSaveDebugOutputs()
            || warpedBinary == null || warpedBinary.empty()
            || sourceBinary == null || sourceBinary.empty()
            || questions == null
            || corners == null || corners.size() != 4) {
            return;
        }

        Mat layoutImage = new Mat();
        try {
            org.opencv.imgproc.Imgproc.cvtColor(warpedBinary, layoutImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);

            if (calibrationDebug != null) {
                boolean bothMarkerDerived = calibrationDebug.isRowGuidesUsed() && calibrationDebug.isColumnGuidesUsed();
                org.opencv.core.Scalar intersectionColor = bothMarkerDerived
                    ? new org.opencv.core.Scalar(0, 255, 0)
                    : new org.opencv.core.Scalar(0, 165, 255);

                int intersections = 0;
                List<SheetLayout.SectionGuideDebug> sectionGuides = calibrationDebug.getSections();

                if (sectionGuides != null && !sectionGuides.isEmpty()) {
                    for (int sectionIndex = 0; sectionIndex < sectionGuides.size(); sectionIndex++) {
                        SheetLayout.SectionGuideDebug section = sectionGuides.get(sectionIndex);
                        List<Integer> sectionRows = section.getRowYs();
                        List<List<Integer>> sectionBlocks = section.getBlockChoiceXs();
                        List<List<Integer>> sectionBlockRows = section.getBlockRowYs();
                        List<org.opencv.core.Point> verticalCandidates = section.getVerticalCandidates();
                        List<org.opencv.core.Point> horizontalCandidates = section.getHorizontalCandidates();

                        boolean hasGroupCandidates = verticalCandidates != null && !verticalCandidates.isEmpty()
                            && horizontalCandidates != null && !horizontalCandidates.isEmpty();

                        int minY = Integer.MAX_VALUE;
                        int maxY = Integer.MIN_VALUE;
                        int minX = Integer.MAX_VALUE;
                        int maxX = Integer.MIN_VALUE;

                        if (hasGroupCandidates) {
                            for (org.opencv.core.Point p : verticalCandidates) {
                                int y = (int) Math.round(p.y);
                                minY = Math.min(minY, y);
                                maxY = Math.max(maxY, y);
                            }
                            for (org.opencv.core.Point p : horizontalCandidates) {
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

                            // Draw candidate-member guide lines (as requested):
                            // - vertical lines from horizontal-group members
                            // - horizontal lines from vertical-group members
                            for (org.opencv.core.Point p : horizontalCandidates) {
                                int x = clamp((int) Math.round(p.x), 0, layoutImage.cols() - 1);
                                org.opencv.imgproc.Imgproc.line(
                                    layoutImage,
                                    new org.opencv.core.Point(x, zoneTop),
                                    new org.opencv.core.Point(x, zoneBottom),
                                    new org.opencv.core.Scalar(160, 0, 255),
                                    3
                                );
                            }

                            for (org.opencv.core.Point p : verticalCandidates) {
                                int y = clamp((int) Math.round(p.y), 0, layoutImage.rows() - 1);
                                org.opencv.imgproc.Imgproc.line(
                                    layoutImage,
                                    new org.opencv.core.Point(zoneLeft, y),
                                    new org.opencv.core.Point(zoneRight, y),
                                    new org.opencv.core.Scalar(255, 120, 0),
                                    3
                                );
                            }

                            for (org.opencv.core.Point hPoint : horizontalCandidates) {
                                int x = clamp((int) Math.round(hPoint.x), 0, layoutImage.cols() - 1);
                                for (org.opencv.core.Point vPoint : verticalCandidates) {
                                    int y = clamp((int) Math.round(vPoint.y), 0, layoutImage.rows() - 1);
                                    org.opencv.imgproc.Imgproc.circle(
                                        layoutImage,
                                        new org.opencv.core.Point(x, y),
                                        3,
                                        intersectionColor,
                                        -1
                                    );
                                    intersections++;
                                }
                            }
                        } else {
                            for (Integer y : sectionRows) {
                                org.opencv.imgproc.Imgproc.line(
                                    layoutImage,
                                    new org.opencv.core.Point(0, y),
                                    new org.opencv.core.Point(layoutImage.cols() - 1, y),
                                    new org.opencv.core.Scalar(255, 120, 0),
                                    1
                                );
                            }

                            java.util.Set<Integer> sectionXs = new java.util.TreeSet<>();
                            for (List<Integer> blockChoiceXs : sectionBlocks) {
                                sectionXs.addAll(blockChoiceXs);
                            }
                            for (Integer x : sectionXs) {
                                org.opencv.imgproc.Imgproc.line(
                                    layoutImage,
                                    new org.opencv.core.Point(x, 0),
                                    new org.opencv.core.Point(x, layoutImage.rows() - 1),
                                    new org.opencv.core.Scalar(160, 0, 255),
                                    1
                                );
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
                                        org.opencv.imgproc.Imgproc.circle(
                                            layoutImage,
                                            new org.opencv.core.Point(x, y),
                                            2,
                                            intersectionColor,
                                            -1
                                        );
                                        intersections++;
                                    }
                                }
                            }

                            if (anchorY > Integer.MIN_VALUE) {
                                zoneBottomY = Math.max(zoneBottomY, anchorY);
                            }

                            if (blockMinX < Integer.MAX_VALUE && anchorY > Integer.MIN_VALUE) {
                                int anchorX = (int) Math.round((blockMinX + blockMaxX) / 2.0);
                                org.opencv.imgproc.Imgproc.circle(
                                    layoutImage,
                                    new org.opencv.core.Point(anchorX, anchorY),
                                    5,
                                    new org.opencv.core.Scalar(255, 255, 0),
                                    2
                                );
                                String anchorLabel = String.format("B%d anchorY=%d", blockIndex + 1, anchorY);
                                org.opencv.imgproc.Imgproc.putText(
                                    layoutImage,
                                    anchorLabel,
                                    new org.opencv.core.Point(Math.max(6, blockMinX - 12), Math.min(layoutImage.rows() - 6, anchorY + 22)),
                                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                                    0.42,
                                    new org.opencv.core.Scalar(255, 255, 0),
                                    1
                                );
                            }
                        }

                        if (minX < Integer.MAX_VALUE && minY < Integer.MAX_VALUE) {
                            int padX = 22;
                            int padY = 16;
                            int zoneMaxY = zoneBottomY > Integer.MIN_VALUE ? zoneBottomY : maxY;
                            org.opencv.core.Point tl = new org.opencv.core.Point(
                                Math.max(0, minX - padX),
                                Math.max(0, minY - padY)
                            );
                            org.opencv.core.Point br = new org.opencv.core.Point(
                                Math.min(layoutImage.cols() - 1, maxX + padX),
                                Math.min(layoutImage.rows() - 1, zoneMaxY + padY)
                            );
                            org.opencv.imgproc.Imgproc.rectangle(
                                layoutImage,
                                tl,
                                br,
                                new org.opencv.core.Scalar(0, 215, 255),
                                2
                            );

                            int choicesPerRow = 0;
                            for (List<Integer> block : sectionBlocks) {
                                choicesPerRow += block.size();
                            }
                            String sectionLabel = String.format(
                                "Z%d %s rows=%d blocks=%d choices/row=%d",
                                sectionIndex + 1,
                                section.getType(),
                                sectionRows.size(),
                                sectionBlocks.size(),
                                choicesPerRow
                            );
                            org.opencv.imgproc.Imgproc.putText(
                                layoutImage,
                                sectionLabel,
                                new org.opencv.core.Point(Math.max(8, tl.x), Math.max(18, tl.y - 6)),
                                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                                0.48,
                                new org.opencv.core.Scalar(0, 215, 255),
                                1
                            );
                        }
                    }
                } else {
                    for (Integer y : calibrationDebug.getRowYs()) {
                        org.opencv.imgproc.Imgproc.line(
                            layoutImage,
                            new org.opencv.core.Point(0, y),
                            new org.opencv.core.Point(layoutImage.cols() - 1, y),
                            new org.opencv.core.Scalar(255, 120, 0),
                            1
                        );
                    }

                    java.util.Set<Integer> uniqueColumnXs = new java.util.TreeSet<>();
                    for (List<Integer> blockChoiceXs : calibrationDebug.getBlockChoiceXs()) {
                        uniqueColumnXs.addAll(blockChoiceXs);
                    }
                    for (Integer x : uniqueColumnXs) {
                        org.opencv.imgproc.Imgproc.line(
                            layoutImage,
                            new org.opencv.core.Point(x, 0),
                            new org.opencv.core.Point(x, layoutImage.rows() - 1),
                            new org.opencv.core.Scalar(160, 0, 255),
                            1
                        );
                    }

                    for (List<Integer> blockChoiceXs : calibrationDebug.getBlockChoiceXs()) {
                        for (Integer x : blockChoiceXs) {
                            for (Integer y : calibrationDebug.getRowYs()) {
                                org.opencv.imgproc.Imgproc.circle(
                                    layoutImage,
                                    new org.opencv.core.Point(x, y),
                                    2,
                                    intersectionColor,
                                    -1
                                );
                                intersections++;
                            }
                        }
                    }
                }

                org.opencv.imgproc.Imgproc.putText(
                    layoutImage,
                    "Guide Intersections: " + intersections
                        + " (" + (bothMarkerDerived ? "marker-derived" : "fallback-included") + ")",
                    new org.opencv.core.Point(20, 86),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    new org.opencv.core.Scalar(255, 255, 255),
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
                org.opencv.core.Rect anchor = firstBubble.getRoi();
                org.opencv.imgproc.Imgproc.putText(
                    layoutImage,
                    formatQuestionLabel(region),
                    new org.opencv.core.Point(Math.max(2, anchor.x - 52), anchor.y + 18),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    new org.opencv.core.Scalar(0, 255, 255),
                    1
                );
                LOGGER.info("QUESTION_LAYOUT_OVERLAY " + formatQuestionLabel(region));

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    org.opencv.core.Rect roi = bubble.getRoi();
                    org.opencv.imgproc.Imgproc.rectangle(
                        layoutImage,
                        roi.tl(),
                        roi.br(),
                        new org.opencv.core.Scalar(0, 255, 0),
                        2
                    );
                    org.opencv.core.Point center = new org.opencv.core.Point(
                        roi.x + roi.width / 2.0,
                        roi.y + roi.height / 2.0
                    );
                    org.opencv.imgproc.Imgproc.circle(
                        layoutImage,
                        center,
                        3,
                        new org.opencv.core.Scalar(0, 255, 255),
                        -1
                    );
                    org.opencv.imgproc.Imgproc.putText(
                        layoutImage,
                        bubble.getChoice(),
                        new org.opencv.core.Point(roi.x + 4, Math.max(12, roi.y - 4)),
                        org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        new org.opencv.core.Scalar(255, 200, 0),
                        1
                    );
                    bubbleCount++;
                }
            }

            org.opencv.imgproc.Imgproc.putText(
                layoutImage,
                "Layout Model - Questions: " + questions.size() + ", Bubbles: " + bubbleCount,
                new org.opencv.core.Point(20, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.8,
                new org.opencv.core.Scalar(255, 255, 255),
                2
            );
            if (calibrationDebug != null) {
                org.opencv.imgproc.Imgproc.putText(
                    layoutImage,
                    "RowGuides=" + calibrationDebug.isRowGuidesUsed()
                        + ", ColGuides=" + calibrationDebug.isColumnGuidesUsed(),
                    new org.opencv.core.Point(20, 58),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    new org.opencv.core.Scalar(255, 255, 255),
                    2
                );
            }

            saveImage(filename, layoutImage);
            Mat layoutOnSource = projectWarpedLayoutToSource(layoutImage, sourceBinary, corners);
            saveImage(appendFilenameSuffix(filename, "_source"), layoutOnSource);
            layoutOnSource.release();
            LOGGER.info("Layout model images saved - warpedFile=" + filename
                + ", sourceFile=" + appendFilenameSuffix(filename, "_source")
                + ", questions=" + questions.size() + ", bubbles=" + bubbleCount);
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save question layout model image", e);
        } finally {
            layoutImage.release();
        }
    }

    private Mat projectWarpedLayoutToSource(Mat warpedLayout, Mat sourceBinary, List<org.opencv.core.Point> corners) {
        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            new org.opencv.core.Point(0, 0),
            new org.opencv.core.Point(normalizedWidth - 1, 0),
            new org.opencv.core.Point(normalizedWidth - 1, normalizedHeight - 1),
            new org.opencv.core.Point(0, normalizedHeight - 1)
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
            transform = org.opencv.imgproc.Imgproc.getPerspectiveTransform(srcPts, dstPts);
            org.opencv.imgproc.Imgproc.warpPerspective(
                warpedLayout,
                projected,
                transform,
                new org.opencv.core.Size(sourceBinary.cols(), sourceBinary.rows()),
                org.opencv.imgproc.Imgproc.INTER_LINEAR,
                org.opencv.core.Core.BORDER_CONSTANT,
                new org.opencv.core.Scalar(0, 0, 0)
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
            org.opencv.imgproc.Imgproc.cvtColor(warpedBinary, finalImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);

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
                java.util.Map<Integer, String> selectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(answer)
                    : java.util.Collections.emptyMap();

                if (answer != null && !answer.trim().isEmpty() && !"BLANK".equalsIgnoreCase(answer)) {
                    answeredCount++;
                }

                edu.laman.omr.model.Bubble firstBubble = bubbles.get(0);
                org.opencv.core.Rect firstRoi = firstBubble.getRoi();
                String label = formatQuestionLabel(region) + "=" + (answer == null ? "-" : answer);
                if (diagnostic != null && !diagnostic.trim().isEmpty()) {
                    label = label + " [" + diagnostic + "]";
                }
                org.opencv.imgproc.Imgproc.putText(
                    finalImage,
                    label,
                    new org.opencv.core.Point(Math.max(4, firstRoi.x - 60), Math.max(14, firstRoi.y - 4)),
                    org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    new org.opencv.core.Scalar(0, 255, 255),
                    1
                );
                LOGGER.info("ANSWER_OVERLAY " + label);

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    org.opencv.core.Rect roi = bubble.getRoi();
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

                    org.opencv.core.Scalar stroke = selected
                        ? new org.opencv.core.Scalar(255, 0, 0)   // Blue in BGR
                        : new org.opencv.core.Scalar(0, 220, 0);

                    org.opencv.imgproc.Imgproc.rectangle(finalImage, roi.tl(), roi.br(), stroke, 2);

                    org.opencv.core.Point center = new org.opencv.core.Point(
                        roi.x + roi.width / 2.0,
                        roi.y + roi.height / 2.0
                    );
                    org.opencv.imgproc.Imgproc.circle(finalImage, center, 2, stroke, -1);
                    org.opencv.imgproc.Imgproc.putText(
                        finalImage,
                        bubble.getChoice(),
                        new org.opencv.core.Point(roi.x + 4, Math.max(12, roi.y - 3)),
                        org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                        0.40,
                        stroke,
                        1
                    );
                    bubbleCount++;
                }

                org.opencv.core.Point expectedCenter = findExpectedBubbleCenter(bubbles, expected);
                if (expectedCenter != null) {
                    org.opencv.imgproc.Imgproc.circle(
                        finalImage,
                        expectedCenter,
                        7,
                        new org.opencv.core.Scalar(0, 255, 0),
                        2
                    );
                }
            }

            org.opencv.imgproc.Imgproc.putText(
                finalImage,
                "Final Result - Questions: " + questions.size() + ", Answered: " + answeredCount + ", Bubbles: " + bubbleCount,
                new org.opencv.core.Point(20, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.75,
                new org.opencv.core.Scalar(255, 255, 255),
                2
            );
            org.opencv.imgproc.Imgproc.putText(
                finalImage,
                "Blue = interpreted answer, Green = expected answer",
                new org.opencv.core.Point(20, 58),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.62,
                new org.opencv.core.Scalar(255, 0, 0),
                2
            );

            saveImage(filename, finalImage);
            LOGGER.info("Final result image saved - file=" + filename + ", answered=" + answeredCount + "/" + questions.size());
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save final answer image", e);
        } finally {
            finalImage.release();
        }
    }

    /**
     * Save compare-focused final visualization with only filled circles:
     * - Green: expected answer from key
     * - Red: selected answer that is wrong
     */
    private void saveFinalAnswerCompareImage(String filename,
                                             String finalResultOutputPath,
                                             Mat warpedBinary,
                                             Mat sourceGray,
                                             List<org.opencv.core.Point> corners,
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
                org.opencv.imgproc.Imgproc.cvtColor(sourceGray, compareImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);
                warpedToSource = buildWarpedToSourceTransform(corners);
            } else {
                org.opencv.imgproc.Imgproc.cvtColor(warpedBinary, compareImage, org.opencv.imgproc.Imgproc.COLOR_GRAY2BGR);
            }

            int wrongCount = 0;
            int expectedCount = 0;
            int expectedMissingCount = 0;
            int expectedRadius = compareOverlayCircleRadius;
            int wrongRadius = Math.max(1, compareOverlayCircleRadius - 1);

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
                java.util.Map<Integer, String> expectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(expected)
                    : java.util.Collections.emptyMap();
                java.util.Map<Integer, String> selectedShortByColumn = shortAnswerRegion
                    ? parseShortAnswerValueByColumn(answer)
                    : java.util.Collections.emptyMap();

                for (edu.laman.omr.model.Bubble bubble : bubbles) {
                    org.opencv.core.Rect roi = bubble.getRoi();
                    org.opencv.core.Point center = new org.opencv.core.Point(
                        roi.x + roi.width / 2.0,
                        roi.y + roi.height / 2.0
                    );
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
                            ? bubble.getChoice().trim().toUpperCase(java.util.Locale.ROOT)
                            : "";
                        String normalizedExpected = expected != null
                            ? expected.trim().toUpperCase(java.util.Locale.ROOT)
                            : "";
                        expectedSelected = !normalizedExpected.isEmpty() && normalizedExpected.equals(bubbleChoice);
                        answerSelected = isSelectedChoice(answer, bubble.getChoice());
                    }

                    if (expectedSelected) {
                        org.opencv.core.Scalar expectedColor = missingScannedAnswer
                            ? new org.opencv.core.Scalar(255, 0, 0)
                            : new org.opencv.core.Scalar(0, 255, 0);
                        org.opencv.imgproc.Imgproc.circle(
                            compareImage,
                            center,
                            expectedRadius,
                            expectedColor,
                            -1
                        );
                        expectedCount++;
                        if (missingScannedAnswer) {
                            expectedMissingCount++;
                        }
                    }

                    // If both are on the same bubble position, keep only green.
                    if (answerSelected && !expectedSelected) {
                        org.opencv.imgproc.Imgproc.circle(
                            compareImage,
                            center,
                            wrongRadius,
                            new org.opencv.core.Scalar(0, 0, 255),
                            -1
                        );
                        wrongCount++;
                    }
                }
            }

            org.opencv.imgproc.Imgproc.putText(
                compareImage,
                "Compare - Green: Expected, Blue: Expected (Missing SA), Red: Wrong",
                new org.opencv.core.Point(20, 30),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.75,
                new org.opencv.core.Scalar(255, 255, 255),
                2
            );
            org.opencv.imgproc.Imgproc.putText(
                compareImage,
                "Wrong=" + wrongCount + ", Expected=" + expectedCount + ", MissingSAExpected=" + expectedMissingCount
                    + ", Radius=" + compareOverlayCircleRadius,
                new org.opencv.core.Point(20, 58),
                org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
                0.62,
                new org.opencv.core.Scalar(255, 255, 255),
                2
            );

            if (saveDebugOutputs) {
                saveImage(filename, compareImage);
                LOGGER.info("Final compare image saved - file=" + filename
                    + ", wrong=" + wrongCount + ", expected=" + expectedCount
                    + ", expectedMissing=" + expectedMissingCount
                    + ", radius=" + compareOverlayCircleRadius);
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

    private Mat buildWarpedToSourceTransform(List<org.opencv.core.Point> corners) {
        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            new org.opencv.core.Point(0, 0),
            new org.opencv.core.Point(normalizedWidth - 1, 0),
            new org.opencv.core.Point(normalizedWidth - 1, normalizedHeight - 1),
            new org.opencv.core.Point(0, normalizedHeight - 1)
        );
        org.opencv.core.MatOfPoint2f dstPts = new org.opencv.core.MatOfPoint2f(
            corners.get(0),
            corners.get(1),
            corners.get(2),
            corners.get(3)
        );
        try {
            return org.opencv.imgproc.Imgproc.getPerspectiveTransform(srcPts, dstPts);
        } finally {
            srcPts.release();
            dstPts.release();
        }
    }

    private org.opencv.core.Point mapPointWithHomography(org.opencv.core.Point point,
                                                         Mat homography,
                                                         int maxCols,
                                                         int maxRows) {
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
        return new org.opencv.core.Point(clampedX, clampedY);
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
                grouped = grouped + "-" + region.getGroupedQuestionSuffix().toUpperCase(java.util.Locale.ROOT);
            }
            return grouped;
        }
        if (region.getSectionIndex() > 0 && region.getSectionQuestionNumber() > 0) {
            return "S" + section + "-Q" + region.getSectionQuestionNumber();
        }
        return "Q" + region.getQuestionNumber();
    }

    private String expectedAnswerForRegion(QuestionRegion region, boolean shortAnswerRegion) {
        if (region == null || expectedAnswersByLabel == null || expectedAnswersByLabel.isEmpty()) {
            return null;
        }

        String label = buildSectionQuestionLabel(region);
        String expected = findExpectedAnswerByLabel(label);

        // Keep short-answer compare stable even when detected section index drifts (for example S4-Qn vs key S3-Qn).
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
            return expected.trim().toUpperCase(java.util.Locale.ROOT);
        }
        return null;
    }

    private String findExpectedAnswerByLabel(String label) {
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

    private org.opencv.core.Point findExpectedBubbleCenter(List<edu.laman.omr.model.Bubble> bubbles, String expected) {
        if (bubbles == null || bubbles.isEmpty() || expected == null || expected.trim().isEmpty()) {
            return null;
        }
        String expectedChoice = expected.trim().toUpperCase(java.util.Locale.ROOT);
        for (edu.laman.omr.model.Bubble bubble : bubbles) {
            if (bubble == null || bubble.getChoice() == null) {
                continue;
            }
            if (!expectedChoice.equals(bubble.getChoice().trim().toUpperCase(java.util.Locale.ROOT))) {
                continue;
            }
            org.opencv.core.Rect roi = bubble.getRoi();
            return new org.opencv.core.Point(
                roi.x + roi.width / 2.0,
                roi.y + roi.height / 2.0
            );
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

    private java.util.Map<Integer, String> parseShortAnswerValueByColumn(String value) {
        java.util.Map<Integer, String> byColumn = new java.util.HashMap<>();
        if (value == null) {
            return byColumn;
        }
        String normalized = value.trim();
        if (normalized.isEmpty()) {
            return byColumn;
        }
        String upper = normalized.toUpperCase(java.util.Locale.ROOT);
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
            // Each visible character maps to exactly one column position.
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
        String normalizedAnswer = interpretedAnswer.trim().toUpperCase(java.util.Locale.ROOT);
        String normalizedChoice = choice.trim().toUpperCase(java.util.Locale.ROOT);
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
        String normalized = interpretedAnswer.trim().toUpperCase(java.util.Locale.ROOT);
        return normalized.isEmpty() || "BLANK".equals(normalized) || "NO_ANSWER".equals(normalized);
    }

    private boolean hasExpectedAnswer(String expectedAnswer) {
        if (expectedAnswer == null) {
            return false;
        }
        String normalized = expectedAnswer.trim().toUpperCase(java.util.Locale.ROOT);
        return !normalized.isEmpty() && !"NO_ANSWER".equals(normalized) && !"NO_ANSWER_KEY".equals(normalized);
    }

    private void savePointSummaryImage(String filename,
                                       String finalResultOutputPath,
                                       Mat compareImage,
                                       Mat warpedToSource,
                                       List<org.opencv.core.Point> corners,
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
            java.util.Map<Integer, ScoreCounter> section2ByQuestion = new java.util.TreeMap<>();

            java.util.Map<Integer, Double> anchorYBySection = new java.util.HashMap<>();
            java.util.Map<Integer, Double> anchorYByTfGroup = new java.util.TreeMap<>();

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
                drawPointText(summary, corners, 1,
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
                drawPointText(summary, corners, 2,
                    "S2-Q" + q + " " + c.correct + "/" + c.total,
                    baseY,
                    tfLine++);
            }

            if (section3.total > 0 && anchorYBySection.containsKey(3)) {
                drawPointText(summary, corners, 3,
                    "S3 " + section3.correct + "/" + section3.total,
                    anchorYBySection.get(3),
                    0);
            }

            if (saveDebugOutputs) {
                saveImage(filename, summary);
                LOGGER.info("Point summary image saved - file=" + filename
                    + ", S1=" + section1.correct + "/" + section1.total
                    + ", S2Groups=" + section2ByQuestion.size()
                    + ", S3=" + section3.correct + "/" + section3.total);
            }
            if (saveFinalResultImage) {
                saveImageAbsolute(finalResultOutputPath, summary);
                LOGGER.info("Final result image saved - file=" + finalResultOutputPath
                    + ", S1=" + section1.correct + "/" + section1.total
                    + ", S2Groups=" + section2ByQuestion.size()
                    + ", S3=" + section3.correct + "/" + section3.total);
            }
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to save point summary image", e);
        } finally {
            summary.release();
        }
    }

    private void drawPointText(Mat image,
                               List<org.opencv.core.Point> corners,
                               int section,
                               String text,
                               double anchorY,
                               int lineOffset) {
        if (image == null || image.empty() || text == null || text.trim().isEmpty()) {
            return;
        }
        double lineGap = 32.0 * Math.max(0.6, pointOverlayTextScale);
        double y = clamp(anchorY + (lineOffset * lineGap), 20.0, image.rows() - 12.0);
        double x = 20.0;
        if (corners != null && corners.size() == 4) {
            org.opencv.core.Point tl = corners.get(0);
            org.opencv.core.Point bl = corners.get(3);
            x = leftEdgeXAtY(tl, bl, y) + 10.0;
        }
        x = clamp(x, 4.0, image.cols() - 260.0);

        org.opencv.imgproc.Imgproc.putText(
            image,
            text,
            new org.opencv.core.Point(x, y),
            org.opencv.imgproc.Imgproc.FONT_HERSHEY_SIMPLEX,
            pointOverlayTextScale,
            new org.opencv.core.Scalar(pointOverlayTextBlue, pointOverlayTextGreen, pointOverlayTextRed),
            Math.max(1, (int) Math.round((pointOverlayTextBold ? 2.0 : 1.0) * pointOverlayTextThicknessScale))
        );
    }

    private boolean isValidColorChannel(int value) {
        return value >= 0 && value <= 255;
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
            String choice = bubble.getChoice().trim().toUpperCase(java.util.Locale.ROOT);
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
        return value.trim().toUpperCase(java.util.Locale.ROOT);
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
        org.opencv.core.Rect roi = bubble.getRoi();
        org.opencv.core.Point center = new org.opencv.core.Point(roi.x + roi.width / 2.0, roi.y + roi.height / 2.0);
        if (warpedToSource != null) {
            org.opencv.core.Point mapped = mapPointWithHomography(center, warpedToSource, Integer.MAX_VALUE / 4, maxRows);
            if (mapped != null) {
                return clamp(mapped.y, 20.0, maxRows - 12.0);
            }
        }
        return clamp(center.y, 20.0, maxRows - 12.0);
    }

    private double leftEdgeXAtY(org.opencv.core.Point tl, org.opencv.core.Point bl, double y) {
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

    private CandidateGuideGrouping analyzeCandidateGuideGrouping(List<org.opencv.core.Point> candidateCenters,
                                                                 java.util.Set<Integer> excludedCandidateIndices) {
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

        java.util.Set<Integer> verticalIndices = new java.util.HashSet<>();
        for (GuideCluster cluster : verticalClusters) {
            verticalIndices.addAll(cluster.indices);
        }

        java.util.Set<Integer> horizontalIndices = new java.util.HashSet<>();
        for (GuideCluster cluster : horizontalClusters) {
            horizontalIndices.addAll(cluster.indices);
        }

        return new CandidateGuideGrouping(verticalClusters, horizontalClusters, verticalIndices, horizontalIndices);
    }

    private List<GuideCluster> splitVerticalClustersBySpacing(List<org.opencv.core.Point> centers,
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

    private List<GuideCluster> splitHorizontalClustersBySpacing(List<org.opencv.core.Point> centers,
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

    private List<GuideCluster> clusterCandidatesByAxis(List<org.opencv.core.Point> centers,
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
                                   List<org.opencv.core.Point> centers,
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
        final java.util.Set<Integer> verticalCandidateIndices;
        final java.util.Set<Integer> horizontalCandidateIndices;

        CandidateGuideGrouping(List<GuideCluster> verticalClusters,
                               List<GuideCluster> horizontalClusters,
                               java.util.Set<Integer> verticalCandidateIndices,
                               java.util.Set<Integer> horizontalCandidateIndices) {
            this.verticalClusters = verticalClusters;
            this.horizontalClusters = horizontalClusters;
            this.verticalCandidateIndices = verticalCandidateIndices;
            this.horizontalCandidateIndices = horizontalCandidateIndices;
        }
    }

    private java.util.Set<Integer> findCornerCandidateIndices(List<org.opencv.core.Point> candidateCenters,
                                                              List<org.opencv.core.Point> corners) {
        java.util.Set<Integer> excluded = new java.util.HashSet<>();
        if (candidateCenters == null || candidateCenters.isEmpty() || corners == null || corners.isEmpty()) {
            return excluded;
        }

        // Corner points are expected from candidate centers; tolerance handles small float drift.
        final double maxDistance = 12.0;
        for (org.opencv.core.Point corner : corners) {
            int nearest = findNearestCandidateIndex(candidateCenters, corner, excluded);
            if (nearest < 0) {
                continue;
            }
            org.opencv.core.Point center = candidateCenters.get(nearest);
            double dx = center.x - corner.x;
            double dy = center.y - corner.y;
            double distance = Math.sqrt(dx * dx + dy * dy);
            if (distance <= maxDistance || excluded.size() < 4) {
                excluded.add(nearest);
            }
        }

        return excluded;
    }

    private int findNearestCandidateIndex(List<org.opencv.core.Point> candidateCenters,
                                          org.opencv.core.Point target,
                                          java.util.Set<Integer> skipIndices) {
        int bestIndex = -1;
        double bestDist = Double.MAX_VALUE;
        for (int i = 0; i < candidateCenters.size(); i++) {
            if (skipIndices != null && skipIndices.contains(i)) {
                continue;
            }
            org.opencv.core.Point center = candidateCenters.get(i);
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

    private void logGuideGroups(String filePath,
                                long scanId,
                                List<org.opencv.core.Point> candidateCenters,
                                java.util.Set<Integer> excludedCornerIndices,
                                CandidateGuideGrouping grouping) {
        int total = candidateCenters != null ? candidateCenters.size() : 0;
        int excluded = excludedCornerIndices != null ? excludedCornerIndices.size() : 0;
        logResult(
            "MARKER_GUIDE_GROUPS scanId=" + scanId
                + " file=" + filePath
                + " candidates=" + total
                + " excludedCorners=" + excluded
                + " verticalGroups=" + grouping.verticalClusters.size()
                + " horizontalGroups=" + grouping.horizontalClusters.size()
        );

        for (int i = 0; i < grouping.verticalClusters.size(); i++) {
            GuideCluster cluster = grouping.verticalClusters.get(i);
            logResult(
                "MARKER_VERTICAL_GROUP scanId=" + scanId
                    + " file=" + filePath
                    + " group=" + (i + 1)
                    + " x=" + formatMetric(cluster.value, 1)
                    + " count=" + cluster.indices.size()
                    + " spacings=" + formatVerticalSpacings(candidateCenters, cluster.indices)
                    + " points=" + formatClusterPoints(candidateCenters, cluster.indices)
            );
        }

        for (int i = 0; i < grouping.horizontalClusters.size(); i++) {
            GuideCluster cluster = grouping.horizontalClusters.get(i);
            logResult(
                "MARKER_HORIZONTAL_GROUP scanId=" + scanId
                    + " file=" + filePath
                    + " group=" + (i + 1)
                    + " y=" + formatMetric(cluster.value, 1)
                    + " count=" + cluster.indices.size()
                    + " points=" + formatClusterPoints(candidateCenters, cluster.indices)
            );
        }
    }

    private String formatClusterPoints(List<org.opencv.core.Point> candidateCenters, List<Integer> indices) {
        if (candidateCenters == null || indices == null || indices.isEmpty()) {
            return "[]";
        }

        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < indices.size(); i++) {
            int index = indices.get(i);
            org.opencv.core.Point p = candidateCenters.get(index);
            if (i > 0) {
                sb.append(",");
            }
            sb.append("(")
                .append(formatMetric(p.x, 1))
                .append(";")
                .append(formatMetric(p.y, 1))
                .append(")");
        }
        sb.append("]");
        return sb.toString();
    }

    private String formatVerticalSpacings(List<org.opencv.core.Point> candidateCenters, List<Integer> indices) {
        if (candidateCenters == null || indices == null || indices.size() < 2) {
            return "[]";
        }

        List<Integer> sortedByYDesc = new ArrayList<>(indices);
        sortedByYDesc.sort((a, b) -> Double.compare(candidateCenters.get(b).y, candidateCenters.get(a).y));

        StringBuilder sb = new StringBuilder("[");
        for (int i = 1; i < sortedByYDesc.size(); i++) {
            if (i > 1) {
                sb.append(",");
            }
            org.opencv.core.Point above = candidateCenters.get(sortedByYDesc.get(i - 1));
            org.opencv.core.Point below = candidateCenters.get(sortedByYDesc.get(i));
            sb.append(formatMetric(Math.abs(above.y - below.y), 1));
        }
        sb.append("]");
        return sb.toString();
    }

    private java.util.Map<Integer, Integer> buildGroupMembershipMap(List<GuideCluster> clusters) {
        java.util.Map<Integer, Integer> memberships = new java.util.HashMap<>();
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

    private org.opencv.core.Scalar resolveCandidateGroupColor(boolean inVertical,
                                                              boolean inHorizontal,
                                                              int verticalGroup,
                                                              int horizontalGroup,
                                                              org.opencv.core.Scalar fallback,
                                                              org.opencv.core.Scalar bothFallback) {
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

    private org.opencv.core.Scalar blendColors(org.opencv.core.Scalar a, org.opencv.core.Scalar b) {
        return new org.opencv.core.Scalar(
            (a.val[0] + b.val[0]) / 2.0,
            (a.val[1] + b.val[1]) / 2.0,
            (a.val[2] + b.val[2]) / 2.0
        );
    }

    private org.opencv.core.Scalar getVerticalGroupColor(int groupIndex) {
        org.opencv.core.Scalar[] palette = new org.opencv.core.Scalar[] {
            new org.opencv.core.Scalar(255, 100, 0),
            new org.opencv.core.Scalar(255, 0, 200),
            new org.opencv.core.Scalar(80, 220, 80),
            new org.opencv.core.Scalar(0, 210, 255),
            new org.opencv.core.Scalar(200, 120, 255),
            new org.opencv.core.Scalar(180, 255, 0)
        };
        return palette[Math.floorMod(groupIndex, palette.length)];
    }

    private org.opencv.core.Scalar getHorizontalGroupColor(int groupIndex) {
        org.opencv.core.Scalar[] palette = new org.opencv.core.Scalar[] {
            new org.opencv.core.Scalar(0, 255, 255),
            new org.opencv.core.Scalar(120, 255, 0),
            new org.opencv.core.Scalar(255, 180, 0),
            new org.opencv.core.Scalar(255, 0, 120),
            new org.opencv.core.Scalar(80, 200, 255),
            new org.opencv.core.Scalar(220, 120, 120)
        };
        return palette[Math.floorMod(groupIndex, palette.length)];
    }

    private org.opencv.core.Scalar getZoneColor(int zoneIndex) {
        org.opencv.core.Scalar[] palette = new org.opencv.core.Scalar[] {
            new org.opencv.core.Scalar(0, 255, 80),
            new org.opencv.core.Scalar(255, 180, 40),
            new org.opencv.core.Scalar(255, 80, 220),
            new org.opencv.core.Scalar(80, 220, 255),
            new org.opencv.core.Scalar(160, 255, 0),
            new org.opencv.core.Scalar(255, 130, 130)
        };
        return palette[Math.floorMod(zoneIndex, palette.length)];
    }

    private int clamp(int value, int min, int max) {
        return Math.max(min, Math.min(max, value));
    }

    private List<GuideZone> buildAnswerZones(List<org.opencv.core.Point> candidateCenters,
                                             List<GuideCluster> verticalClusters,
                                             List<GuideCluster> horizontalClusters) {
        List<GuideZone> zones = new ArrayList<>();
        if (candidateCenters == null || verticalClusters == null || verticalClusters.isEmpty()
            || horizontalClusters == null || horizontalClusters.isEmpty()) {
            return zones;
        }

        for (int vGroup = 0; vGroup < verticalClusters.size(); vGroup++) {
            GuideCluster vertical = verticalClusters.get(vGroup);
            if (vertical.indices == null || vertical.indices.isEmpty()) {
                continue;
            }

            double topY = Double.MAX_VALUE;
            double bottomY = Double.MIN_VALUE;
            for (Integer idx : vertical.indices) {
                org.opencv.core.Point p = candidateCenters.get(idx);
                topY = Math.min(topY, p.y);
                bottomY = Math.max(bottomY, p.y);
            }

            for (int hGroup = 0; hGroup < horizontalClusters.size(); hGroup++) {
                GuideCluster horizontal = horizontalClusters.get(hGroup);
                if (horizontal.indices == null || horizontal.indices.isEmpty()) {
                    continue;
                }

                double leftX = Double.MAX_VALUE;
                double rightX = Double.MIN_VALUE;
                for (Integer idx : horizontal.indices) {
                    org.opencv.core.Point p = candidateCenters.get(idx);
                    leftX = Math.min(leftX, p.x);
                    rightX = Math.max(rightX, p.x);
                }

                GuideZone zone = new GuideZone();
                zone.zoneIndex = zones.size();
                zone.verticalGroup = vGroup;
                zone.horizontalGroup = hGroup;
                zone.leftX = leftX;
                zone.rightX = rightX;
                zone.topY = topY;
                zone.bottomY = bottomY;
                zones.add(zone);
            }
        }

        return zones;
    }

    private List<SectionOverlay> buildSectionOverlays(List<org.opencv.core.Point> candidateCenters,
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

        java.util.Map<Integer, List<GuideCluster>> rowAssignments = assignVerticalClustersToHorizontalRows(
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

            overlays.add(new SectionOverlay(
                sectionIndex,
                sectionVerticalClusters,
                sectionHorizontalClusters,
                left,
                right,
                top,
                bottom
            ));
            sectionIndex++;
        }

        return overlays;
    }

    private List<SheetLayout.SectionGroup> buildWarpedAnswerGroups(List<org.opencv.core.Point> sourceCandidateCenters,
                                                                   CandidateGuideGrouping guideGrouping,
                                                                   List<org.opencv.core.Point> corners) {
        List<SheetLayout.SectionGroup> groups = new ArrayList<>();
        if (sourceCandidateCenters == null || sourceCandidateCenters.isEmpty()
            || guideGrouping == null
            || guideGrouping.verticalClusters == null || guideGrouping.verticalClusters.isEmpty()
            || guideGrouping.horizontalClusters == null || guideGrouping.horizontalClusters.isEmpty()
            || corners == null || corners.size() != 4) {
            return groups;
        }

        List<GuideCluster> sortedVerticalClusters = new ArrayList<>(guideGrouping.verticalClusters);
        java.util.Map<GuideCluster, Integer> verticalOriginalIds = buildOriginalClusterIdMap(guideGrouping.verticalClusters);
        sortedVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanYForClusterCached(cluster, sourceCandidateCenters)));

        List<GuideCluster> sortedHorizontalClusters = new ArrayList<>(guideGrouping.horizontalClusters);
        java.util.Map<GuideCluster, Integer> horizontalOriginalIds = buildOriginalClusterIdMap(guideGrouping.horizontalClusters);
        sortedHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanYForClusterCached(cluster, sourceCandidateCenters)));
        if (sortedHorizontalClusters.isEmpty()) {
            return groups;
        }

        List<List<GuideCluster>> horizontalRows = groupHorizontalClustersByY(sortedHorizontalClusters, sourceCandidateCenters);
        if (horizontalRows.isEmpty()) {
            return groups;
        }
        logHorizontalRowTrace(horizontalRows, horizontalOriginalIds, sourceCandidateCenters);

        java.util.Map<Integer, List<GuideCluster>> rowAssignments = assignVerticalClustersToHorizontalRows(
            sortedVerticalClusters,
            horizontalRows,
            sourceCandidateCenters
        );
        logRowAssignmentTrace(rowAssignments, verticalOriginalIds);

        List<List<SheetLayout.GroupPoint>> provisionalVerticalGroups = new ArrayList<>();
        List<List<SheetLayout.GroupPoint>> provisionalHorizontalGroups = new ArrayList<>();
        List<Boolean> provisionalAllHorizontalTwo = new ArrayList<>();
        List<Boolean> provisionalHasExact12Vertical = new ArrayList<>();
        List<Double> provisionalMeanY = new ArrayList<>();

        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            List<GuideCluster> sectionVerticalClusters = rowAssignments.get(rowIndex);
            if (sectionVerticalClusters == null || sectionVerticalClusters.isEmpty()) {
                continue;
            }

            sectionVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanYForClusterCached(cluster, sourceCandidateCenters)));

            List<SheetLayout.GroupPoint> horizontalGroups = new ArrayList<>();
            List<GuideCluster> sectionHorizontalClusters = new ArrayList<>(horizontalRows.get(rowIndex));
            sectionHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanXForClusterCached(cluster, sourceCandidateCenters)));
            for (int hIndex = 0; hIndex < sectionHorizontalClusters.size(); hIndex++) {
                GuideCluster horizontalCluster = sectionHorizontalClusters.get(hIndex);
                List<org.opencv.core.Point> sourceHorizontalPoints = indicesToPointsCached(sourceCandidateCenters, horizontalCluster.indices);
                List<org.opencv.core.Point> warpedHorizontal = mapCandidateCentersToWarpedCached(
                    sourceHorizontalPoints,
                    corners,
                    normalizedWidth,
                    normalizedHeight
                );
                if (!warpedHorizontal.isEmpty()) {
                    int originalHorizontalId = horizontalOriginalIds.getOrDefault(horizontalCluster, hIndex + 1);
                    horizontalGroups.add(new SheetLayout.GroupPoint(originalHorizontalId, warpedHorizontal));
                }
            }

            List<SheetLayout.GroupPoint> verticalGroups = new ArrayList<>();
            for (int vIndex = 0; vIndex < sectionVerticalClusters.size(); vIndex++) {
                GuideCluster verticalCluster = sectionVerticalClusters.get(vIndex);
                List<org.opencv.core.Point> sourceVerticalPoints = indicesToPointsCached(sourceCandidateCenters, verticalCluster.indices);
                if (sourceVerticalPoints.size() < 2) {
                    continue;
                }
                List<org.opencv.core.Point> warpedVertical = mapCandidateCentersToWarpedCached(
                    sourceVerticalPoints,
                    corners,
                    normalizedWidth,
                    normalizedHeight
                );
                if (warpedVertical.size() >= 2) {
                    int originalVerticalId = verticalOriginalIds.getOrDefault(verticalCluster, vIndex + 1);
                    verticalGroups.add(new SheetLayout.GroupPoint(originalVerticalId, warpedVertical));
                }
            }

            if (!verticalGroups.isEmpty() && !horizontalGroups.isEmpty()) {
                boolean allHorizontalGroupsHaveTwoCandidates = true;
                boolean hasExact12VerticalRows = false;
                for (SheetLayout.GroupPoint horizontalGroup : horizontalGroups) {
                    if (horizontalGroup == null || horizontalGroup.getPoints().size() != 2) {
                        allHorizontalGroupsHaveTwoCandidates = false;
                        break;
                    }
                }
                for (SheetLayout.GroupPoint verticalGroup : verticalGroups) {
                    if (verticalGroup == null || verticalGroup.getPoints() == null) {
                        continue;
                    }
                    List<Integer> uniqueRows = toRoundedUniqueAxis(verticalGroup.getPoints(), false);
                    if (uniqueRows.size() == 12) {
                        hasExact12VerticalRows = true;
                        break;
                    }
                }

                provisionalVerticalGroups.add(verticalGroups);
                provisionalHorizontalGroups.add(horizontalGroups);
                provisionalAllHorizontalTwo.add(allHorizontalGroupsHaveTwoCandidates);
                provisionalHasExact12Vertical.add(hasExact12VerticalRows);
                provisionalMeanY.add(meanY(flattenGroupPoints(verticalGroups)));
            }
        }

        logProvisionalSectionTrace(provisionalVerticalGroups, provisionalHorizontalGroups, provisionalMeanY);
        mergeHRangeSections(
            provisionalVerticalGroups,
            provisionalHorizontalGroups,
            provisionalAllHorizontalTwo,
            provisionalHasExact12Vertical,
            provisionalMeanY
        );
        logProvisionalSectionTrace(provisionalVerticalGroups, provisionalHorizontalGroups, provisionalMeanY);

        int shortAnswerIndex = -1;
        double shortAnswerY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            if (!provisionalHasExact12Vertical.get(i)) {
                continue;
            }
            double y = provisionalMeanY.get(i);
            if (shortAnswerIndex < 0 || y > shortAnswerY) {
                shortAnswerIndex = i;
                shortAnswerY = y;
            }
        }

        List<SheetLayout.SectionGroupType> provisionalTypes = new ArrayList<>();
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            List<SheetLayout.GroupPoint> horizontalGroups = provisionalHorizontalGroups.get(i);
            SheetLayout.SectionGroupType sectionType;
            if (isSection3HorizontalRange(horizontalGroups) || i == shortAnswerIndex) {
                // H9..H14 and the lowest 12-row candidate section are treated as short-answer.
                sectionType = SheetLayout.SectionGroupType.SHORT_ANSWER;
            } else if (provisionalAllHorizontalTwo.get(i)) {
                sectionType = SheetLayout.SectionGroupType.TRUE_FALSE;
            } else {
                sectionType = SheetLayout.SectionGroupType.MULTIPLE_ANSWER;
            }
            provisionalTypes.add(sectionType);
        }

        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            order.add(i);
        }
        order.sort((left, right) -> {
            int byType = Integer.compare(sectionTypePriority(provisionalTypes.get(left)), sectionTypePriority(provisionalTypes.get(right)));
            if (byType != 0) {
                return byType;
            }
            return Double.compare(provisionalMeanY.get(left), provisionalMeanY.get(right));
        });

        for (Integer idx : order) {
            groups.add(new SheetLayout.SectionGroup(
                provisionalTypes.get(idx),
                provisionalVerticalGroups.get(idx),
                provisionalHorizontalGroups.get(idx)
            ));
        }

        return groups;
    }

    private void logHorizontalRowTrace(List<List<GuideCluster>> horizontalRows,
                                       java.util.Map<GuideCluster, Integer> horizontalOriginalIds,
                                       List<org.opencv.core.Point> sourceCandidateCenters) {
        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            List<GuideCluster> row = horizontalRows.get(rowIndex);
            List<Integer> ids = toOriginalClusterIds(row, horizontalOriginalIds);
            LOGGER.info("SECTION_GROUP_ROW row=" + rowIndex
                + " meanY=" + formatMetric(meanY(flattenClustersToPoints(row, sourceCandidateCenters)), 1)
                + " horizontalIds=" + ids);
        }
    }

    private void logRowAssignmentTrace(java.util.Map<Integer, List<GuideCluster>> rowAssignments,
                                       java.util.Map<GuideCluster, Integer> verticalOriginalIds) {
        for (java.util.Map.Entry<Integer, List<GuideCluster>> entry : rowAssignments.entrySet()) {
            List<Integer> ids = toOriginalClusterIds(entry.getValue(), verticalOriginalIds);
            LOGGER.info("SECTION_GROUP_ASSIGN row=" + entry.getKey() + " verticalIds=" + ids);
        }
    }

    private void logProvisionalSectionTrace(List<List<SheetLayout.GroupPoint>> provisionalVerticalGroups,
                                            List<List<SheetLayout.GroupPoint>> provisionalHorizontalGroups,
                                            List<Double> provisionalMeanY) {
        for (int i = 0; i < provisionalHorizontalGroups.size(); i++) {
            List<Integer> hIds = toGroupPointIds(provisionalHorizontalGroups.get(i));
            List<Integer> vIds = toGroupPointIds(provisionalVerticalGroups.get(i));
            LOGGER.info("SECTION_GROUP_PROVISIONAL idx=" + i
                + " meanY=" + formatMetric(i < provisionalMeanY.size() ? provisionalMeanY.get(i) : 0.0, 1)
                + " verticalIds=" + vIds
                + " horizontalIds=" + hIds
                + " hasH9toH14=" + isSection3HorizontalRange(provisionalHorizontalGroups.get(i)));
        }
    }

    private void mergeHRangeSections(List<List<SheetLayout.GroupPoint>> provisionalVerticalGroups,
                                     List<List<SheetLayout.GroupPoint>> provisionalHorizontalGroups,
                                     List<Boolean> provisionalAllHorizontalTwo,
                                     List<Boolean> provisionalHasExact12Vertical,
                                     List<Double> provisionalMeanY) {
        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < provisionalHorizontalGroups.size(); i++) {
            if (hasHorizontalIdInRange(provisionalHorizontalGroups.get(i), SECTION3_H_RANGE_START, SECTION3_H_RANGE_END)) {
                candidates.add(i);
            }
        }
        if (candidates.size() <= 1) {
            return;
        }

        LOGGER.info("SECTION_GROUP_MERGE trigger=H9toH14 sourceIndexes=" + candidates);

        List<SheetLayout.GroupPoint> mergedVertical = mergeGroupPointListsById(candidates, provisionalVerticalGroups);
        List<SheetLayout.GroupPoint> mergedHorizontal = mergeGroupPointListsById(candidates, provisionalHorizontalGroups);
        boolean mergedAllTwo = allHorizontalGroupsHaveTwoCandidates(mergedHorizontal);
        boolean mergedHasExact12 = hasExact12VerticalRows(mergedVertical);
        double mergedY = meanY(flattenGroupPoints(mergedVertical));

        for (int i = candidates.size() - 1; i >= 0; i--) {
            int idx = candidates.get(i);
            provisionalVerticalGroups.remove(idx);
            provisionalHorizontalGroups.remove(idx);
            provisionalAllHorizontalTwo.remove(idx);
            provisionalHasExact12Vertical.remove(idx);
            provisionalMeanY.remove(idx);
        }

        int insertAt = candidates.get(0);
        provisionalVerticalGroups.add(insertAt, mergedVertical);
        provisionalHorizontalGroups.add(insertAt, mergedHorizontal);
        provisionalAllHorizontalTwo.add(insertAt, mergedAllTwo);
        provisionalHasExact12Vertical.add(insertAt, mergedHasExact12);
        provisionalMeanY.add(insertAt, mergedY);

        LOGGER.info("SECTION_GROUP_MERGE_RESULT insertAt=" + insertAt
            + " verticalIds=" + toGroupPointIds(mergedVertical)
            + " horizontalIds=" + toGroupPointIds(mergedHorizontal)
            + " meanY=" + formatMetric(mergedY, 1));
    }

    private boolean isSection3HorizontalRange(List<SheetLayout.GroupPoint> groups) {
        if (groups == null || groups.isEmpty()) {
            return false;
        }
        java.util.Set<Integer> inRange = new java.util.HashSet<>();
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null) {
                continue;
            }
            if (group.getGroupId() >= SECTION3_H_RANGE_START && group.getGroupId() <= SECTION3_H_RANGE_END) {
                inRange.add(group.getGroupId());
            }
        }
        return inRange.contains(SECTION3_H_RANGE_START)
            && inRange.contains(SECTION3_H_RANGE_END)
            && inRange.size() >= 4;
    }

    private boolean hasHorizontalIdInRange(List<SheetLayout.GroupPoint> groups, int startInclusive, int endInclusive) {
        if (groups == null) {
            return false;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null) {
                continue;
            }
            int id = group.getGroupId();
            if (id >= startInclusive && id <= endInclusive) {
                return true;
            }
        }
        return false;
    }

    private boolean allHorizontalGroupsHaveTwoCandidates(List<SheetLayout.GroupPoint> groups) {
        if (groups == null || groups.isEmpty()) {
            return false;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null || group.getPoints() == null || group.getPoints().size() != 2) {
                return false;
            }
        }
        return true;
    }

    private boolean hasExact12VerticalRows(List<SheetLayout.GroupPoint> verticalGroups) {
        if (verticalGroups == null) {
            return false;
        }
        for (SheetLayout.GroupPoint verticalGroup : verticalGroups) {
            if (verticalGroup == null || verticalGroup.getPoints() == null) {
                continue;
            }
            if (toRoundedUniqueAxis(verticalGroup.getPoints(), false).size() == 12) {
                return true;
            }
        }
        return false;
    }

    private List<SheetLayout.GroupPoint> mergeGroupPointListsById(List<Integer> indexes,
                                                                   List<List<SheetLayout.GroupPoint>> source) {
        java.util.Map<Integer, List<org.opencv.core.Point>> mergedById = new java.util.LinkedHashMap<>();
        for (Integer idx : indexes) {
            if (idx == null || idx < 0 || idx >= source.size()) {
                continue;
            }
            List<SheetLayout.GroupPoint> groups = source.get(idx);
            if (groups == null) {
                continue;
            }
            for (SheetLayout.GroupPoint group : groups) {
                if (group == null) {
                    continue;
                }
                mergedById.computeIfAbsent(group.getGroupId(), k -> new ArrayList<>()).addAll(group.getPoints());
            }
        }

        List<SheetLayout.GroupPoint> merged = new ArrayList<>();
        for (java.util.Map.Entry<Integer, List<org.opencv.core.Point>> entry : mergedById.entrySet()) {
            merged.add(new SheetLayout.GroupPoint(entry.getKey(), entry.getValue()));
        }
        return merged;
    }

    private List<Integer> toOriginalClusterIds(List<GuideCluster> clusters,
                                               java.util.Map<GuideCluster, Integer> originalIds) {
        List<Integer> ids = new ArrayList<>();
        if (clusters == null || originalIds == null) {
            return ids;
        }
        for (GuideCluster cluster : clusters) {
            if (cluster == null) {
                continue;
            }
            Integer id = originalIds.get(cluster);
            if (id != null) {
                ids.add(id);
            }
        }
        ids.sort(Integer::compareTo);
        return ids;
    }

    private List<Integer> toGroupPointIds(List<SheetLayout.GroupPoint> groups) {
        List<Integer> ids = new ArrayList<>();
        if (groups == null) {
            return ids;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null) {
                continue;
            }
            ids.add(group.getGroupId());
        }
        ids.sort(Integer::compareTo);
        return ids;
    }

    private List<org.opencv.core.Point> flattenClustersToPoints(List<GuideCluster> clusters,
                                                                 List<org.opencv.core.Point> candidateCenters) {
        List<org.opencv.core.Point> points = new ArrayList<>();
        if (clusters == null) {
            return points;
        }
        for (GuideCluster cluster : clusters) {
            points.addAll(indicesToPoints(candidateCenters, cluster.indices));
        }
        return points;
    }

    private int sectionTypePriority(SheetLayout.SectionGroupType type) {
        if (type == SheetLayout.SectionGroupType.MULTIPLE_ANSWER) {
            return 0;
        }
        if (type == SheetLayout.SectionGroupType.TRUE_FALSE) {
            return 1;
        }
        if (type == SheetLayout.SectionGroupType.SHORT_ANSWER) {
            return 2;
        }
        return 99;
    }

    private List<Integer> toRoundedUniqueAxis(List<org.opencv.core.Point> points, boolean useX) {
        List<Double> values = new ArrayList<>();
        if (points == null) {
            return new ArrayList<>();
        }
        for (org.opencv.core.Point p : points) {
            values.add(useX ? p.x : p.y);
        }
        values.sort(Double::compareTo);
        List<Integer> unique = new ArrayList<>();
        double last = Double.NEGATIVE_INFINITY;
        for (Double value : values) {
            if (unique.isEmpty() || Math.abs(value - last) > GUIDE_CLUSTER_TOLERANCE) {
                unique.add((int) Math.round(value));
                last = value;
            }
        }
        return unique;
    }

    private List<org.opencv.core.Point> flattenGroupPoints(List<SheetLayout.GroupPoint> groups) {
        List<org.opencv.core.Point> flattened = new ArrayList<>();
        if (groups == null) {
            return flattened;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null || group.getPoints() == null) {
                continue;
            }
            flattened.addAll(group.getPoints());
        }
        return flattened;
    }

    private java.util.Map<GuideCluster, Integer> buildOriginalClusterIdMap(List<GuideCluster> clusters) {
        java.util.Map<GuideCluster, Integer> ids = new java.util.IdentityHashMap<>();
        if (clusters == null) {
            return ids;
        }
        for (int i = 0; i < clusters.size(); i++) {
            GuideCluster cluster = clusters.get(i);
            if (cluster != null) {
                ids.put(cluster, i + 1);
            }
        }
        return ids;
    }

    private java.util.Map<Integer, List<GuideCluster>> assignVerticalClustersToHorizontalRows(List<GuideCluster> verticalClusters,
                                                                                                List<List<GuideCluster>> horizontalRows,
                                                                                                List<org.opencv.core.Point> candidateCenters) {
        java.util.Map<Integer, List<GuideCluster>> assignments = new java.util.LinkedHashMap<>();
        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            assignments.put(rowIndex, new ArrayList<>());
        }

        for (GuideCluster verticalCluster : verticalClusters) {
            List<org.opencv.core.Point> sourceVerticalPoints = indicesToPoints(candidateCenters, verticalCluster.indices);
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
                                                     List<org.opencv.core.Point> candidateCenters,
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

    private List<Integer> extractUniqueAxisCenters(List<org.opencv.core.Point> candidateCenters,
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
                org.opencv.core.Point p = candidateCenters.get(idx);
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

    private int findClosestHorizontalRowBelowStrict(List<List<GuideCluster>> horizontalRows,
                                                    List<org.opencv.core.Point> candidateCenters,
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

    private List<List<GuideCluster>> groupHorizontalClustersByY(List<GuideCluster> horizontalClusters,
                                                                List<org.opencv.core.Point> candidateCenters) {
        List<List<GuideCluster>> rows = new ArrayList<>();
        if (horizontalClusters == null || horizontalClusters.isEmpty()) {
            return rows;
        }

        List<GuideCluster> current = new ArrayList<>();
        GuideCluster first = horizontalClusters.get(0);
        current.add(first);
        double currentY = meanYForClusterCached(first, candidateCenters);

        for (int i = 1; i < horizontalClusters.size(); i++) {
            GuideCluster cluster = horizontalClusters.get(i);
            double y = meanYForClusterCached(cluster, candidateCenters);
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
                                                                      List<org.opencv.core.Point> candidateCenters) {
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
                                                       List<org.opencv.core.Point> candidateCenters) {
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

    private List<Double> extractHorizontalRowClusterXs(List<GuideCluster> row,
                                                        List<org.opencv.core.Point> candidateCenters) {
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

    private boolean hasNeighborWithinTolerance(double value,
                                               List<Double> points,
                                               double tolerance) {
        for (Double point : points) {
            if (point != null && Math.abs(point - value) <= tolerance) {
                return true;
            }
        }
        return false;
    }

    private double meanYForHorizontalRow(List<GuideCluster> row,
                                         List<org.opencv.core.Point> candidateCenters) {
        double sum = 0.0;
        int count = 0;
        for (GuideCluster cluster : row) {
            sum += meanYForClusterCached(cluster, candidateCenters);
            count++;
        }
        return count == 0 ? 0.0 : (sum / count);
    }

    private List<org.opencv.core.Point> indicesToPoints(List<org.opencv.core.Point> allPoints, List<Integer> indices) {
        List<org.opencv.core.Point> points = new ArrayList<>();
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

    private double meanY(List<org.opencv.core.Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (org.opencv.core.Point p : points) {
            sum += p.y;
        }
        return sum / points.size();
    }

    private double meanX(List<org.opencv.core.Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (org.opencv.core.Point p : points) {
            sum += p.x;
        }
        return sum / points.size();
    }

    private double maxY(List<org.opencv.core.Point> points) {
        double max = Double.NEGATIVE_INFINITY;
        for (org.opencv.core.Point p : points) {
            max = Math.max(max, p.y);
        }
        return max;
    }


    private static class GuideZone {
        int zoneIndex;
        int verticalGroup;
        int horizontalGroup;
        double leftX;
        double rightX;
        double topY;
        double bottomY;
    }

    private List<org.opencv.core.Point> mapCandidateCentersToWarped(List<org.opencv.core.Point> sourcePoints,
                                                                     List<org.opencv.core.Point> corners,
                                                                     int outputWidth,
                                                                     int outputHeight) {
        List<org.opencv.core.Point> warpedPoints = new ArrayList<>();
        if (sourcePoints == null || sourcePoints.isEmpty() || corners == null || corners.size() != 4) {
            return warpedPoints;
        }

        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            corners.get(0),
            corners.get(1),
            corners.get(2),
            corners.get(3)
        );
        org.opencv.core.MatOfPoint2f dstPts = new org.opencv.core.MatOfPoint2f(
            new org.opencv.core.Point(0, 0),
            new org.opencv.core.Point(outputWidth - 1, 0),
            new org.opencv.core.Point(outputWidth - 1, outputHeight - 1),
            new org.opencv.core.Point(0, outputHeight - 1)
        );

        Mat transform = new Mat();
        org.opencv.core.MatOfPoint2f srcCandidate = new org.opencv.core.MatOfPoint2f();
        org.opencv.core.MatOfPoint2f warpedCandidate = new org.opencv.core.MatOfPoint2f();
        try {
            transform = org.opencv.imgproc.Imgproc.getPerspectiveTransform(srcPts, dstPts);
            srcCandidate.fromList(sourcePoints);
            org.opencv.core.Core.perspectiveTransform(srcCandidate, warpedCandidate, transform);
            warpedPoints.addAll(warpedCandidate.toList());
        } catch (Exception e) {
            LOGGER.log(Level.WARNING, "Failed to map candidate centers to warped space", e);
        } finally {
            transform.release();
            srcPts.release();
            dstPts.release();
            srcCandidate.release();
            warpedCandidate.release();
        }

        return warpedPoints;
    }

    private void releaseMat(Mat mat, String name) {
        if (mat != null) {
            mat.release();
            LOGGER.fine("Released Mat - " + name);
        }
    }
}
