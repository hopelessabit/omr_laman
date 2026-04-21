package edu.laman.omr;

import edu.laman.omr.model.ScanResult;
import nu.pattern.OpenCV;
import org.opencv.core.Size;

import java.io.File;
import java.io.IOException;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * High-level process facade for OMR scanning.
 *
 * Provides two simple entry points:
 * - single-file processing
 * - batch-folder processing
 */
public class OMRProcessService {
    private static final String SINGLE_DEFAULT_FILE_NAME = "result.csv";
    private static final String BATCH_DEFAULT_FILE_NAME = "results.csv";
    private Map<String, String> expectedAnswersByLabel = new HashMap<>();
    private int pointOverlayTextBlue = 255;
    private int pointOverlayTextGreen = 0;
    private int pointOverlayTextRed = 0;
    private boolean pointOverlayTextBold = true;
    private double pointOverlayTextThicknessScale = 2.5;

    static {
        OpenCV.loadLocally();
    }

    /**
     * Set expected answers used by scanner debug overlays (for example 09 compare image).
     */
    public void setExpectedAnswersForOverlay(Map<String, String> expectedByLabel) {
        this.expectedAnswersByLabel = new HashMap<>();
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
                this.expectedAnswersByLabel.put(key, value);
            }
        }
    }

    public void setPointOverlayTextColor(int blue, int green, int red) {
        if (!isValidColorChannel(blue) || !isValidColorChannel(green) || !isValidColorChannel(red)) {
            throw new IllegalArgumentException("Point overlay text color must be in [0..255]");
        }
        this.pointOverlayTextBlue = blue;
        this.pointOverlayTextGreen = green;
        this.pointOverlayTextRed = red;
    }

    public void setPointOverlayTextBold(boolean bold) {
        this.pointOverlayTextBold = bold;
    }

    public void setPointOverlayTextThicknessScale(double scale) {
        if (scale <= 0) {
            throw new IllegalArgumentException("Point overlay text thickness scale must be > 0");
        }
        this.pointOverlayTextThicknessScale = scale;
    }

    /**
     * Process one input image and export CSV.
     *
     * @param inputFilePath Path to one image file.
     * @param outputLocation Output directory or CSV path. If null/blank, save in input file folder.
     * @param debugEnabled Whether to generate debug artifacts.
     * @return ScanResult for the input file.
     */
    public ScanResult processSingleFile(String inputFilePath,
                                        String outputLocation,
                                        boolean debugEnabled) throws Exception {
        File inputFile = new File(inputFilePath);
        if (!inputFile.isFile()) {
            throw new IllegalArgumentException("Input file not found: " + inputFilePath);
        }

        SheetScanner scanner = buildConfiguredScanner(
            debugEnabled,
            resolveDebugOutputBase(inputFile.getParentFile(), outputLocation),
            resolveResultOutputBase(inputFile.getParentFile(), outputLocation)
        );
        ScanResult result = scanner.scan(inputFile.getAbsolutePath());

        String csvPath = resolveCsvOutputPath(outputLocation, inputFile.getParentFile(), SINGLE_DEFAULT_FILE_NAME);
        exportSingleResult(result, csvPath);
        return result;
    }

    /**
     * Process all supported image files in a directory and export CSV.
     *
     * @param inputDirectoryPath Path to input directory.
     * @param outputLocation Output directory or CSV path. If null/blank, save inside input directory.
     * @param debugEnabled Whether to generate debug artifacts.
     * @return List of ScanResult entries for scanned files.
     */
    public List<ScanResult> processBatchFiles(String inputDirectoryPath,
                                              String outputLocation,
                                              boolean debugEnabled) throws Exception {
        File inputDirectory = new File(inputDirectoryPath);
        if (!inputDirectory.isDirectory()) {
            throw new IllegalArgumentException("Input directory not found: " + inputDirectoryPath);
        }

        SheetScanner scanner = buildConfiguredScanner(
            debugEnabled,
            resolveDebugOutputBase(inputDirectory, outputLocation),
            resolveResultOutputBase(inputDirectory, outputLocation)
        );
        List<ScanResult> results = scanner.scanFolder(inputDirectory.getAbsolutePath());

        String csvPath = resolveCsvOutputPath(outputLocation, inputDirectory, BATCH_DEFAULT_FILE_NAME);
        ResultExporter exporter = new ResultExporter();
        exporter.exportToCsv(results, csvPath);
        return results;
    }

    private void exportSingleResult(ScanResult result, String outputCsvPath) throws IOException {
        ResultExporter exporter = new ResultExporter();
        exporter.exportSingleResultCsv(result, outputCsvPath);
    }

    private SheetScanner buildConfiguredScanner(boolean debugEnabled, File debugOutputDir, File resultOutputDir) {
        SheetScanner scanner = new SheetScanner();

        // Keep scanner profile aligned with the current main flow.
        scanner.setThresholds(0.35, 0.05);
        scanner.setPreprocessUseAdaptiveThreshold(false);
        scanner.setPreprocessUseGammaCorrection(true);
        scanner.setPreprocessClahe(2.0, new Size(8, 8));
        scanner.setPreprocessContrastAndBrightness(50.25, 1000.0);
        scanner.setPreprocessGamma(5);
        scanner.setPreprocessAdaptiveThreshold(2, 2);
        scanner.setPreprocessMorphKernel(7);
        scanner.setCompareOverlayCircleRadius(36);

        scanner.setPointOverlayTextScale(1.5);
        scanner.setPointOverlayTextColor(pointOverlayTextBlue, pointOverlayTextGreen, pointOverlayTextRed);
        scanner.setPointOverlayTextBold(pointOverlayTextBold);
        scanner.setPointOverlayTextThicknessScale(pointOverlayTextThicknessScale);

        scanner.setSaveDebugImages(debugEnabled);
        scanner.setSavePreprocessStages(debugEnabled);
        scanner.setDebugOutputPath(debugOutputDir.getAbsolutePath());
        scanner.setFinalResultOutputDirectory(resultOutputDir.getAbsolutePath());
        scanner.setExpectedAnswersForOverlay(expectedAnswersByLabel);

        return scanner;
    }

    private String resolveCsvOutputPath(String outputLocation, File defaultDirectory, String defaultFileName) {
        if (outputLocation == null || outputLocation.trim().isEmpty()) {
            return new File(defaultDirectory, defaultFileName).getAbsolutePath();
        }

        File output = new File(outputLocation.trim());
        if (looksLikeCsvFile(output)) {
            return output.getAbsolutePath();
        }

        return new File(output, defaultFileName).getAbsolutePath();
    }

    private File resolveDebugOutputBase(File inputBaseDirectory, String outputLocation) {
        File base;
        if (outputLocation == null || outputLocation.trim().isEmpty()) {
            base = inputBaseDirectory;
        } else {
            File out = new File(outputLocation.trim());
            base = looksLikeCsvFile(out) ? out.getParentFile() : out;
            if (base == null) {
                base = inputBaseDirectory;
            }
        }
        return new File(base, "debug");
    }

    private File resolveResultOutputBase(File inputBaseDirectory, String outputLocation) {
        if (outputLocation == null || outputLocation.trim().isEmpty()) {
            return inputBaseDirectory;
        }
        File out = new File(outputLocation.trim());
        File base = looksLikeCsvFile(out) ? out.getParentFile() : out;
        if (base == null) {
            return inputBaseDirectory;
        }
        return base;
    }

    private boolean looksLikeCsvFile(File path) {
        String name = path.getName().toLowerCase(java.util.Locale.ROOT);
        return name.endsWith(".csv");
    }

    private boolean isValidColorChannel(int value) {
        return value >= 0 && value <= 255;
    }
}

