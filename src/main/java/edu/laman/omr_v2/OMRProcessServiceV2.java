package edu.laman.omr_v2;

import edu.laman.omr.model.ScanResult;
import nu.pattern.OpenCV;

import java.io.File;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * v2 facade similar to {@code edu.laman.omr.OMRProcessService}.
 */
public class OMRProcessServiceV2 {
    static {
        OpenCV.loadLocally();
    }

    private Map<String, String> expectedAnswersByLabel = new HashMap<>();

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

    public ScanResult processSingleFile(String inputFilePath,
                                        boolean debugEnabled,
                                        String debugOutputDir,
                                        String resultOutputDir) {
        File inputFile = new File(inputFilePath);
        if (!inputFile.isFile()) {
            throw new IllegalArgumentException("Input file not found: " + inputFilePath);
        }

        ScanConfig config = ScanConfig.builder()
            .debugEnabled(debugEnabled)
            .savePreprocessStages(debugEnabled)
            .debugOutputPath(debugOutputDir)
            .finalResultOutputDirectory(resultOutputDir)
            .expectedAnswersByLabel(expectedAnswersByLabel)
            .build();

        SheetScannerV2 scanner = new SheetScannerV2(config);
        return scanner.scan(inputFile.getAbsolutePath());
    }

    public List<ScanResult> processBatchFiles(String inputDirectoryPath,
                                              boolean debugEnabled,
                                              String debugOutputDir,
                                              String resultOutputDir) throws Exception {
        File inputDirectory = new File(inputDirectoryPath);
        if (!inputDirectory.isDirectory()) {
            throw new IllegalArgumentException("Input directory not found: " + inputDirectoryPath);
        }

        ScanConfig config = ScanConfig.builder()
            .debugEnabled(debugEnabled)
            .savePreprocessStages(debugEnabled)
            .debugOutputPath(debugOutputDir)
            .finalResultOutputDirectory(resultOutputDir)
            .expectedAnswersByLabel(expectedAnswersByLabel)
            .build();

        SheetScannerV2 scanner = new SheetScannerV2(config);
        return scanner.scanFolder(inputDirectory.getAbsolutePath());
    }
}

