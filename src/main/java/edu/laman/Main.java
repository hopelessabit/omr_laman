package edu.laman;

import edu.laman.omr.ResultExporter;
import edu.laman.omr.OMRProcessService;
import edu.laman.omr.model.ScanResult;

/**
 * Main entry point for the OMR Reader application.
 *
 * Usage:
 *   java Main <image_path>           - Scan a single image
 *   java Main <folder_path>          - Scan all images in a folder
 *   java Main --help                 - Show help
 */
public class Main {
    private static final String DEFAULT_ANSWER_KEY_PATH = "src/main/resources/ANSWER_16.04.2026.csv";
//    private static final String INPUT_PATH = "src/main/resources/batch_test_1/3.jpg";
//    private static final String INPUT_PATH = "src/main/resources/batch_test_1/5.jpg";
    private static final String INPUT_PATH = "src/main/resources/batch_test_1/11.jpg";
//    private static final String INPUT_PATH = "src/main/resources/batch_test_1/13.jpg";
//    private static final String INPUT_PATH = "src/main/resources/batch_test_1";
    public static void main(String[] args) {
        System.out.println("=== OMR Reader v1.0 ===");
        System.out.println("Optical Mark Recognition System for Answer Sheets\n");

        try {
            if (args.length == 0 || args[0].equals("--help")) {
                printHelp();
                return;
            }

            OMRProcessService processService = new OMRProcessService();
            ResultExporter exporter = new ResultExporter();
            ResultExporter.AnswerKeyData answerKeyData = tryLoadAnswerKey(exporter, DEFAULT_ANSWER_KEY_PATH);
            if (answerKeyData != null) {
                processService.setExpectedAnswersForOverlay(answerKeyData.getByLabel());
            }

//            String inputPath = args[0];
            java.io.File inputFile = new java.io.File(INPUT_PATH);

            if (inputFile.isFile()) {
                // Scan single image
                System.out.println("Scanning single image: " + INPUT_PATH + "\n");
                ScanResult result = processService.processSingleFile(INPUT_PATH, "output/result.csv", true);

                if (result.isSuccessful()) {
                    printResult(result);
                    compareAndPrintSingle(exporter, result, answerKeyData);
                } else {
                    System.out.println("ERROR: " + result.getErrorMessage());
                }

            } else if (inputFile.isDirectory()) {
                // Scan folder
                System.out.println("Scanning folder: " + INPUT_PATH + "\n");
                java.util.List<ScanResult> results = processService.processBatchFiles(INPUT_PATH, "output/results.csv", false);

                // Print results
                java.util.List<ScanResult> successfulResults = new java.util.ArrayList<>();
                for (ScanResult result : results) {
                    if (result.isSuccessful()) {
                        printResult(result);
                        successfulResults.add(result);
                    } else {
                        System.out.println("ERROR in " + result.getFileName() +
                                ": " + result.getErrorMessage());
                    }
                }

                compareAndPrintBatch(exporter, successfulResults, answerKeyData);

            } else {
                System.out.println("ERROR: Path not found: " + INPUT_PATH);
            }

        } catch (Exception e) {
            System.out.println("FATAL ERROR: " + e.getMessage());
            e.printStackTrace();
        }
    }


    private static void printResult(ScanResult result) {
        System.out.println("\n" + result.toString());
    }

    private static void printHelp() {
        System.out.println("Usage:");
        System.out.println("  java Main <image_path>      Scan a single sheet image");
        System.out.println("  java Main <folder_path>     Scan all images in a folder");
        System.out.println("\nExample:");
        System.out.println("  java Main sheet1.png");
        System.out.println("  java Main ./input");
        System.out.println("\nOutput:");
        System.out.println("  - Results are exported to: output/result.csv");
        System.out.println("  - Each row shows filename and answers Q1-Q50");
        System.out.println("\nNote:");
        System.out.println("  - Ensure OpenCV native library is available");
        System.out.println("  - Sheet must contain 4 black alignment markers");
        System.out.println("  - Supports mixed sections (for example, multiple-choice and true/false)");
        System.out.println("  - Preprocessing profile is configured in Main.buildConfiguredScanner()");
    }

    private static void compareAndPrintSingle(ResultExporter exporter,
                                              ScanResult result,
                                              ResultExporter.AnswerKeyData answerKeyData) {
        if (answerKeyData == null) {
            System.out.println("[COMPARE] Skip: answer key unavailable.");
            return;
        }

        try {
            ResultExporter.ComparisonResult comparison = exporter.compareWithAnswerKey(result, answerKeyData);
            printComparisonSummary(comparison);
        } catch (Exception e) {
            System.out.println("[COMPARE] Failed for " + result.getFileName() + ": " + e.getMessage());
        }
    }

    private static void compareAndPrintBatch(ResultExporter exporter,
                                             java.util.List<ScanResult> results,
                                             ResultExporter.AnswerKeyData answerKeyData) {
        if (answerKeyData == null) {
            System.out.println("[COMPARE] Skip: answer key unavailable.");
            return;
        }
        if (results == null || results.isEmpty()) {
            System.out.println("[COMPARE] No successful results to compare.");
            return;
        }

        try {
            java.util.List<ResultExporter.ComparisonResult> comparisons = new java.util.ArrayList<>();
            for (ScanResult result : results) {
                comparisons.add(exporter.compareWithAnswerKey(result, answerKeyData));
            }
            int totalCompared = 0;
            int totalCorrect = 0;
            int totalWrong = 0;
            int totalUnmapped = 0;
            int totalIgnoredMissingBoth = 0;

            for (ResultExporter.ComparisonResult comparison : comparisons) {
                printComparisonSummary(comparison);
                totalCompared += comparison.getComparedQuestions();
                totalCorrect += comparison.getCorrectAnswers();
                totalWrong += comparison.getWrongAnswers();
                totalUnmapped += comparison.getUnmappedQuestions();
                totalIgnoredMissingBoth += comparison.getIgnoredMissingBoth();
            }

            System.out.println("[COMPARE][BATCH] files=" + comparisons.size()
                    + ", compared=" + totalCompared
                    + ", correct=" + totalCorrect
                    + ", wrong=" + totalWrong
                    + ", unmapped=" + totalUnmapped
                    + ", ignoredMissingBoth=" + totalIgnoredMissingBoth);
        } catch (Exception e) {
            System.out.println("[COMPARE] Batch compare failed: " + e.getMessage());
        }
    }

    private static ResultExporter.AnswerKeyData tryLoadAnswerKey(ResultExporter exporter, String answerKeyPath) {
        java.io.File keyFile = new java.io.File(answerKeyPath);
        if (!keyFile.exists()) {
            System.out.println("[COMPARE] Skip loading key: file not found at " + answerKeyPath);
            return null;
        }
        try {
            return exporter.loadAnswerKeyCsv(answerKeyPath);
        } catch (Exception e) {
            System.out.println("[COMPARE] Failed to load answer key: " + e.getMessage());
            return null;
        }
    }

    private static void printComparisonSummary(ResultExporter.ComparisonResult comparison) {
        System.out.println("[COMPARE] file=" + comparison.getFileName()
                + ", score=" + (int) comparison.getScore()
                + ", compared=" + comparison.getComparedQuestions()
                + ", correct=" + comparison.getCorrectAnswers()
                + ", wrong=" + comparison.getWrongAnswers()
                + ", unmapped=" + comparison.getUnmappedQuestions()
                + ", ignoredMissingBoth=" + comparison.getIgnoredMissingBoth());

        int shown = 0;
        for (java.util.Map.Entry<String, String> mismatch : comparison.getMismatches().entrySet()) {
            if (shown >= 5) {
                System.out.println("[COMPARE] ... more mismatches omitted ...");
                break;
            }
            System.out.println("[COMPARE][MISMATCH] " + mismatch.getKey() + " -> " + mismatch.getValue());
            shown++;
        }
    }
}