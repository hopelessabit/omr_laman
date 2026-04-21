package edu.laman;

import edu.laman.omr.ResultExporter;
import edu.laman.omr.model.ScanResult;
import edu.laman.omr_v2.OMRProcessServiceV2;

/**
 * Minimal entry point to exercise omr_v2 pipeline without changing existing Main.
 */
public class MainV2 {
    private static final String DEFAULT_ANSWER_KEY_PATH = "src/main/resources/ANSWER_16.04.2026.csv";

    public static void main(String[] args) {
        if (args.length == 0 || "--help".equals(args[0])) {
            System.out.println("Usage: java edu.laman.MainV2 <image_or_folder_path> [--debug]");
            return;
        }

        boolean debug = args.length > 1 && "--debug".equalsIgnoreCase(args[1]);
        String inputPath = args[0];

        try {
            OMRProcessServiceV2 service = new OMRProcessServiceV2();
            ResultExporter exporter = new ResultExporter();
            ResultExporter.AnswerKeyData answerKeyData = tryLoadAnswerKey(exporter, DEFAULT_ANSWER_KEY_PATH);
            if (answerKeyData != null) {
                service.setExpectedAnswersForOverlay(answerKeyData.getByLabel());
            }

            java.io.File input = new java.io.File(inputPath);
            if (input.isFile()) {
                ScanResult result = service.processSingleFile(inputPath, debug, "debug", "output");
                System.out.println(result);
            } else if (input.isDirectory()) {
                java.util.List<ScanResult> results = service.processBatchFiles(inputPath, debug, "debug", "output");
                System.out.println("Scanned files=" + results.size());
            } else {
                System.out.println("Path not found: " + inputPath);
            }
        } catch (Exception e) {
            System.out.println("FATAL: " + e.getMessage());
            e.printStackTrace();
        }
    }

    private static ResultExporter.AnswerKeyData tryLoadAnswerKey(ResultExporter exporter, String answerKeyPath) {
        java.io.File keyFile = new java.io.File(answerKeyPath);
        if (!keyFile.exists()) {
            System.out.println("[v2][COMPARE] Skip loading key: file not found at " + answerKeyPath);
            return null;
        }
        try {
            return exporter.loadAnswerKeyCsv(answerKeyPath);
        } catch (Exception e) {
            System.out.println("[v2][COMPARE] Failed to load answer key: " + e.getMessage());
            return null;
        }
    }
}

