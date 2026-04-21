package edu.laman.omr.example;

import edu.laman.omr.SheetScanner;
import edu.laman.omr.ResultExporter;
import edu.laman.omr.AnswerInterpreter;
import edu.laman.omr.OMRLogging;
import edu.laman.omr.model.ScanResult;
import java.util.List;
import java.util.Map;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Example usage of the OMR Reader API.
 * 
 * This demonstrates common tasks like:
 * - Scanning a single sheet
 * - Scanning a folder of sheets
 * - Customizing thresholds
 * - Exporting results with scoring
 */
public class QuickStartExample {
    private static final Logger LOGGER = OMRLogging.getLogger(QuickStartExample.class);

    public static void main(String[] args) throws Exception {
        // Example 1: Simple single scan
        exampleSimpleScan();
        
        // Example 2: Batch scanning with folder
        // exampleBatchScan();
        
        // Example 3: Custom threshold tuning
        // exampleThresholdTuning();
        
        // Example 4: Scoring with answer key
        // exampleScoring();
    }

    /**
     * Example 1: Scan a single sheet image
     */
    private static void exampleSimpleScan() {
        LOGGER.info("=== Example 1: Simple Single Scan ===");
        
        try {
            // Create scanner
            SheetScanner scanner = new SheetScanner();
            
            // Optional: Enable debug output
            // scanner.setSaveDebugImages(true);
            // scanner.setDebugOutputPath("./debug");
            
            // Scan the image
            String imagePath = "input/sample_sheet.png";
            LOGGER.info("Scanning: " + imagePath);
            ScanResult result = scanner.scan(imagePath);
            
            // Check if successful
            if (result.isSuccessful()) {
                // Print results
                LOGGER.info("Scan successful");
                LOGGER.info(result.toString());
                
                // Export to CSV
                ResultExporter exporter = new ResultExporter();
                exporter.exportSingleResultCsv(result, "output/result.csv");
                exporter.printToConsole(result);
                
            } else {
                LOGGER.warning("Scan failed: " + result.getErrorMessage());
            }
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Example simple scan failed", e);
        }
    }

    /**
     * Example 2: Scan all images in a folder
     */
    private static void exampleBatchScan() {
        LOGGER.info("=== Example 2: Batch Folder Scan ===");
        
        try {
            SheetScanner scanner = new SheetScanner();
            
            // Scan folder
            String folderPath = "input/";
            LOGGER.info("Scanning folder: " + folderPath);
            List<ScanResult> results = scanner.scanFolder(folderPath);
            
            // Process results
            LOGGER.info("Scanned " + results.size() + " sheets");
            
            // Export all results
            ResultExporter exporter = new ResultExporter();
            exporter.exportToCsv(results, "output/all_results.csv");
            
            // Print summary
            for (ScanResult result : results) {
                if (result.isSuccessful()) {
                    LOGGER.info("SUCCESS " + result.getFileName());
                } else {
                    LOGGER.warning("FAILED " + result.getFileName() + ": " + result.getErrorMessage());
                }
            }
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Example batch scan failed", e);
        }
    }

    /**
     * Example 3: Customize and tune thresholds
     */
    private static void exampleThresholdTuning() {
        LOGGER.info("=== Example 3: Threshold Tuning ===");
        
        try {
            SheetScanner scanner = new SheetScanner();
            
            // Default thresholds
            LOGGER.info("Default settings:");
            AnswerInterpreter interpreter = scanner.getAnswerInterpreter();
            LOGGER.info("  Absolute threshold: " + interpreter.getAbsoluteThreshold());
            LOGGER.info("  Margin threshold: " + interpreter.getMarginThreshold());
            
            // Adjust for your specific needs
            LOGGER.info("Adjusting thresholds...");
            scanner.setThresholds(0.15, 0.08);  // Lower threshold for lighter marks
            
            LOGGER.info("New settings:");
            LOGGER.info("  Absolute threshold: " + interpreter.getAbsoluteThreshold());
            LOGGER.info("  Margin threshold: " + interpreter.getMarginThreshold());
            
            // Scan with new settings
            ScanResult result = scanner.scan("input/sample_sheet.png");
            if (result.isSuccessful()) {
                LOGGER.info("Scan with new thresholds successful");
            }
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Example threshold tuning failed", e);
        }
    }

    /**
     * Example 4: Scoring with answer key
     */
    private static void exampleScoring() {
        LOGGER.info("=== Example 4: Scoring with Answer Key ===");
        
        try {
            SheetScanner scanner = new SheetScanner();
            ResultExporter exporter = new ResultExporter();
            
            // Scan sheets
            String folderPath = "input/";
            List<ScanResult> results = scanner.scanFolder(folderPath);
            
            // Create or load answer key
            Map<Integer, String> answerKey = createSampleAnswerKey();
            
            LOGGER.info("Answer key (first 10):");
            StringBuilder answerKeyPreview = new StringBuilder();
            for (int i = 1; i <= 10; i++) {
                answerKeyPreview.append(i).append("=").append(answerKey.get(i)).append(" ");
            }
            LOGGER.info(answerKeyPreview.toString() + "...");
            
            // Export with scoring
            exporter.exportToCsvWithScoring(results, answerKey, "output/results_with_scores.csv");
            
            LOGGER.info("Results exported with scores");
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Example scoring failed", e);
        }
    }

    /**
     * Create a sample answer key for testing
     */
    private static Map<Integer, String> createSampleAnswerKey() {
        Map<Integer, String> key = new java.util.HashMap<>();
        String[] pattern = {"A", "C", "B", "D", "A"};  // Sample pattern
        for (int i = 1; i <= 50; i++) {
            key.put(i, pattern[(i - 1) % pattern.length]);
        }
        return key;
    }

    /**
     * Advanced: Custom usage with API
     */
    private static void exampleAdvancedUsage() {
        LOGGER.info("=== Advanced Usage ===");
        
        try {
            // Create components individually
            SheetScanner scanner = new SheetScanner();
            ResultExporter exporter = new ResultExporter();
            
            // Configure
            scanner.setSaveDebugImages(true);
            scanner.setDebugOutputPath("./debug_output");
            scanner.setNormalizedSize(2000, 1400);
            scanner.setThresholds(0.18, 0.05);
            
            // Process
            ScanResult result = scanner.scan("input/sheet.png");
            
            // Analyze and export
            if (result.isSuccessful()) {
                exporter.printDebugScores(result);
                exporter.printToConsole(result);
                
                // Access raw scores for further analysis
                Map<Integer, Map<String, Double>> scores =
                    result.getScores();
                
                // Print detailed scores for question 1
                if (scores.containsKey(1)) {
                    LOGGER.info("Detailed scores for Q1:");
                    Map<String, Double> q1Scores = scores.get(1);
                    for (String choice : new String[]{"A", "B", "C", "D"}) {
                        double score = q1Scores.getOrDefault(choice, 0.0);
                        LOGGER.info("  " + choice + ": " + String.format("%.4f", score));
                    }
                }
            }
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Example advanced usage failed", e);
        }
    }
}

