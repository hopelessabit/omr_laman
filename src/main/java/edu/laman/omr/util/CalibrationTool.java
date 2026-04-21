package edu.laman.omr.util;

import edu.laman.omr.*;
import edu.laman.omr.model.QuestionRegion;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;
import java.util.*;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Calibration utility for tuning OMR thresholds.
 * 
 * This tool helps measure fill scores from real scanned sheets
 * and determine optimal threshold values.
 */
public class CalibrationTool {
    private static final Logger LOGGER = OMRLogging.getLogger(CalibrationTool.class);

    /**
     * Analyze fill scores for a single sheet without making answer decisions.
     * Returns raw scores for all bubbles to help with calibration.
     */
    public static Map<Integer, Map<String, Double>> analyzeScores(String imagePath) {
        LOGGER.info("Calibration analyzeScores START - image=" + imagePath);
        try {
            SheetScanner scanner = new SheetScanner();
            
            // Load and process image
            Mat src = Imgcodecs.imread(imagePath);
            if (src.empty()) {
                throw new RuntimeException("Failed to load image");
            }
            
            // Process through full pipeline to get warped binary
            ImagePreprocessor preprocessor = new ImagePreprocessor();
            Mat binary = preprocessor.preprocess(src);
            
            MarkerDetector markerDetector = new MarkerDetector();
            List<org.opencv.core.Point> corners = markerDetector.detectMarkers(
                binary, src.cols(), src.rows()
            );
            
            PerspectiveCorrector perspectiveCorrector = new PerspectiveCorrector();
            Mat warped = perspectiveCorrector.warpPerspective(src, corners, 2000, 1400);
            
            Mat warpedBinary = preprocessor.preprocess(warped);
            
            // Get layout and analyze
            SheetLayout layout = scanner.getSheetLayout();
            List<QuestionRegion> questions = layout.buildLayout();
            
            BubbleAnalyzer analyzer = new BubbleAnalyzer();
            Map<Integer, Map<String, Double>> scores = analyzer.analyzeAllQuestions(
                warpedBinary, questions
            );
            
            // Cleanup
            src.release();
            binary.release();
            warped.release();
            warpedBinary.release();

            LOGGER.info("Calibration analyzeScores END - questions=" + scores.size());
            
            return scores;
            
        } catch (Exception e) {
            LOGGER.log(Level.SEVERE, "Calibration analyzeScores FAILED - image=" + imagePath, e);
            return new HashMap<>();
        }
    }

    /**
     * Print detailed score analysis for manual inspection.
     */
    public static void printScoreAnalysis(Map<Integer, Map<String, Double>> scores) {
        LOGGER.info("=== Fill Score Analysis ===");
        LOGGER.info("Question | A Score | B Score | C Score | D Score | Max  | Min");
        LOGGER.info("---------|---------|---------|---------|---------|------|-----");
        
        for (int q = 1; q <= 50; q++) {
            if (!scores.containsKey(q)) continue;
            
            Map<String, Double> qScores = scores.get(q);
            double aScore = qScores.getOrDefault("A", 0.0);
            double bScore = qScores.getOrDefault("B", 0.0);
            double cScore = qScores.getOrDefault("C", 0.0);
            double dScore = qScores.getOrDefault("D", 0.0);
            
            double max = Math.max(Math.max(aScore, bScore), Math.max(cScore, dScore));
            double min = Math.min(Math.min(aScore, bScore), Math.min(cScore, dScore));
            
            LOGGER.info(String.format("%3d      | %.3f   | %.3f   | %.3f   | %.3f   | %.3f | %.3f",
                q, aScore, bScore, cScore, dScore, max, min));
        }
    }

    /**
     * Calculate score statistics to help determine thresholds.
     */
    public static ScoreStatistics calculateStatistics(Map<Integer, Map<String, Double>> scores) {
        List<Double> allScores = new ArrayList<>();
        List<Double> maxScores = new ArrayList<>();
        List<Double> margins = new ArrayList<>();
        
        for (int q = 1; q <= 50; q++) {
            if (!scores.containsKey(q)) continue;
            
            Map<String, Double> qScores = scores.get(q);
            List<Double> values = new ArrayList<>();
            for (String choice : new String[]{"A", "B", "C", "D"}) {
                double score = qScores.getOrDefault(choice, 0.0);
                values.add(score);
                allScores.add(score);
            }
            
            // Sort to find max and second max
            Collections.sort(values, Collections.reverseOrder());
            maxScores.add(values.get(0));
            if (values.get(0) > 0) {
                margins.add(values.get(0) - values.get(1));
            }
        }
        
        return new ScoreStatistics(allScores, maxScores, margins);
    }

    /**
     * Suggest threshold values based on statistics.
     */
    public static void suggestThresholds(ScoreStatistics stats) {
        LOGGER.info("=== Suggested Thresholds ===");
        
        double blankThreshold = stats.getPercentile(stats.allScores, 30);
        double marginThreshold = stats.getPercentile(stats.margins, 20);
        
        LOGGER.info("All Scores Statistics:");
        LOGGER.info("  Count: " + stats.allScores.size());
        LOGGER.info("  Min: " + String.format("%.4f", stats.getMin(stats.allScores)));
        LOGGER.info("  Max: " + String.format("%.4f", stats.getMax(stats.allScores)));
        LOGGER.info("  Mean: " + String.format("%.4f", stats.getMean(stats.allScores)));
        LOGGER.info("  Median: " + String.format("%.4f", stats.getMedian(stats.allScores)));
        LOGGER.info("  30th percentile: " + String.format("%.4f", blankThreshold));
        
        LOGGER.info("Max Scores Statistics:");
        LOGGER.info("  Count: " + stats.maxScores.size());
        LOGGER.info("  Mean: " + String.format("%.4f", stats.getMean(stats.maxScores)));
        LOGGER.info("  Median: " + String.format("%.4f", stats.getMedian(stats.maxScores)));
        
        LOGGER.info("Margin Statistics (max - second max):");
        LOGGER.info("  Count: " + stats.margins.size());
        LOGGER.info("  Min: " + String.format("%.4f", stats.getMin(stats.margins)));
        LOGGER.info("  Max: " + String.format("%.4f", stats.getMax(stats.margins)));
        LOGGER.info("  Mean: " + String.format("%.4f", stats.getMean(stats.margins)));
        LOGGER.info("  Median: " + String.format("%.4f", stats.getMedian(stats.margins)));
        LOGGER.info("  20th percentile: " + String.format("%.4f", marginThreshold));
        
        LOGGER.info("=== Recommended Values ===");
        LOGGER.info("Absolute Threshold: " + String.format("%.3f", blankThreshold));
        LOGGER.info("Margin Threshold: " + String.format("%.3f", marginThreshold));
    }

    /**
     * Statistics holder class
     */
    public static class ScoreStatistics {
        public List<Double> allScores;
        public List<Double> maxScores;
        public List<Double> margins;

        public ScoreStatistics(List<Double> allScores, List<Double> maxScores, List<Double> margins) {
            this.allScores = allScores;
            this.maxScores = maxScores;
            this.margins = margins;
        }

        public double getMin(List<Double> values) {
            return values.isEmpty() ? 0 : Collections.min(values);
        }

        public double getMax(List<Double> values) {
            return values.isEmpty() ? 0 : Collections.max(values);
        }

        public double getMean(List<Double> values) {
            if (values.isEmpty()) return 0;
            return values.stream().mapToDouble(Double::doubleValue).average().orElse(0);
        }

        public double getMedian(List<Double> values) {
            if (values.isEmpty()) return 0;
            List<Double> sorted = new ArrayList<>(values);
            Collections.sort(sorted);
            int mid = sorted.size() / 2;
            if (sorted.size() % 2 == 0) {
                return (sorted.get(mid - 1) + sorted.get(mid)) / 2;
            } else {
                return sorted.get(mid);
            }
        }

        public double getPercentile(List<Double> values, int percentile) {
            if (values.isEmpty()) return 0;
            List<Double> sorted = new ArrayList<>(values);
            Collections.sort(sorted);
            int index = (int) Math.ceil((percentile / 100.0) * sorted.size()) - 1;
            index = Math.max(0, Math.min(index, sorted.size() - 1));
            return sorted.get(index);
        }
    }

    public static void main(String[] args) {
        if (args.length < 1) {
            LOGGER.info("Usage: java CalibrationTool <image_path>");
            LOGGER.info("Example: java CalibrationTool input/sample.png");
            LOGGER.info("This tool analyzes fill scores to help calibrate thresholds.");
            return;
        }

        String imagePath = args[0];
        LOGGER.info("Analyzing: " + imagePath);
        
        Map<Integer, Map<String, Double>> scores = analyzeScores(imagePath);
        
        if (scores.isEmpty()) {
            LOGGER.warning("Failed to analyze image");
            return;
        }
        
        printScoreAnalysis(scores);
        ScoreStatistics stats = calculateStatistics(scores);
        suggestThresholds(stats);
    }
}

