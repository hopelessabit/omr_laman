package edu.laman.omr;

import edu.laman.omr.model.QuestionRegion;
import edu.laman.omr.model.Bubble;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.Rect;
import java.util.HashMap;
import java.util.Map;
import java.util.logging.Logger;

/**
 * Analyzes bubbles in a binary image and computes fill scores.
 * Higher fill score indicates darker (more marked) bubble.
 */
public class BubbleAnalyzer {
    private static final Logger LOGGER = OMRLogging.getLogger(BubbleAnalyzer.class);
    
    // Shrink the ROI inward to avoid border artifacts
    private static final int ROI_SHRINK = 3;

    /**
     * Analyze all bubbles in a question and return fill scores for each choice.
     * 
     * @param binaryImage Binary image (inverted, so filled areas are white/255)
     * @param question Question region with 4 bubbles
     * @return Map with keys "A", "B", "C", "D" and normalized fill scores 0.0-1.0
     */
    public Map<String, Double> analyzeQuestion(Mat binaryImage, QuestionRegion question) {
        LOGGER.fine("Analyze question START - q=" + question.getQuestionNumber());
        Map<String, Double> scores = new HashMap<>();
        
        for (Bubble bubble : question.getBubbles()) {
            double score = analyzeBubble(binaryImage, bubble);
            bubble.setFillScore(score);
            scores.put(bubble.getChoice(), score);
        }

        LOGGER.fine("Analyze question END - q=" + question.getQuestionNumber() + ", choices=" + scores.size());
        
        return scores;
    }

    /**
     * Analyze a single bubble and return its fill score.
     * Fill score = (count of white pixels) / (total pixels in ROI)
     * 
     * @param binaryImage Binary image
     * @param bubble Bubble to analyze
     * @return Normalized fill score (0.0 to 1.0)
     */
    private double analyzeBubble(Mat binaryImage, Bubble bubble) {
        Rect roi = bubble.getRoi();
        
        // Validate ROI bounds
        if (roi.x < 0 || roi.y < 0 || 
            roi.x + roi.width > binaryImage.cols() || 
            roi.y + roi.height > binaryImage.rows()) {
            LOGGER.fine("Analyze bubble skipped (out of bounds) - q=" + bubble.getQuestionNumber()
                + ", choice=" + bubble.getChoice());
            return 0.0;
        }
        
        // Extract ROI region
        Mat roiMat = binaryImage.submat(roi);
        
        // Optionally shrink ROI to avoid border artifacts
        Mat innerRoi = roiMat;
        if (ROI_SHRINK > 0) {
            Rect innerRect = new Rect(ROI_SHRINK, ROI_SHRINK, 
                                      roi.width - 2 * ROI_SHRINK, 
                                      roi.height - 2 * ROI_SHRINK);
            if (innerRect.width > 0 && innerRect.height > 0) {
                innerRoi = roiMat.submat(innerRect);
            }
        }
        
        // Count non-zero pixels (white pixels in binary image)
        int nonZeroCount = Core.countNonZero(innerRoi);
        double totalPixels = innerRoi.rows() * innerRoi.cols();
        
        // Calculate normalized score
        double score = nonZeroCount / totalPixels;

        LOGGER.fine("Analyze bubble score - q=" + bubble.getQuestionNumber()
            + ", choice=" + bubble.getChoice() + ", score=" + String.format("%.4f", score));
        
        if (ROI_SHRINK > 0) {
            innerRoi.release();
        }
        roiMat.release();
        
        return score;
    }

    /**
     * Analyze all questions in a batch.
     */
    public Map<Integer, Map<String, Double>> analyzeAllQuestions(Mat binaryImage, 
                                                                  java.util.List<QuestionRegion> questions) {
        LOGGER.info("Analyze all questions START - count=" + questions.size());
        Map<Integer, Map<String, Double>> allScores = new HashMap<>();
        
        for (QuestionRegion question : questions) {
            Map<String, Double> scores = analyzeQuestion(binaryImage, question);
            allScores.put(question.getQuestionNumber(), scores);
        }

        LOGGER.info("Analyze all questions END - analyzed=" + allScores.size());
        
        return allScores;
    }
}

