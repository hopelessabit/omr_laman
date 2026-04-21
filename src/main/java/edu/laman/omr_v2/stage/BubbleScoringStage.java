package edu.laman.omr_v2.stage;

import edu.laman.omr.BubbleAnalyzer;
import edu.laman.omr.model.QuestionRegion;
import org.opencv.core.Mat;

import java.util.List;
import java.util.Map;

/**
 * Stage 7: compute fill scores for each bubble.
 */
public class BubbleScoringStage {
    private final BubbleAnalyzer analyzer;

    public BubbleScoringStage(BubbleAnalyzer analyzer) {
        this.analyzer = analyzer;
    }

    public Map<Integer, Map<String, Double>> run(Mat warpedBinary, List<QuestionRegion> questions) {
        return analyzer.analyzeAllQuestions(warpedBinary, questions);
    }
}

