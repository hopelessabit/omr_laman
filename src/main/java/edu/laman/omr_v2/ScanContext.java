package edu.laman.omr_v2;

import edu.laman.omr.ImagePreprocessor;
import edu.laman.omr.model.QuestionRegion;
import org.opencv.core.Mat;

import java.util.List;
import java.util.Map;

/**
 * Per-image mutable state for one scan invocation.
 */
public final class ScanContext {
    public final String filePath;
    public final long startTimeMs;

    public Mat src;
    public Mat binary;
    public Mat warped;
    public Mat warpedBinary;

    public ImagePreprocessor.PreprocessStages sourceStages;

    public List<org.opencv.core.Point> corners;
    public List<QuestionRegion> questions;
    public Map<Integer, Map<String, Double>> scores;
    public Map<Integer, String> answers;
    public Map<Integer, String> diagnostics;

    public ScanContext(String filePath) {
        this.filePath = filePath;
        this.startTimeMs = System.currentTimeMillis();
    }

    public void releaseAll() {
        if (sourceStages != null) {
            sourceStages.releaseIntermediate();
        }
        release(src);
        release(binary);
        release(warped);
        release(warpedBinary);
    }

    private void release(Mat mat) {
        if (mat != null) {
            mat.release();
        }
    }
}

