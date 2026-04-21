package edu.laman.omr_v2.stage;

import edu.laman.omr.ImagePreprocessor;
import org.opencv.core.Mat;

/**
 * Stage 5: preprocess warped image into binary.
 */
public class WarpedPreprocessStage {
    private final ImagePreprocessor preprocessor;

    public WarpedPreprocessStage(ImagePreprocessor preprocessor) {
        this.preprocessor = preprocessor;
    }

    public Mat run(Mat warped) {
        return preprocessor.preprocess(warped);
    }
}

