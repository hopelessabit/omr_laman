package edu.laman.omr_v2.stage;

import edu.laman.omr.ImagePreprocessor;
import org.opencv.core.Mat;

/**
 * Stage 2: preprocess source image into binary.
 */
public class SourcePreprocessStage {
    private final ImagePreprocessor preprocessor;

    public SourcePreprocessStage(ImagePreprocessor preprocessor) {
        this.preprocessor = preprocessor;
    }

    public ImagePreprocessor.PreprocessStages run(Mat src) {
        return preprocessor.preprocessWithStages(src);
    }
}

