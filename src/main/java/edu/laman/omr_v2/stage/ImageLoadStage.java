package edu.laman.omr_v2.stage;

import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

/**
 * Stage 1: load source image.
 */
public class ImageLoadStage {
    public Mat load(String filePath) {
        Mat src = Imgcodecs.imread(filePath);
        if (src == null || src.empty()) {
            throw new RuntimeException("Failed to load image: " + filePath);
        }
        return src;
    }
}

