package edu.laman.omr_v2.stage;

import edu.laman.omr.MarkerDetector;
import org.opencv.core.Mat;

import java.util.List;

/**
 * Stage 3: detect 4 corner markers.
 */
public class MarkerDetectionStage {
    private final MarkerDetector markerDetector;

    public MarkerDetectionStage(MarkerDetector markerDetector) {
        this.markerDetector = markerDetector;
    }

    public List<org.opencv.core.Point> run(Mat binary, int imageWidth, int imageHeight) {
        return markerDetector.detectMarkers(binary, imageWidth, imageHeight);
    }
}

