package edu.laman.omr_v2.stage;

import edu.laman.omr.PerspectiveCorrector;
import org.opencv.core.Mat;

import java.util.List;

/**
 * Stage 4: perspective warp to a normalized sheet space.
 */
public class WarpStage {
    private final PerspectiveCorrector perspectiveCorrector;

    public WarpStage(PerspectiveCorrector perspectiveCorrector) {
        this.perspectiveCorrector = perspectiveCorrector;
    }

    public Mat run(Mat src,
                   List<org.opencv.core.Point> corners,
                   int normalizedWidth,
                   int normalizedHeight) {
        return perspectiveCorrector.warpPerspective(src, corners, normalizedWidth, normalizedHeight);
    }
}

