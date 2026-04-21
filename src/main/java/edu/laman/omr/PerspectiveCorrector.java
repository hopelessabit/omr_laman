package edu.laman.omr;

import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import java.util.List;
import java.util.logging.Logger;

/**
 * Performs perspective correction on the answer sheet.
 * Warps the sheet to a fixed normalized canvas size.
 */
public class PerspectiveCorrector {
    private static final Logger LOGGER = OMRLogging.getLogger(PerspectiveCorrector.class);
    
    /**
     * Warp an image to a fixed normalized size using detected corner markers.
     * 
     * @param src Source image
     * @param corners Detected corner points in order [TL, TR, BR, BL]
     * @param outputWidth Target width in pixels
     * @param outputHeight Target height in pixels
     * @return Warped image of size outputWidth x outputHeight
     */
    public Mat warpPerspective(Mat src, List<Point> corners, 
                               int outputWidth, int outputHeight) {
        LOGGER.info("Perspective warp START - corners=" + corners.size() + ", output="
            + outputWidth + "x" + outputHeight);
        if (corners.size() != 4) {
            throw new IllegalArgumentException("Expected 4 corner points, got " + corners.size());
        }
        
        // Source points from detected markers [TL, TR, BR, BL]
        MatOfPoint2f srcPts = new MatOfPoint2f(
            corners.get(0),  // TL
            corners.get(1),  // TR
            corners.get(2),  // BR
            corners.get(3)   // BL
        );
        
        // Destination points - fixed normalized canvas
        MatOfPoint2f dstPts = new MatOfPoint2f(
            new Point(0, 0),                           // TL
            new Point(outputWidth - 1, 0),             // TR
            new Point(outputWidth - 1, outputHeight - 1),  // BR
            new Point(0, outputHeight - 1)             // BL
        );
        
        // Calculate perspective transformation matrix
        Mat transformMatrix = Imgproc.getPerspectiveTransform(srcPts, dstPts);
        
        // Apply warp
        Mat warped = new Mat();
        Imgproc.warpPerspective(src, warped, transformMatrix, 
                               new Size(outputWidth, outputHeight));
        
        transformMatrix.release();
        srcPts.release();
        dstPts.release();

        LOGGER.info("Perspective warp END - warped=" + warped.cols() + "x" + warped.rows());
        
        return warped;
    }
    
    /**
     * Convenience method for standard normalized size (2000x1400).
     */
    public Mat warpPerspectiveStandard(Mat src, List<Point> corners) {
        return warpPerspective(src, corners, 2000, 1400);
    }
}

