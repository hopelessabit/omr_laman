package edu.laman.omr_v2.debug;

import edu.laman.omr.ImagePreprocessor;
import edu.laman.omr_v2.ScanConfig;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;

import java.io.File;
import java.util.logging.Logger;

/**
 * Owns all optional debug image generation / file I/O.
 *
 * v2 goal: keep scan logic free of disk I/O decisions.
 */
public class DebugArtifactWriter {
    private static final Logger LOGGER = Logger.getLogger(DebugArtifactWriter.class.getName());

    private final ScanConfig config;

    public DebugArtifactWriter(ScanConfig config) {
        this.config = config;
    }

    public boolean isEnabled() {
        return config != null && config.isDebugEnabled();
    }

    public void savePreprocessStages(ImagePreprocessor.PreprocessStages stages) {
        if (!isEnabled() || stages == null) {
            return;
        }
        if (config.isSavePreprocessStages()) {
            saveImage("01_gray.png", stages.getGray());
            saveImage("02_blurred.png", stages.getBlurred());
            saveImage("03_binary.png", stages.getBinary());
        } else {
            saveImage("01_binary.png", stages.getBinary());
        }
    }

    public void saveWarped(Mat warped) {
        if (!isEnabled()) {
            return;
        }
        saveImage("02_warped.png", warped);
    }

    public void saveWarpedBinary(Mat warpedBinary) {
        if (!isEnabled()) {
            return;
        }
        saveImage("03_warped_binary.png", warpedBinary);
    }

    public void saveImage(String filename, Mat image) {
        if (!isEnabled() || image == null || image.empty() || filename == null || filename.trim().isEmpty()) {
            return;
        }

        File outputDir = new File(config.getDebugOutputPath());
        if (!outputDir.exists() && !outputDir.mkdirs()) {
            LOGGER.warning("Could not create debug output directory: " + outputDir.getAbsolutePath());
            return;
        }

        String outputPath = new File(outputDir, filename).getAbsolutePath();
        if (!Imgcodecs.imwrite(outputPath, image)) {
            LOGGER.warning("Failed to save debug image: " + outputPath);
        }
    }
}

