package edu.laman.omr;

import org.opencv.core.*;
import org.opencv.imgproc.CLAHE;
import org.opencv.imgproc.Imgproc;

import java.util.logging.Logger;

/**
 * Handles image preprocessing operations.
 * Converts images to grayscale, applies contrast normalization, blur, thresholding, and cleanup.
 */
public class ImagePreprocessor {
    private static final int BLUR_SIZE = 5;
    private static final double DEFAULT_CLAHE_CLIP_LIMIT = 2.0;
    private static final Size DEFAULT_CLAHE_TILE_GRID = new Size(8, 8);
    private static final double DEFAULT_CONTRAST_ALPHA = 1.25;
    private static final double DEFAULT_BRIGHTNESS_BETA = 10.0;
    private static final double DEFAULT_GAMMA = 1.2;
    private static final int DEFAULT_ADAPTIVE_BLOCK_SIZE = 31;
    private static final double DEFAULT_ADAPTIVE_C = 10.0;
    private static final int DEFAULT_MORPH_KERNEL = 3;
    private static final Logger LOGGER = OMRLogging.getLogger(ImagePreprocessor.class);

    // Tunable settings (kept as fields so calibration tools can adjust if needed)
    private boolean useAdaptiveThreshold = false;
    private boolean useGammaCorrection = false;
    private double claheClipLimit = DEFAULT_CLAHE_CLIP_LIMIT;
    private Size claheTileGrid = DEFAULT_CLAHE_TILE_GRID;
    private double contrastAlpha = DEFAULT_CONTRAST_ALPHA;
    private double brightnessBeta = DEFAULT_BRIGHTNESS_BETA;
    private double gamma = DEFAULT_GAMMA;
    private int adaptiveBlockSize = DEFAULT_ADAPTIVE_BLOCK_SIZE;
    private double adaptiveC = DEFAULT_ADAPTIVE_C;
    private int morphKernelSize = DEFAULT_MORPH_KERNEL;

    /**
     * Holds intermediate images for each preprocessing stage.
     * Caller owns lifecycle and should release mats after use.
     */
    public static class PreprocessStages {
        private final Mat gray;
        private final Mat clahe;
        private final Mat adjusted;
        private final Mat blurred;
        private final Mat binary;
        private final Mat cleaned;

        public PreprocessStages(Mat gray, Mat clahe, Mat adjusted, Mat blurred, Mat binary, Mat cleaned) {
            this.gray = gray;
            this.clahe = clahe;
            this.adjusted = adjusted;
            this.blurred = blurred;
            this.binary = binary;
            this.cleaned = cleaned;
        }

        // Backward-compatible constructor
        public PreprocessStages(Mat gray, Mat blurred, Mat binary) {
            this(gray, null, null, blurred, binary, binary);
        }

        public Mat getGray() {
            return gray;
        }

        public Mat getClahe() {
            return clahe;
        }

        public Mat getAdjusted() {
            return adjusted;
        }

        public Mat getBlurred() {
            return blurred;
        }

        /**
         * Returns the final binary image used by downstream detection.
         */
        public Mat getBinary() {
            return cleaned != null ? cleaned : binary;
        }

        /**
         * Returns the pre-cleanup threshold output.
         */
        public Mat getRawBinary() {
            return binary;
        }

        public Mat getCleaned() {
            return cleaned;
        }

        public void releaseIntermediate() {
            if (gray != null) {
                gray.release();
            }
            if (clahe != null) {
                clahe.release();
            }
            if (adjusted != null) {
                adjusted.release();
            }
            if (blurred != null) {
                blurred.release();
            }
            if (binary != null && binary != cleaned) {
                binary.release();
            }
        }

        public void releaseAll() {
            releaseIntermediate();
            if (cleaned != null) {
                cleaned.release();
            }
        }
    }

    /**
     * Convert image to grayscale.
     */
    public Mat toGray(Mat src) {
        LOGGER.fine("Preprocess.toGray START - input=" + src.cols() + "x" + src.rows());
        Mat gray = new Mat();
        Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY);
        LOGGER.fine("Preprocess.toGray END - output=" + gray.cols() + "x" + gray.rows());
        return gray;
    }

    /**
     * Apply CLAHE to improve local contrast in uneven lighting.
     */
    public Mat applyCLAHE(Mat gray) {
        LOGGER.fine("Preprocess.applyCLAHE START - clip=" + claheClipLimit + ", tile=" + claheTileGrid.width + "x" + claheTileGrid.height);
        Mat dst = new Mat();
        CLAHE clahe = Imgproc.createCLAHE(claheClipLimit, claheTileGrid);
        clahe.apply(gray, dst);
        clahe.collectGarbage();
        LOGGER.fine("Preprocess.applyCLAHE END");
        return dst;
    }

    /**
     * Apply linear brightness/contrast adjustment.
     */
    public Mat adjustBrightnessContrast(Mat src, double alpha, double beta) {
        LOGGER.fine("Preprocess.adjustBrightnessContrast START - alpha=" + alpha + ", beta=" + beta);
        Mat dst = new Mat();
        src.convertTo(dst, -1, alpha, beta);
        LOGGER.fine("Preprocess.adjustBrightnessContrast END");
        return dst;
    }

    /**
     * Apply gamma correction via LUT.
     */
    public Mat adjustGamma(Mat src, double gammaValue) {
        LOGGER.fine("Preprocess.adjustGamma START - gamma=" + gammaValue);
        Mat lut = new Mat(1, 256, CvType.CV_8U);
        byte[] buffer = new byte[256];
        for (int i = 0; i < 256; i++) {
            double normalized = i / 255.0;
            int value = (int) Math.round(Math.pow(normalized, 1.0 / gammaValue) * 255.0);
            buffer[i] = (byte) Math.max(0, Math.min(255, value));
        }
        lut.put(0, 0, buffer);

        Mat dst = new Mat();
        Core.LUT(src, lut, dst);
        lut.release();
        LOGGER.fine("Preprocess.adjustGamma END");
        return dst;
    }

    /**
     * Apply Gaussian blur to reduce noise.
     */
    public Mat blur(Mat src) {
        LOGGER.fine("Preprocess.blur START - kernel=" + BLUR_SIZE + "x" + BLUR_SIZE);
        Mat blurred = new Mat();
        Imgproc.GaussianBlur(src, blurred, new Size(BLUR_SIZE, BLUR_SIZE), 0);
        LOGGER.fine("Preprocess.blur END");
        return blurred;
    }

    /**
     * Convert grayscale image to binary using OTSU thresholding.
     */
    private Mat toBinaryOtsuFromGray(Mat gray) {
        Mat binary = new Mat();
        Imgproc.threshold(gray, binary, 0, 255, Imgproc.THRESH_BINARY_INV + Imgproc.THRESH_OTSU);
        return binary;
    }

    /**
     * Convert grayscale image to binary using adaptive Gaussian thresholding.
     */
    public Mat toBinaryAdaptive(Mat gray) {
        LOGGER.fine("Preprocess.toBinaryAdaptive START - blockSize=" + adaptiveBlockSize + ", C=" + adaptiveC);
        Mat binary = new Mat();
        Imgproc.adaptiveThreshold(
            gray,
            binary,
            255,
            Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
            Imgproc.THRESH_BINARY_INV,
            adaptiveBlockSize,
            adaptiveC
        );
        LOGGER.fine("Preprocess.toBinaryAdaptive END");
        return binary;
    }

    /**
     * Convert image to binary with enhancement, defaulting to OTSU for compatibility.
     */
    public Mat toBinary(Mat src) {
        LOGGER.fine("Preprocess.toBinary START");
        PreprocessStages stages = preprocessWithStages(src);
        Mat binary = stages.getBinary();
        stages.releaseIntermediate();
        LOGGER.fine("Preprocess.toBinary END - output=" + binary.cols() + "x" + binary.rows());
        return binary;
    }

    /**
     * Apply morphological opening (erosion followed by dilation).
     * Helps remove small noise while preserving larger structures.
     */
    public Mat morphOpen(Mat src, int kernelSize) {
        LOGGER.fine("Preprocess.morphOpen START - kernel=" + kernelSize);
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,
                                                   new Size(kernelSize, kernelSize));
        Mat result = new Mat();
        Imgproc.morphologyEx(src, result, Imgproc.MORPH_OPEN, kernel);
        kernel.release();
        LOGGER.fine("Preprocess.morphOpen END");
        return result;
    }

    /**
     * Apply morphological closing (dilation followed by erosion).
     * Helps fill holes in structures.
     */
    public Mat morphClose(Mat src, int kernelSize) {
        LOGGER.fine("Preprocess.morphClose START - kernel=" + kernelSize);
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE,
                                                   new Size(kernelSize, kernelSize));
        Mat result = new Mat();
        Imgproc.morphologyEx(src, result, Imgproc.MORPH_CLOSE, kernel);
        kernel.release();
        LOGGER.fine("Preprocess.morphClose END");
        return result;
    }

    /**
     * Final cleanup stage used by the main pipeline.
     */
    public Mat cleanupBinary(Mat src) {
        return morphOpen(src, morphKernelSize);
    }

    /**
     * Full preprocessing pipeline: gray -> CLAHE -> adjust -> blur -> threshold -> morph-open
     */
    public Mat preprocess(Mat src) {
        LOGGER.fine("Preprocess.pipeline START");
        PreprocessStages stages = preprocessWithStages(src);
        Mat binary = stages.getBinary();
        stages.releaseIntermediate();
        return binary;
    }

    /**
     * Full preprocessing pipeline with stage outputs for debugging/export.
     */
    public PreprocessStages preprocessWithStages(Mat src) {
        LOGGER.fine("Preprocess.pipelineWithStages START");
        Mat gray = toGray(src);
        Mat clahe = applyCLAHE(gray);

        Mat adjusted = useGammaCorrection
            ? adjustGamma(clahe, gamma)
            : adjustBrightnessContrast(clahe, contrastAlpha, brightnessBeta);

        Mat blurred = blur(adjusted);
        Mat binary = useAdaptiveThreshold ? toBinaryAdaptive(blurred) : toBinaryOtsuFromGray(blurred);
        Mat cleaned = cleanupBinary(binary);

        LOGGER.fine("Preprocess.pipelineWithStages END");
        return new PreprocessStages(gray, clahe, adjusted, blurred, binary, cleaned);
    }

    // Optional tuning setters.
    public void setUseAdaptiveThreshold(boolean useAdaptiveThreshold) {
        this.useAdaptiveThreshold = useAdaptiveThreshold;
    }

    public void setUseGammaCorrection(boolean useGammaCorrection) {
        this.useGammaCorrection = useGammaCorrection;
    }

    public void setContrastAndBrightness(double alpha, double beta) {
        this.contrastAlpha = alpha;
        this.brightnessBeta = beta;
    }

    public void setGamma(double gamma) {
        this.gamma = gamma;
    }

    public void setClahe(double clipLimit, Size tileGrid) {
        this.claheClipLimit = clipLimit;
        this.claheTileGrid = tileGrid;
    }

    public void setAdaptiveThresholdParams(int blockSize, double c) {
        // Adaptive threshold requires odd block size > 1.
        if (blockSize % 2 == 0) {
            blockSize += 1;
        }
        if (blockSize <= 1) {
            blockSize = 3;
        }
        this.adaptiveBlockSize = blockSize;
        this.adaptiveC = c;
    }

    public void setMorphKernelSize(int morphKernelSize) {
        this.morphKernelSize = Math.max(1, morphKernelSize);
    }
}
