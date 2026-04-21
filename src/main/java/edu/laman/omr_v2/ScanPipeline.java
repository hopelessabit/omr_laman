package edu.laman.omr_v2;

import edu.laman.omr.AnswerInterpreter;
import edu.laman.omr.BubbleAnalyzer;
import edu.laman.omr.ImagePreprocessor;
import edu.laman.omr.MarkerDetector;
import edu.laman.omr.PerspectiveCorrector;
import edu.laman.omr.SheetLayout;
import edu.laman.omr.model.ScanResult;
import edu.laman.omr_v2.debug.DebugArtifactWriter;
import edu.laman.omr_v2.stage.*;

import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * v2 scan pipeline orchestrator.
 */
public class ScanPipeline {
    private static final Logger LOGGER = Logger.getLogger(ScanPipeline.class.getName());

    private final ScanConfig config;
    private final DebugArtifactWriter debugWriter;

    // Core collaborators (currently reused from v1 package; v2 aims to make these independent later).
    private final ImagePreprocessor preprocessor;
    private final MarkerDetector markerDetector;
    private final PerspectiveCorrector perspectiveCorrector;
    private final SheetLayout sheetLayout;
    private final BubbleAnalyzer bubbleAnalyzer;
    private final AnswerInterpreter answerInterpreter;

    // Stages
    private final ImageLoadStage imageLoadStage;
    private final SourcePreprocessStage sourcePreprocessStage;
    private final MarkerDetectionStage markerDetectionStage;
    private final WarpStage warpStage;
    private final WarpedPreprocessStage warpedPreprocessStage;
    private final LayoutInferenceStage layoutInferenceStage;
    private final BubbleScoringStage bubbleScoringStage;
    private final InterpretationStage interpretationStage;
    private final ResultAssemblyStage resultAssemblyStage;

    public ScanPipeline(ScanConfig config) {
        this.config = config;
        this.debugWriter = new DebugArtifactWriter(config);

        this.preprocessor = new ImagePreprocessor();
        this.markerDetector = new MarkerDetector();
        this.perspectiveCorrector = new PerspectiveCorrector();
        this.sheetLayout = new SheetLayout();
        this.bubbleAnalyzer = new BubbleAnalyzer();
        this.answerInterpreter = new AnswerInterpreter();

        this.imageLoadStage = new ImageLoadStage();
        this.sourcePreprocessStage = new SourcePreprocessStage(preprocessor);
        this.markerDetectionStage = new MarkerDetectionStage(markerDetector);
        this.warpStage = new WarpStage(perspectiveCorrector);
        this.warpedPreprocessStage = new WarpedPreprocessStage(preprocessor);
        this.layoutInferenceStage = new LayoutInferenceStage(markerDetector, sheetLayout, config.getNormalizedWidth(), config.getNormalizedHeight());
        this.bubbleScoringStage = new BubbleScoringStage(bubbleAnalyzer);
        this.interpretationStage = new InterpretationStage(answerInterpreter);
        this.resultAssemblyStage = new ResultAssemblyStage();
    }

    public ScanResult scan(String filePath) {
        ScanContext ctx = new ScanContext(filePath);
        ScanResult result = new ScanResult(filePath);

        try {
            ctx.src = imageLoadStage.load(filePath);

            ctx.sourceStages = sourcePreprocessStage.run(ctx.src);
            ctx.binary = ctx.sourceStages.getBinary();
            debugWriter.savePreprocessStages(ctx.sourceStages);

            ctx.corners = markerDetectionStage.run(ctx.binary, ctx.src.cols(), ctx.src.rows());

            ctx.warped = warpStage.run(ctx.src, ctx.corners, config.getNormalizedWidth(), config.getNormalizedHeight());
            debugWriter.saveWarped(ctx.warped);

            ctx.warpedBinary = warpedPreprocessStage.run(ctx.warped);
            debugWriter.saveWarpedBinary(ctx.warpedBinary);

            LayoutInferenceStage.LayoutInferenceResult layout = layoutInferenceStage.run(ctx.warpedBinary, ctx.corners);
            ctx.questions = layout.questions;

            ctx.scores = bubbleScoringStage.run(ctx.warpedBinary, ctx.questions);

            ctx.answers = interpretationStage.run(ctx.scores);
            ctx.diagnostics = interpretationStage.lastDiagnostics();

            resultAssemblyStage.populate(result, ctx.answers, ctx.scores, ctx.diagnostics, ctx.questions);
            return result;

        } catch (Exception e) {
            result.setErrorMessage("Scanning failed: " + e.getMessage());
            LOGGER.log(Level.SEVERE, "[v2] Scan FAILED - file=" + filePath, e);
            return result;
        } finally {
            ctx.releaseAll();
        }
    }

    // Expose for services/batch.
    public ScanConfig getConfig() {
        return config;
    }

    public DebugArtifactWriter getDebugWriter() {
        return debugWriter;
    }

    public MarkerDetector getMarkerDetector() {
        return markerDetector;
    }

    public SheetLayout getSheetLayout() {
        return sheetLayout;
    }
}


