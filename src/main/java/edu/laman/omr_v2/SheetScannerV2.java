package edu.laman.omr_v2;

import edu.laman.omr.model.ScanResult;
import edu.laman.omr_v2.batch.BatchScanService;

import java.util.List;

/**
 * v2 public entry point.
 *
 * This is intentionally thin: it delegates to {@link ScanPipeline} and {@link BatchScanService}.
 */
public class SheetScannerV2 {
    private final ScanPipeline pipeline;
    private final BatchScanService batchScanService;

    public SheetScannerV2(ScanConfig config) {
        this.pipeline = new ScanPipeline(config);
        this.batchScanService = new BatchScanService(pipeline);
    }

    public ScanResult scan(String filePath) {
        return pipeline.scan(filePath);
    }

    public List<ScanResult> scanFolder(String folderPath) throws Exception {
        return batchScanService.scanFolder(folderPath);
    }

    public ScanPipeline getPipeline() {
        return pipeline;
    }
}

