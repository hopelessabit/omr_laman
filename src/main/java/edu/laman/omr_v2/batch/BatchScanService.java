package edu.laman.omr_v2.batch;

import edu.laman.omr.model.ScanResult;
import edu.laman.omr_v2.ScanPipeline;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.logging.Logger;

/**
 * Batch concerns (folder enumeration, per-file try/catch policy) live here in v2.
 */
public class BatchScanService {
    private static final Logger LOGGER = Logger.getLogger(BatchScanService.class.getName());

    private final ScanPipeline pipeline;

    public BatchScanService(ScanPipeline pipeline) {
        this.pipeline = pipeline;
    }

    public List<ScanResult> scanFolder(String folderPath) throws Exception {
        File folder = new File(folderPath);
        if (!folder.isDirectory()) {
            throw new Exception("Folder not found or is not a directory: " + folderPath);
        }

        File[] files = folder.listFiles((dir, name) -> {
            String lower = name.toLowerCase(Locale.ROOT);
            return lower.endsWith(".png") || lower.endsWith(".jpg") || lower.endsWith(".jpeg") || lower.endsWith(".bmp");
        });
        if (files == null) {
            throw new Exception("Folder not found or is not a directory: " + folderPath);
        }

        List<ScanResult> results = new ArrayList<>();
        LOGGER.info("[v2][Batch] START path=" + folderPath + " files=" + files.length);
        for (int i = 0; i < files.length; i++) {
            File file = files[i];
            LOGGER.info("[v2][Batch] file " + (i + 1) + "/" + files.length + " - " + file.getName());
            results.add(pipeline.scan(file.getAbsolutePath()));
        }
        LOGGER.info("[v2][Batch] END path=" + folderPath + " processed=" + results.size());
        return results;
    }
}

