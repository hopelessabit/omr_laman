package edu.laman.omr;

import java.io.File;
import java.io.IOException;
import java.util.logging.ConsoleHandler;
import java.util.logging.FileHandler;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.Logger;
import java.util.logging.SimpleFormatter;

/**
 * Centralized logging setup for all OMR classes.
 *
 * Loggers under "edu.laman.omr" will write to both console and file.
 */
public final class OMRLogging {
    private static final String BASE_LOGGER_NAME = "edu.laman.omr";
    private static final String RESULT_LOGGER_NAME = "edu.laman.omr.result";
    private static final String DEFAULT_LOG_PATH = "./logs/omr-process.log";
    private static final String DEFAULT_RESULT_LOG_PATH = "./logs/omr-result.log";

    private static final Logger BASE_LOGGER = Logger.getLogger(BASE_LOGGER_NAME);
    private static final Logger RESULT_LOGGER = Logger.getLogger(RESULT_LOGGER_NAME);
    private static final Object LOCK = new Object();

    private static boolean configured = false;
    private static String configuredPath = DEFAULT_LOG_PATH;
    private static String configuredResultPath = DEFAULT_RESULT_LOG_PATH;

    private OMRLogging() {
    }

    public static Logger getLogger(Class<?> clazz) {
        ensureConfigured();
        return Logger.getLogger(clazz.getName());
    }

    public static void ensureConfigured() {
        configure(configuredPath, configuredResultPath);
    }

    public static void configure(String logPath) {
        configure(logPath, configuredResultPath);
    }

    public static Logger getResultLogger(Class<?> clazz) {
        ensureConfigured();
        return Logger.getLogger(RESULT_LOGGER_NAME + "." + clazz.getSimpleName());
    }

    public static void configure(String logPath, String resultLogPath) {
        synchronized (LOCK) {
            String path = normalizePath(logPath);
            String resultPath = normalizeResultPath(resultLogPath);
            if (configured && configuredPath.equals(path) && configuredResultPath.equals(resultPath)) {
                return;
            }

            BASE_LOGGER.setUseParentHandlers(false);
            BASE_LOGGER.setLevel(Level.ALL);
            RESULT_LOGGER.setUseParentHandlers(false);
            RESULT_LOGGER.setLevel(Level.INFO);

            for (Handler handler : BASE_LOGGER.getHandlers()) {
                handler.close();
                BASE_LOGGER.removeHandler(handler);
            }
            for (Handler handler : RESULT_LOGGER.getHandlers()) {
                handler.close();
                RESULT_LOGGER.removeHandler(handler);
            }

            ConsoleHandler consoleHandler = new ConsoleHandler();
            consoleHandler.setLevel(Level.ALL);
            consoleHandler.setFormatter(new SimpleFormatter());
            BASE_LOGGER.addHandler(consoleHandler);

            try {
                File logFile = new File(path);
                File parent = logFile.getParentFile();
                if (parent != null && !parent.exists() && !parent.mkdirs()) {
                    BASE_LOGGER.warning("Could not create log directory: " + parent.getAbsolutePath());
                }

                FileHandler fileHandler = new FileHandler(path, true);
                fileHandler.setLevel(Level.ALL);
                fileHandler.setFormatter(new SimpleFormatter());
                BASE_LOGGER.addHandler(fileHandler);
            } catch (IOException e) {
                BASE_LOGGER.log(Level.WARNING, "Failed to initialize file logging at path: " + path, e);
            }

            try {
                File resultLogFile = new File(resultPath);
                File parent = resultLogFile.getParentFile();
                if (parent != null && !parent.exists() && !parent.mkdirs()) {
                    BASE_LOGGER.warning("Could not create result log directory: " + parent.getAbsolutePath());
                }

                FileHandler resultFileHandler = new FileHandler(resultPath, true);
                resultFileHandler.setLevel(Level.INFO);
                resultFileHandler.setFormatter(new SimpleFormatter());
                RESULT_LOGGER.addHandler(resultFileHandler);
            } catch (IOException e) {
                BASE_LOGGER.log(Level.WARNING, "Failed to initialize result file logging at path: " + resultPath, e);
            }

            configuredPath = path;
            configuredResultPath = resultPath;
            configured = true;
            BASE_LOGGER.info("OMR logging configured - file=" + configuredPath);
            BASE_LOGGER.info("OMR result logging configured - file=" + configuredResultPath);
        }
    }

    public static String getConfiguredPath() {
        ensureConfigured();
        return configuredPath;
    }

    public static String getConfiguredResultPath() {
        ensureConfigured();
        return configuredResultPath;
    }

    private static String normalizePath(String path) {
        if (path == null || path.trim().isEmpty()) {
            return DEFAULT_LOG_PATH;
        }
        return path.trim();
    }

    private static String normalizeResultPath(String path) {
        if (path == null || path.trim().isEmpty()) {
            return DEFAULT_RESULT_LOG_PATH;
        }
        return path.trim();
    }
}

