package edu.laman.omr_v2;

import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

/**
 * Immutable configuration for one scanner instance.
 *
 * v2 intent: prefer passing config objects over mutating many setters.
 */
public final class ScanConfig {
    private final int normalizedWidth;
    private final int normalizedHeight;

    private final boolean debugEnabled;
    private final boolean savePreprocessStages;
    private final String debugOutputPath;
    private final String finalResultOutputDirectory;

    private final Map<String, String> expectedAnswersByLabel;

    private ScanConfig(Builder builder) {
        this.normalizedWidth = builder.normalizedWidth;
        this.normalizedHeight = builder.normalizedHeight;
        this.debugEnabled = builder.debugEnabled;
        this.savePreprocessStages = builder.savePreprocessStages;
        this.debugOutputPath = builder.debugOutputPath;
        this.finalResultOutputDirectory = builder.finalResultOutputDirectory;
        this.expectedAnswersByLabel = Collections.unmodifiableMap(new HashMap<>(builder.expectedAnswersByLabel));
    }

    public int getNormalizedWidth() {
        return normalizedWidth;
    }

    public int getNormalizedHeight() {
        return normalizedHeight;
    }

    public boolean isDebugEnabled() {
        return debugEnabled;
    }

    public boolean isSavePreprocessStages() {
        return savePreprocessStages;
    }

    public String getDebugOutputPath() {
        return debugOutputPath;
    }

    public String getFinalResultOutputDirectory() {
        return finalResultOutputDirectory;
    }

    public Map<String, String> getExpectedAnswersByLabel() {
        return expectedAnswersByLabel;
    }

    public static Builder builder() {
        return new Builder();
    }

    public static final class Builder {
        private int normalizedWidth = 2000;
        private int normalizedHeight = 1400;

        private boolean debugEnabled = false;
        private boolean savePreprocessStages = false;
        private String debugOutputPath = "./debug";
        private String finalResultOutputDirectory = null;

        private Map<String, String> expectedAnswersByLabel = new HashMap<>();

        private Builder() {
        }

        public Builder normalizedSize(int width, int height) {
            this.normalizedWidth = width;
            this.normalizedHeight = height;
            return this;
        }

        public Builder debugEnabled(boolean enabled) {
            this.debugEnabled = enabled;
            return this;
        }

        public Builder savePreprocessStages(boolean enabled) {
            this.savePreprocessStages = enabled;
            return this;
        }

        public Builder debugOutputPath(String path) {
            if (path != null && !path.trim().isEmpty()) {
                this.debugOutputPath = path.trim();
            }
            return this;
        }

        public Builder finalResultOutputDirectory(String path) {
            this.finalResultOutputDirectory = (path == null || path.trim().isEmpty()) ? null : path.trim();
            return this;
        }

        public Builder expectedAnswersByLabel(Map<String, String> expected) {
            this.expectedAnswersByLabel = new HashMap<>();
            if (expected != null) {
                for (Map.Entry<String, String> entry : expected.entrySet()) {
                    if (entry.getKey() == null || entry.getValue() == null) {
                        continue;
                    }
                    String key = entry.getKey().trim();
                    String value = entry.getValue().trim();
                    if (!key.isEmpty() && !value.isEmpty()) {
                        this.expectedAnswersByLabel.put(key, value);
                    }
                }
            }
            return this;
        }

        public ScanConfig build() {
            return new ScanConfig(this);
        }
    }
}

