package edu.laman.omr;

import edu.laman.omr.model.ScanResult;
import java.io.*;
import java.util.*;
import java.util.logging.Logger;

/**
 * Exports scan results to various formats (CSV, console, etc.)
 */
public class ResultExporter {
    private static final Logger LOGGER = OMRLogging.getLogger(ResultExporter.class);

    /**
     * Export results to CSV file.
     * Format: file_name,Q1,Q2,...,Q50
     */
    public void exportToCsv(List<ScanResult> results, String outputPath) throws IOException {
        LOGGER.info("CSV export START - path=" + outputPath + ", results=" + results.size());
        List<Integer> questionNumbers = orderedQuestionNumbers(results);
        File file = new File(outputPath);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            LOGGER.warning("Failed to create output directory: " + parent.getAbsolutePath());
        }
        
        try (PrintWriter writer = new PrintWriter(new FileWriter(file))) {
            // Write header
            StringBuilder header = new StringBuilder("file_name");
            for (Integer qNum : questionNumbers) {
                header.append(",").append(resolveQuestionLabel(results, qNum));
            }
            writer.println(header);
            
            // Write data for each scan result
            for (ScanResult result : results) {
                StringBuilder line = new StringBuilder(result.getFileName());
                Map<Integer, String> answers = result.getAnswers();
                
                for (Integer qNum : questionNumbers) {
                    String answer = answers.getOrDefault(qNum, "");
                    line.append(",").append(answer);
                }
                
                writer.println(line);
            }
        }

        exportDiagnosticsCsv(results, toDiagnosticsPath(outputPath));
        
        LOGGER.info("CSV export END - path=" + outputPath);
    }

    /**
     * Export results to CSV with scoring.
     * Format: file_name,score,Q1,Q2,...,Q50
     */
    public void exportToCsvWithScoring(List<ScanResult> results, 
                                       Map<Integer, String> answerKey,
                                       String outputPath) throws IOException {
        LOGGER.info("CSV export with scoring START - path=" + outputPath + ", results=" + results.size());
        List<Integer> questionNumbers = orderedQuestionNumbers(results);
        java.util.Set<Integer> keyedQuestions = answerKey != null ? answerKey.keySet() : java.util.Collections.emptySet();
        for (Integer key : keyedQuestions) {
            if (key != null && key > 0 && !questionNumbers.contains(key)) {
                questionNumbers.add(key);
            }
        }
        Collections.sort(questionNumbers);
        File file = new File(outputPath);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            LOGGER.warning("Failed to create output directory: " + parent.getAbsolutePath());
        }
        
        try (PrintWriter writer = new PrintWriter(new FileWriter(file))) {
            // Write header
            StringBuilder header = new StringBuilder("file_name,score");
            for (Integer qNum : questionNumbers) {
                header.append(",").append(resolveQuestionLabel(results, qNum));
            }
            writer.println(header);
            
            // Write data for each scan result
            for (ScanResult result : results) {
                double score = calculateScore(result, answerKey);
                StringBuilder line = new StringBuilder(result.getFileName()).append(",").append(score);
                Map<Integer, String> answers = result.getAnswers();
                
                for (Integer qNum : questionNumbers) {
                    String answer = answers.getOrDefault(qNum, "");
                    line.append(",").append(answer);
                }
                
                writer.println(line);
            }
        }

        exportDiagnosticsCsv(results, toDiagnosticsPath(outputPath));
        
        LOGGER.info("CSV export with scoring END - path=" + outputPath);
    }

    private void exportDiagnosticsCsv(List<ScanResult> results, String outputPath) throws IOException {
        List<Integer> questionNumbers = orderedQuestionNumbers(results);
        File file = new File(outputPath);
        File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            LOGGER.warning("Failed to create diagnostics output directory: " + parent.getAbsolutePath());
        }

        try (PrintWriter writer = new PrintWriter(new FileWriter(file))) {
            StringBuilder header = new StringBuilder("file_name");
            for (Integer qNum : questionNumbers) {
                header.append(",").append(resolveQuestionLabel(results, qNum)).append("_REASON");
            }
            writer.println(header);

            for (ScanResult result : results) {
                StringBuilder line = new StringBuilder(result.getFileName());
                Map<Integer, String> diagnostics = result.getAnswerDiagnostics();
                for (Integer qNum : questionNumbers) {
                    String reason = diagnostics.getOrDefault(qNum, "");
                    line.append(",").append(reason);
                }
                writer.println(line);
            }
        }

        LOGGER.info("Diagnostics CSV export END - path=" + outputPath);
    }

    private String toDiagnosticsPath(String outputPath) {
        if (outputPath == null || outputPath.trim().isEmpty()) {
            return "output/result_diagnostics.csv";
        }
        String lower = outputPath.toLowerCase(java.util.Locale.ROOT);
        if (lower.endsWith(".csv")) {
            return outputPath.substring(0, outputPath.length() - 4) + "_diagnostics.csv";
        }
        return outputPath + "_diagnostics.csv";
    }

    /**
     * Export a single result to CSV for debugging.
     */
    public void exportSingleResultCsv(ScanResult result, String outputPath) throws IOException {
        List<ScanResult> results = new ArrayList<>();
        results.add(result);
        exportToCsv(results, outputPath);
    }

    /**
     * Print results to console.
     */
    public void printToConsole(ScanResult result) {
        LOGGER.info("=== Scan Result: " + result.getFileName() + " ===");
        
        Map<Integer, String> answers = result.getAnswers();
        List<Integer> questionNumbers = new ArrayList<>(answers.keySet());
        Collections.sort(questionNumbers);
        StringBuilder line = new StringBuilder();
        for (int idx = 0; idx < questionNumbers.size(); idx++) {
            int qNum = questionNumbers.get(idx);
            String answer = answers.getOrDefault(qNum, "?");
            line.append(result.getQuestionLabel(qNum)).append("=").append(answer);
            
            if ((idx + 1) % 10 == 0) {
                LOGGER.info(line.toString());
                line.setLength(0);
            } else {
                line.append(" ");
            }
        }
        if (line.length() > 0) {
            LOGGER.info(line.toString());
        }
    }

    /**
     * Print debug scores to console.
     */
    public void printDebugScores(ScanResult result) {
        LOGGER.info("=== Debug Scores: " + result.getFileName() + " ===");
        
        Map<Integer, Map<String, Double>> allScores = result.getScores();
        for (int i = 1; i <= Math.min(5, allScores.size()); i++) {
            Map<String, Double> scores = allScores.get(i);
            if (scores != null) {
                StringBuilder row = new StringBuilder("Q" + i + ": ");
                for (String choice : new String[]{"A", "B", "C", "D"}) {
                    double score = scores.getOrDefault(choice, 0.0);
                    row.append(choice).append("=").append(String.format("%.3f", score)).append(" ");
                }
                String answer = result.getAnswers().get(i);
                row.append("-> ").append(answer);
                LOGGER.info(row.toString());
            }
        }
    }

    /**
     * Calculate score based on answer key.
     * Scoring rule: correct=1, blank/multi/wrong=0
     */
    private double calculateScore(ScanResult result, Map<Integer, String> answerKey) {
        if (answerKey == null || answerKey.isEmpty()) {
            return 0;
        }
        
        double score = 0;
        Map<Integer, String> answers = result.getAnswers();
        
        int maxQuestion = Math.max(findMaxQuestionNumber(result.getAnswers()), findMaxQuestionNumber(answerKey));
        for (int i = 1; i <= maxQuestion; i++) {
            String detected = answers.getOrDefault(i, "");
            String correct = answerKey.getOrDefault(i, "");
            
            if (detected.equals(correct)) {
                score++;
            }
        }
        
        return score;
    }

    private int findMaxQuestionNumber(List<ScanResult> results) {
        int max = 0;
        for (ScanResult result : results) {
            max = Math.max(max, findMaxQuestionNumber(result.getAnswers()));
        }
        return Math.max(1, max);
    }

    private List<Integer> orderedQuestionNumbers(List<ScanResult> results) {
        java.util.Set<Integer> numbers = new java.util.TreeSet<>();
        if (results != null) {
            for (ScanResult result : results) {
                if (result == null || result.getAnswers() == null) {
                    continue;
                }
                for (Integer key : result.getAnswers().keySet()) {
                    if (key != null && key > 0) {
                        numbers.add(key);
                    }
                }
            }
        }
        if (numbers.isEmpty()) {
            numbers.add(1);
        }
        return new ArrayList<>(numbers);
    }

    private String resolveQuestionLabel(List<ScanResult> results, int questionNumber) {
        if (results != null) {
            for (ScanResult result : results) {
                if (result == null) {
                    continue;
                }
                String label = result.getQuestionLabels().get(questionNumber);
                if (label != null && !label.trim().isEmpty()) {
                    return label;
                }
            }
        }
        return "Q" + questionNumber;
    }

    private int findMaxQuestionNumber(Map<Integer, ?> map) {
        int max = 0;
        for (Integer key : map.keySet()) {
            if (key != null && key > max) {
                max = key;
            }
        }
        return max;
    }

    /**
     * Create a sample answer key for testing.
     */
    public static Map<Integer, String> createSampleAnswerKey() {
        Map<Integer, String> key = new HashMap<>();
        String[] pattern = {"A", "B", "C", "D"};
        for (int i = 1; i <= 50; i++) {
            key.put(i, pattern[(i - 1) % 4]);
        }
        return key;
    }

    /**
     * Read answer key CSV in 2-row format:
     * row1: question,<label1>,<label2>,...
     * row2: answer,<value1>,<value2>,...
     */
    public AnswerKeyData loadAnswerKeyCsv(String answerKeyCsvPath) throws IOException {
        if (answerKeyCsvPath == null || answerKeyCsvPath.trim().isEmpty()) {
            throw new IllegalArgumentException("answerKeyCsvPath must not be blank");
        }

        File file = new File(answerKeyCsvPath);
        if (!file.exists()) {
            throw new FileNotFoundException("Answer key file not found: " + answerKeyCsvPath);
        }

        try (BufferedReader reader = new BufferedReader(new FileReader(file))) {
            String headerLine = reader.readLine();
            String answerLine = reader.readLine();

            if (headerLine == null || answerLine == null) {
                throw new IOException("Answer key CSV must contain at least 2 lines");
            }

            List<String> headers = parseCsvLine(headerLine);
            List<String> answers = parseCsvLine(answerLine);
            if (headers.size() <= 1 || answers.size() <= 1) {
                throw new IOException("Answer key CSV has no question columns");
            }

            AnswerKeyData keyData = new AnswerKeyData();
            int columnCount = Math.min(headers.size(), answers.size());
            for (int col = 1; col < columnCount; col++) {
                String label = headers.get(col) != null ? headers.get(col).trim() : "";
                String expected = answers.get(col) != null ? answers.get(col).trim() : "";
                int questionIndex = col;

                if (!label.isEmpty()) {
                    keyData.byLabel.put(label, expected);
                }
                keyData.byIndex.put(questionIndex, expected);
            }

            LOGGER.info("Answer key loaded - file=" + answerKeyCsvPath
                    + ", labels=" + keyData.byLabel.size()
                    + ", indexed=" + keyData.byIndex.size());
            return keyData;
        }
    }

    /**
     * Compare one scan result with answer key CSV and return comparison summary.
     */
    public ComparisonResult compareWithAnswerKey(ScanResult result, String answerKeyCsvPath) throws IOException {
        AnswerKeyData keyData = loadAnswerKeyCsv(answerKeyCsvPath);
        return compareWithAnswerKey(result, keyData);
    }

    /**
     * Compare multiple scan results with answer key CSV and return summaries.
     */
    public List<ComparisonResult> compareWithAnswerKey(List<ScanResult> results, String answerKeyCsvPath) throws IOException {
        AnswerKeyData keyData = loadAnswerKeyCsv(answerKeyCsvPath);
        List<ComparisonResult> comparisons = new ArrayList<>();
        for (ScanResult result : results) {
            if (result == null) {
                continue;
            }
            comparisons.add(compareWithAnswerKey(result, keyData));
        }
        return comparisons;
    }

    /**
     * Compare one scan result with already-loaded key data.
     */
    public ComparisonResult compareWithAnswerKey(ScanResult result, AnswerKeyData keyData) {
        if (result == null) {
            throw new IllegalArgumentException("result must not be null");
        }
        if (keyData == null || (keyData.byLabel.isEmpty() && keyData.byIndex.isEmpty())) {
            throw new IllegalArgumentException("answer key data must not be empty");
        }

        ComparisonResult summary = new ComparisonResult(result.getFileName());
        java.util.Set<Integer> questionUnion = new java.util.TreeSet<>();
        questionUnion.addAll(result.getAnswers().keySet());
        questionUnion.addAll(keyData.byIndex.keySet());
        List<Integer> orderedQuestions = new ArrayList<>(questionUnion);
        Collections.sort(orderedQuestions);

        for (Integer qNum : orderedQuestions) {
            if (qNum == null || qNum <= 0) {
                continue;
            }
            String label = result.getQuestionLabel(qNum);
            String detected = result.getAnswers().get(qNum);
            String expected = keyData.byLabel.containsKey(label)
                    ? keyData.byLabel.get(label)
                    : keyData.byIndex.get(qNum);

            boolean detectedExists = hasComparableValue(detected);
            boolean expectedExists = hasComparableValue(expected);

            if (!detectedExists && !expectedExists) {
                summary.ignoredMissingBoth++;
                continue;
            }

            if (expected == null) {
                summary.unmappedQuestions++;
            }

            summary.comparedQuestions++;
            if (!detectedExists && expectedExists) {
                summary.wrongAnswers++;
                summary.mismatches.put(label, "detected=NO_ANSWER, expected=" + toReviewValue(expected));
                continue;
            }
            if (detectedExists && !expectedExists) {
                summary.wrongAnswers++;
                summary.mismatches.put(label, "detected=" + toReviewValue(detected) + ", expected=NO_ANSWER_KEY");
                continue;
            }

            if (normalizeForComparison(detected).equals(normalizeForComparison(expected))) {
                summary.correctAnswers++;
            } else {
                summary.wrongAnswers++;
                summary.mismatches.put(label, "detected=" + toReviewValue(detected) + ", expected=" + toReviewValue(expected));
            }
        }

        LOGGER.info("Answer key compare - file=" + summary.fileName
                + ", compared=" + summary.comparedQuestions
                + ", correct=" + summary.correctAnswers
                + ", wrong=" + summary.wrongAnswers
                + ", unmapped=" + summary.unmappedQuestions
                + ", ignoredMissingBoth=" + summary.ignoredMissingBoth);
        return summary;
    }

    private boolean hasComparableValue(String value) {
        return value != null && !value.trim().isEmpty();
    }

    private String normalizeForComparison(String value) {
        if (value == null) {
            return "";
        }
        String normalized = value.trim();
        if (normalized.isEmpty()) {
            return "";
        }
        // Short-answer values may use comma in scan results and dot in answer key.
        if (looksNumeric(normalized)) {
            normalized = normalized.replace(',', '.');
        }
        return normalized.toUpperCase(Locale.ROOT);
    }

    private String toReviewValue(String value) {
        if (value == null) {
            return "";
        }
        String normalized = value.trim();
        if (normalized.isEmpty()) {
            return "";
        }
        if (looksNumeric(normalized)) {
            return normalized.replace('.', ',');
        }
        return normalized.toUpperCase(Locale.ROOT);
    }

    private boolean looksNumeric(String value) {
        boolean hasDigit = false;
        for (int i = 0; i < value.length(); i++) {
            char ch = value.charAt(i);
            if (Character.isDigit(ch)) {
                hasDigit = true;
                continue;
            }
            if (ch == '-' || ch == '+' || ch == '.' || ch == ',') {
                continue;
            }
            return false;
        }
        return hasDigit;
    }

    private List<String> parseCsvLine(String line) {
        List<String> columns = new ArrayList<>();
        if (line == null) {
            return columns;
        }

        StringBuilder current = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (ch == '"') {
                if (inQuotes && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    current.append('"');
                    i++;
                } else {
                    inQuotes = !inQuotes;
                }
                continue;
            }
            if (ch == ',' && !inQuotes) {
                columns.add(current.toString());
                current.setLength(0);
                continue;
            }
            current.append(ch);
        }
        columns.add(current.toString());
        return columns;
    }

    public static class AnswerKeyData {
        private final Map<String, String> byLabel = new LinkedHashMap<>();
        private final Map<Integer, String> byIndex = new HashMap<>();

        public Map<String, String> getByLabel() {
            return byLabel;
        }

        public Map<Integer, String> getByIndex() {
            return byIndex;
        }
    }

    public static class ComparisonResult {
        private final String fileName;
        private int comparedQuestions;
        private int correctAnswers;
        private int wrongAnswers;
        private int unmappedQuestions;
        private int ignoredMissingBoth;
        private final Map<String, String> mismatches = new LinkedHashMap<>();

        public ComparisonResult(String fileName) {
            this.fileName = fileName;
        }

        public String getFileName() {
            return fileName;
        }

        public int getComparedQuestions() {
            return comparedQuestions;
        }

        public int getCorrectAnswers() {
            return correctAnswers;
        }

        public int getWrongAnswers() {
            return wrongAnswers;
        }

        public int getUnmappedQuestions() {
            return unmappedQuestions;
        }

        public int getIgnoredMissingBoth() {
            return ignoredMissingBoth;
        }

        public Map<String, String> getMismatches() {
            return mismatches;
        }

        public double getScore() {
            return correctAnswers;
        }
    }
}


