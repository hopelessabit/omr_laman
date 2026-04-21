package edu.laman.omr;

import java.util.*;
import java.util.logging.Logger;

/**
 * Interprets bubble fill scores and determines the final answer.
 * Decision logic:
 * - BLANK: All scores below absolute threshold
 * - MULTI: Multiple scores above threshold, close together
 * - A/B/C/D: One score clearly highest
 */
public class AnswerInterpreter {
    private static final Logger LOGGER = OMRLogging.getLogger(AnswerInterpreter.class);
    public static final String INVALID_SHORT = "INVALID_SHORT";
    public static final String DIAG_STRUCTURE_MISMATCH = "STRUCTURE_MISMATCH";
    public static final String DIAG_MULTI_MARK = "MULTI_MARK";
    public static final String DIAG_ILLEGAL_SYMBOL_POSITION = "ILLEGAL_SYMBOL_POSITION";
    public static final String DIAG_MISSING_MARK = "MISSING_MARK";
    public static final String DIAG_LEADING_ZERO = "LEADING_ZERO";
    private static final List<String> SHORT_SYMBOL_ORDER = Arrays.asList("-", ",", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9");
    
    // Absolute threshold: bubble must be at least this dark to be considered marked
    private double absoluteThreshold;
    
    // Margin threshold: must have this gap between highest and second-highest
    private double marginThreshold;
    private final Map<Integer, String> lastInvalidReasons;

    public AnswerInterpreter() {
        // Default thresholds - these should be calibrated with real data
        this.absoluteThreshold = 0.09;
        this.marginThreshold = 0.05;
        this.lastInvalidReasons = new HashMap<>();
    }

    public AnswerInterpreter(double absoluteThreshold, double marginThreshold) {
        this.absoluteThreshold = absoluteThreshold;
        this.marginThreshold = marginThreshold;
        this.lastInvalidReasons = new HashMap<>();
    }

    /**
     * Interpret the fill scores and return the answer.
     * 
     * @param scores Map of choice -> fill score (e.g., {"A": 0.25, "B": 0.12, "C": 0.08, "D": 0.05})
     * @return Answer: "A", "B", "C", "D", "BLANK", or "MULTI"
     */
    public String interpret(Map<String, Double> scores) {
        return interpretWithDiagnostics(scores).answer;
    }

    private InterpretationDecision interpretWithDiagnostics(Map<String, Double> scores) {
        if (scores == null || scores.isEmpty()) {
            LOGGER.fine("Interpret decision - BLANK (empty scores)");
            return InterpretationDecision.of("BLANK", null);
        }

        if (isShortAnswerScores(scores)) {
            return interpretShortAnswer(scores);
        }
        
        // Find highest and second-highest scores
        double highest = -1;
        double secondHighest = -1;
        String highestChoice = null;
        
        for (Map.Entry<String, Double> entry : scores.entrySet()) {
            double score = entry.getValue();
            if (score > highest) {
                secondHighest = highest;
                highest = score;
                highestChoice = entry.getKey();
            } else if (score > secondHighest) {
                secondHighest = score;
            }
        }
        
        // Apply decision logic
        // Check if highest is below absolute threshold
        if (highest < absoluteThreshold) {
            LOGGER.fine("Interpret decision - BLANK (highest=" + String.format("%.4f", highest)
                + ", threshold=" + String.format("%.4f", absoluteThreshold) + ")");
            return InterpretationDecision.of("BLANK", null);
        }
        
        // Check if there's a clear gap (margin)
        double margin = highest - secondHighest;
        if (margin < marginThreshold) {
            LOGGER.fine("Interpret decision - MULTI (margin=" + String.format("%.4f", margin)
                + ", threshold=" + String.format("%.4f", marginThreshold) + ")");
            return InterpretationDecision.of("MULTI", null);
        }
        
        // Single answer detected
        LOGGER.fine("Interpret decision - " + highestChoice + " (highest=" + String.format("%.4f", highest)
            + ", margin=" + String.format("%.4f", margin) + ")");
        return InterpretationDecision.of(highestChoice, null);
    }

    /**
     * Interpret all questions in a batch.
     */
    public Map<Integer, String> interpretAllQuestions(Map<Integer, Map<String, Double>> allScores) {
        LOGGER.info("Interpret all questions START - scoreSets=" + allScores.size());
        Map<Integer, String> answers = new HashMap<>();
        lastInvalidReasons.clear();
        
        for (Map.Entry<Integer, Map<String, Double>> entry : allScores.entrySet()) {
            int questionNum = entry.getKey();
            Map<String, Double> scores = entry.getValue();
            InterpretationDecision decision = interpretWithDiagnostics(scores);
            answers.put(questionNum, decision.answer);
            if (decision.diagnosticReason != null && !decision.diagnosticReason.trim().isEmpty()) {
                lastInvalidReasons.put(questionNum, decision.diagnosticReason);
            }
        }

        LOGGER.info("Interpret all questions END - answers=" + answers.size());
        
        return answers;
    }

    public Map<Integer, String> getLastInvalidReasons() {
        return new HashMap<>(lastInvalidReasons);
    }

    private boolean isShortAnswerScores(Map<String, Double> scores) {
        if (scores == null || scores.isEmpty()) {
            return false;
        }
        int shortKeyCount = 0;
        for (String key : scores.keySet()) {
            if (key != null && key.startsWith("C") && key.contains(":")) {
                shortKeyCount++;
            }
        }
        return shortKeyCount == scores.size();
    }

    private InterpretationDecision interpretShortAnswer(Map<String, Double> scores) {
        Map<Integer, Map<String, Double>> byColumn = new TreeMap<>();
        boolean malformedKey = false;

        for (Map.Entry<String, Double> entry : scores.entrySet()) {
            ParsedShortKey parsed = parseShortKey(entry.getKey());
            if (parsed == null) {
                malformedKey = true;
                continue;
            }
            byColumn.computeIfAbsent(parsed.column, k -> new HashMap<>()).put(parsed.symbol, entry.getValue());
        }

        String invalidReason = null;
        if (malformedKey || byColumn.size() != 4) {
            invalidReason = DIAG_STRUCTURE_MISMATCH;
        }

        StringBuilder raw = new StringBuilder();
        boolean seenAnyMarkedColumn = false;
        boolean seenBlankAfterMarkedColumn = false;
        int commaCount = 0;
        for (int col = 1; col <= 4; col++) {
            Map<String, Double> columnScores = byColumn.get(col);
            if (columnScores == null || columnScores.size() != SHORT_SYMBOL_ORDER.size()) {
                if (invalidReason == null) {
                    invalidReason = DIAG_STRUCTURE_MISMATCH;
                }
                continue;
            }

            List<String> marked = new ArrayList<>();
            String bestSymbol = null;
            double bestScore = Double.NEGATIVE_INFINITY;
            for (String symbol : SHORT_SYMBOL_ORDER) {
                double score = columnScores.getOrDefault(symbol, Double.NEGATIVE_INFINITY);
                if (score >= absoluteThreshold) {
                    marked.add(symbol);
                }
                if (score > bestScore) {
                    bestScore = score;
                    bestSymbol = symbol;
                }
            }

            String selectedSymbol = null;
            if (marked.isEmpty()) {
                if (seenAnyMarkedColumn) {
                    seenBlankAfterMarkedColumn = true;
                }
                continue;
            }

            if (!seenAnyMarkedColumn && col > 1 && invalidReason == null) {
                invalidReason = DIAG_MISSING_MARK;
            }
            if (seenBlankAfterMarkedColumn && invalidReason == null) {
                invalidReason = DIAG_MISSING_MARK;
            }
            seenAnyMarkedColumn = true;

            if (marked.size() > 1) {
                if (invalidReason == null) {
                    invalidReason = DIAG_MULTI_MARK;
                }
                selectedSymbol = bestMarkedSymbol(marked, columnScores);
            } else {
                selectedSymbol = marked.get(0);
            }

            if (selectedSymbol == null || !SHORT_SYMBOL_ORDER.contains(selectedSymbol)) {
                if (invalidReason == null) {
                    invalidReason = DIAG_STRUCTURE_MISMATCH;
                }
                continue;
            }

            if ("-".equals(selectedSymbol) && col != 1) {
                if (invalidReason == null) {
                    invalidReason = DIAG_ILLEGAL_SYMBOL_POSITION;
                }
            }
            if (",".equals(selectedSymbol)) {
                commaCount++;
                if (col != 2 && col != 3) {
                    if (invalidReason == null) {
                        invalidReason = DIAG_ILLEGAL_SYMBOL_POSITION;
                    }
                }
            }
            raw.append(selectedSymbol);
        }

        if (!seenAnyMarkedColumn && invalidReason == null) {
            invalidReason = DIAG_MISSING_MARK;
        }

        if (commaCount > 1 && invalidReason == null) {
            invalidReason = DIAG_ILLEGAL_SYMBOL_POSITION;
        }

        if (invalidReason == null && hasInvalidLeadingZero(raw.toString())) {
            invalidReason = DIAG_LEADING_ZERO;
        }

        if (invalidReason != null) {
            LOGGER.fine("Interpret short-answer decision - " + INVALID_SHORT + " (" + invalidReason + ")");
            return InterpretationDecision.of(INVALID_SHORT, invalidReason);
        }

        String rawValue = raw.toString();
        LOGGER.fine("Interpret short-answer decision - " + rawValue);
        return InterpretationDecision.of(rawValue, null);
    }

    private boolean hasInvalidLeadingZero(String rawValue) {
        if (rawValue == null || rawValue.isEmpty()) {
            return false;
        }

        String unsigned = rawValue.startsWith("-") ? rawValue.substring(1) : rawValue;
        if (unsigned.isEmpty()) {
            return false;
        }

        int commaIndex = unsigned.indexOf(',');
        String integerPart = commaIndex >= 0 ? unsigned.substring(0, commaIndex) : unsigned;
        return integerPart.length() > 1 && integerPart.startsWith("0");
    }

    private String bestMarkedSymbol(List<String> marked, Map<String, Double> columnScores) {
        String best = null;
        double bestScore = Double.NEGATIVE_INFINITY;
        for (String symbol : marked) {
            double score = columnScores.getOrDefault(symbol, Double.NEGATIVE_INFINITY);
            if (score > bestScore) {
                bestScore = score;
                best = symbol;
            }
        }
        return best;
    }

    private ParsedShortKey parseShortKey(String key) {
        if (key == null || !key.startsWith("C")) {
            return null;
        }
        int sep = key.indexOf(':');
        if (sep <= 1 || sep >= key.length() - 1) {
            return null;
        }
        try {
            int col = Integer.parseInt(key.substring(1, sep));
            String symbol = key.substring(sep + 1);
            return new ParsedShortKey(col, symbol);
        } catch (NumberFormatException e) {
            return null;
        }
    }

    private static class ParsedShortKey {
        final int column;
        final String symbol;

        ParsedShortKey(int column, String symbol) {
            this.column = column;
            this.symbol = symbol;
        }
    }

    private static class InterpretationDecision {
        final String answer;
        final String diagnosticReason;

        private InterpretationDecision(String answer, String diagnosticReason) {
            this.answer = answer;
            this.diagnosticReason = diagnosticReason;
        }

        static InterpretationDecision of(String answer, String diagnosticReason) {
            return new InterpretationDecision(answer, diagnosticReason);
        }
    }

    // Getters and setters for thresholds (useful for calibration)
    public double getAbsoluteThreshold() {
        return absoluteThreshold;
    }

    public void setAbsoluteThreshold(double threshold) {
        this.absoluteThreshold = threshold;
        LOGGER.info("Interpreter threshold updated - absolute=" + threshold);
    }

    public double getMarginThreshold() {
        return marginThreshold;
    }

    public void setMarginThreshold(double threshold) {
        this.marginThreshold = threshold;
        LOGGER.info("Interpreter threshold updated - margin=" + threshold);
    }

    @Override
    public String toString() {
        return "AnswerInterpreter{" +
                "absoluteThreshold=" + String.format("%.3f", absoluteThreshold) +
                ", marginThreshold=" + String.format("%.3f", marginThreshold) +
                '}';
    }
}

