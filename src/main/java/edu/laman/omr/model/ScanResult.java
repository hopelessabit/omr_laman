package edu.laman.omr.model;

import java.util.HashMap;
import java.util.Map;

/**
 * Result of scanning a single answer sheet.
 * Contains detected answers, fill scores, and debug information.
 */
public class ScanResult {
    private String fileName;
    private Map<Integer, String> answers;  // Q# -> A/B/C/D/BLANK/MULTI
    private Map<Integer, Map<String, Double>> scores;  // Q# -> {A: score, B: score, ...}
    private Map<Integer, String> answerDiagnostics; // Q# -> diagnostic reason (for example INVALID_SHORT taxonomy)
    private Map<Integer, String> questionLabels; // Q# -> Sx-Qy[-Suffix]
    private boolean successful;
    private String errorMessage;

    public ScanResult(String fileName) {
        this.fileName = fileName;
        this.answers = new HashMap<>();
        this.scores = new HashMap<>();
        this.answerDiagnostics = new HashMap<>();
        this.questionLabels = new HashMap<>();
        this.successful = true;
        this.errorMessage = null;
    }

    public void addAnswer(int questionNumber, String answer) {
        answers.put(questionNumber, answer);
    }

    public void addScores(int questionNumber, Map<String, Double> questionScores) {
        scores.put(questionNumber, new HashMap<>(questionScores));
    }

    public void addAnswerDiagnostic(int questionNumber, String diagnostic) {
        if (diagnostic == null || diagnostic.trim().isEmpty()) {
            answerDiagnostics.remove(questionNumber);
            return;
        }
        answerDiagnostics.put(questionNumber, diagnostic);
    }

    public void addQuestionLabel(int questionNumber, String label) {
        if (label == null || label.trim().isEmpty()) {
            questionLabels.remove(questionNumber);
            return;
        }
        questionLabels.put(questionNumber, label);
    }

    // Getters and Setters
    public String getFileName() {
        return fileName;
    }

    public Map<Integer, String> getAnswers() {
        return answers;
    }

    public Map<Integer, Map<String, Double>> getScores() {
        return scores;
    }

    public Map<Integer, String> getAnswerDiagnostics() {
        return answerDiagnostics;
    }

    public void setAnswerDiagnostics(Map<Integer, String> answerDiagnostics) {
        this.answerDiagnostics = answerDiagnostics != null ? new HashMap<>(answerDiagnostics) : new HashMap<>();
    }

    public Map<Integer, String> getQuestionLabels() {
        return questionLabels;
    }

    public String getQuestionLabel(int questionNumber) {
        return questionLabels.getOrDefault(questionNumber, "Q" + questionNumber);
    }

    public void setQuestionLabels(Map<Integer, String> questionLabels) {
        this.questionLabels = questionLabels != null ? new HashMap<>(questionLabels) : new HashMap<>();
    }

    public boolean isSuccessful() {
        return successful;
    }

    public void setSuccessful(boolean successful) {
        this.successful = successful;
    }

    public String getErrorMessage() {
        return errorMessage;
    }

    public void setErrorMessage(String errorMessage) {
        this.errorMessage = errorMessage;
        this.successful = false;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("ScanResult{").append("file='").append(fileName).append("'}\n");
        java.util.List<Integer> keys = new java.util.ArrayList<>(answers.keySet());
        java.util.Collections.sort(keys);
        for (int i = 0; i < keys.size(); i++) {
            int qNum = keys.get(i);
            String answer = answers.getOrDefault(qNum, "?");
            String label = getQuestionLabel(qNum);
            sb.append(label).append("=").append(answer).append(" ");
            if ((i + 1) % 10 == 0) sb.append("\n");
        }
        return sb.toString();
    }
}

