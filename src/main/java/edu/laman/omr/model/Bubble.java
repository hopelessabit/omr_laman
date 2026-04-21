package edu.laman.omr.model;

import org.opencv.core.Rect;

/**
 * Represents a single bubble (answer choice) on the answer sheet.
 */
public class Bubble {
    private int questionNumber;
    private String choice;  // A, B, C, D
    private Rect roi;       // Region of Interest
    private double fillScore;

    public Bubble(int questionNumber, String choice, Rect roi) {
        this.questionNumber = questionNumber;
        this.choice = choice;
        this.roi = roi;
        this.fillScore = 0.0;
    }

    // Getters and Setters
    public int getQuestionNumber() {
        return questionNumber;
    }

    public void setQuestionNumber(int questionNumber) {
        this.questionNumber = questionNumber;
    }

    public String getChoice() {
        return choice;
    }

    public void setChoice(String choice) {
        this.choice = choice;
    }

    public Rect getRoi() {
        return roi;
    }

    public void setRoi(Rect roi) {
        this.roi = roi;
    }

    public double getFillScore() {
        return fillScore;
    }

    public void setFillScore(double fillScore) {
        this.fillScore = fillScore;
    }

    @Override
    public String toString() {
        return "Bubble{" +
                "question=" + questionNumber +
                ", choice='" + choice + '\'' +
                ", fillScore=" + String.format("%.3f", fillScore) +
                '}';
    }
}

