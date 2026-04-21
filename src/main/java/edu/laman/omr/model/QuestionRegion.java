package edu.laman.omr.model;

import java.util.ArrayList;
import java.util.List;

/**
  * Represents a single question region with its answer bubbles.
 */
public class QuestionRegion {
    private int questionNumber;
    private int sectionIndex;
    private int sectionQuestionNumber;
    private int verticalGroupId;
    private int horizontalGroupId;
    private int groupedQuestionNumber;
    private String groupedQuestionSuffix;
    private List<Bubble> bubbles;

    public QuestionRegion(int questionNumber) {
        this(questionNumber, 1, questionNumber);
    }

    public QuestionRegion(int questionNumber, int sectionIndex, int sectionQuestionNumber) {
        this.questionNumber = questionNumber;
        this.sectionIndex = sectionIndex;
        this.sectionQuestionNumber = sectionQuestionNumber;
        this.verticalGroupId = 0;
        this.horizontalGroupId = 0;
        this.groupedQuestionNumber = 0;
        this.groupedQuestionSuffix = null;
        this.bubbles = new ArrayList<>();
    }

    public void addBubble(Bubble bubble) {
        bubbles.add(bubble);
    }

    // Getters and Setters
    public int getQuestionNumber() {
        return questionNumber;
    }

    public void setQuestionNumber(int questionNumber) {
        this.questionNumber = questionNumber;
    }

    public int getSectionIndex() {
        return sectionIndex;
    }

    public void setSectionIndex(int sectionIndex) {
        this.sectionIndex = sectionIndex;
    }

    public int getSectionQuestionNumber() {
        return sectionQuestionNumber;
    }

    public void setSectionQuestionNumber(int sectionQuestionNumber) {
        this.sectionQuestionNumber = sectionQuestionNumber;
    }

    public List<Bubble> getBubbles() {
        return bubbles;
    }

    public int getVerticalGroupId() {
        return verticalGroupId;
    }

    public void setVerticalGroupId(int verticalGroupId) {
        this.verticalGroupId = verticalGroupId;
    }

    public int getHorizontalGroupId() {
        return horizontalGroupId;
    }

    public void setHorizontalGroupId(int horizontalGroupId) {
        this.horizontalGroupId = horizontalGroupId;
    }

    public int getGroupedQuestionNumber() {
        return groupedQuestionNumber;
    }

    public void setGroupedQuestionNumber(int groupedQuestionNumber) {
        this.groupedQuestionNumber = groupedQuestionNumber;
    }

    public String getGroupedQuestionSuffix() {
        return groupedQuestionSuffix;
    }

    public void setGroupedQuestionSuffix(String groupedQuestionSuffix) {
        this.groupedQuestionSuffix = groupedQuestionSuffix;
    }

    public void setBubbles(List<Bubble> bubbles) {
        this.bubbles = bubbles;
    }

    @Override
    public String toString() {
        return "QuestionRegion{" +
                "question=" + questionNumber +
                ", section=" + sectionIndex +
                ", sectionQuestion=" + sectionQuestionNumber +
                ", verticalGroupId=" + verticalGroupId +
                ", horizontalGroupId=" + horizontalGroupId +
                ", groupedQuestionNumber=" + groupedQuestionNumber +
                ", groupedQuestionSuffix=" + groupedQuestionSuffix +
                ", bubbles=" + bubbles.size() +
                '}';
    }
}
