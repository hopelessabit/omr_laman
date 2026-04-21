package edu.laman.omr;

import edu.laman.omr.model.Bubble;
import edu.laman.omr.model.QuestionRegion;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.logging.Logger;

/**
 * Defines the layout and bubble positions for the answer sheet.
 * Uses fixed coordinates for the normalized 2000x1400 canvas.
 * 
 * Sheet structure:
 * - 50 questions total
 * - 4 blocks of questions
 * - 4 choices per question (A, B, C, D)
 */
public class SheetLayout {
    private static final Logger LOGGER = OMRLogging.getLogger(SheetLayout.class);
    private static final int DEFAULT_TOTAL_BLOCKS = 4;
    private static final int DEFAULT_CHOICES_PER_QUESTION = 4;
    private static final int MAX_ROWS_PER_BLOCK = 13;
    private static final double RIGHT_BAND_MIN_RATIO = 0.70;
    private static final double MIN_SECTION_GAP = 70.0;
    private static final double GUIDE_DEDUP_TOLERANCE = 8.0;
    private static final double BOTTOM_CORNER_BAND_RATIO = 0.85;
    private static final double SIDE_CORNER_BAND_RATIO = 0.15;
    private static final double GROUP_SPLIT_GAP_RATIO = 1.65;
    private static final double HORIZONTAL_CLUSTER_TOLERANCE = 10.0;
    private static final double MIN_HORIZONTAL_BELOW_DELTA = 5.0;
    private static final List<String> SHORT_ANSWER_SYMBOLS = buildShortAnswerSymbols();
    private int pageWidth;
    private int pageHeight;
    
    // Bubble dimensions
    private int bubbleWidth;
    private int bubbleHeight;
    
    // Layout spacing
    private int rowGap;      // Vertical space between question rows
    private int choiceGap;   // Horizontal space between choices
    
    // Block starting positions [block0, block1, block2, block3]
    private int[] blockStartX;
    private int[] blockStartY;
    
    // Question range for each block
    private int[] blockQuestionStart;   // {1, 14, 27, 40}
    private int[] blockQuestionCount;   // {13, 13, 13, 11}
    
    // Offset from block start to first bubble
    private int bubbleOffsetX;
    private LayoutCalibrationDebug lastCalibrationDebug;

    public SheetLayout() {
        // Initialize for standard 2000x1400 canvas
        this.pageWidth = 2000;
        this.pageHeight = 1400;
        
        this.bubbleWidth = 24;
        this.bubbleHeight = 24;
        
        // These values should be calibrated based on actual sheet scan
        this.rowGap = 46;
        this.choiceGap = 85;
        
        // Block starting positions (these are estimates and should be adjusted)
        this.blockStartX = new int[]{120, 560, 1000, 1450};
        this.blockStartY = new int[]{500, 500, 500, 500};
        
        this.blockQuestionStart = new int[]{1, 14, 27, 40};
        this.blockQuestionCount = new int[]{13, 13, 13, 11};
        
        this.bubbleOffsetX = 60;
    }

    /**
     * Build all question regions for the sheet.
     * Returns a list of 50 QuestionRegion objects, each with 4 bubbles (A, B, C, D).
     */
    public List<QuestionRegion> buildLayout() {
        LOGGER.fine("Layout build START - page=" + pageWidth + "x" + pageHeight);
        List<QuestionRegion> questions = new ArrayList<>();

        // Process each block
        for (int block = 0; block < DEFAULT_TOTAL_BLOCKS; block++) {
            int blockX = blockStartX[block];
            int blockY = blockStartY[block];
            int startQNum = blockQuestionStart[block];
            int qCount = blockQuestionCount[block];

            // Process each question in the block
            for (int row = 0; row < qCount; row++) {
                int questionNum = startQNum + row;
                int questionY = blockY + (row * rowGap);

                QuestionRegion region = new QuestionRegion(questionNum, block + 1, row + 1);

                // Add 4 bubbles for A, B, C, D
                String[] choices = {"A", "B", "C", "D"};
                for (int choiceIdx = 0; choiceIdx < DEFAULT_CHOICES_PER_QUESTION; choiceIdx++) {
                    int bubbleX = blockX + bubbleOffsetX + (choiceIdx * choiceGap);
                    Rect bubbleRect = new Rect(bubbleX, questionY, bubbleWidth, bubbleHeight);

                    Bubble bubble = new Bubble(questionNum, choices[choiceIdx], bubbleRect);
                    region.addBubble(bubble);
                }

                questions.add(region);
            }
        }

        lastCalibrationDebug = toDebugCalibration(defaultCalibration());
        LOGGER.info("Layout build END - totalQuestions=" + questions.size());

        return questions;
    }

    /**
     * Build layout using warped candidate centers as row/column guides.
     * Falls back to fixed layout when guides are insufficient.
     */
    public List<QuestionRegion> buildLayoutFromGuides(List<Point> warpedCandidateCenters) {
        LayoutCalibration calibration = calibrateFromGuides(warpedCandidateCenters);
        if (calibration == null) {
            LOGGER.warning("Layout calibration from guides failed - fallback to fixed layout");
            return buildLayout();
        }

        lastCalibrationDebug = toDebugCalibration(calibration);
        LOGGER.info("Layout calibration from guides - rowGuidesUsed=" + calibration.rowGuidesUsed
            + ", colGuidesUsed=" + calibration.columnGuidesUsed
            + ", sections=" + calibration.sections.size());
        return buildLayoutFromCalibration(calibration);
    }

    /**
     * Build layout from independent answer groups produced by candidate grouping.
     * Each group has its own vertical (row) and horizontal (choice) candidate centers.
     */
    public List<QuestionRegion> buildLayoutFromAnswerGroups(List<SectionGroup> sectionGroups) {
        LayoutCalibration calibration = calibrateFromAnswerGroups(sectionGroups);
        if (calibration == null) {
            LOGGER.warning("Layout calibration from answer groups failed - fallback to fixed layout");
            return buildLayout();
        }

        lastCalibrationDebug = toDebugCalibration(calibration);
        LOGGER.info("Layout calibration from answer groups - sections=" + calibration.sections.size());
        return buildLayoutFromCalibration(calibration);
    }

    public LayoutCalibrationDebug getLastCalibrationDebug() {
        if (lastCalibrationDebug == null) {
            lastCalibrationDebug = toDebugCalibration(defaultCalibration());
        }
        return lastCalibrationDebug;
    }

    private LayoutCalibrationDebug toDebugCalibration(LayoutCalibration calibration) {
        List<Integer> rowCopy = new ArrayList<>();
        List<List<Integer>> columnCopy = new ArrayList<>();
        List<SectionGuideDebug> sectionCopy = new ArrayList<>();

        for (GuideSection section : calibration.sections) {
            rowCopy.addAll(section.rowYs);
            for (List<Integer> block : section.blockChoiceXs) {
                columnCopy.add(new ArrayList<>(block));
            }
            sectionCopy.add(new SectionGuideDebug(
                section.type,
                new ArrayList<>(section.rowYs),
                deepCopy(section.blockChoiceXs),
                deepCopyString(section.blockChoiceLabels),
                deepCopy(section.blockRowYs),
                new ArrayList<>(section.verticalCandidates),
                new ArrayList<>(section.horizontalCandidates)
            ));
        }

        return new LayoutCalibrationDebug(rowCopy, columnCopy, sectionCopy, calibration.rowGuidesUsed, calibration.columnGuidesUsed);
    }

    private LayoutCalibration calibrateFromAnswerGroups(List<SectionGroup> sectionGroups) {
        LayoutCalibration fallback = defaultCalibration();
        if (sectionGroups == null || sectionGroups.isEmpty()) {
            return fallback;
        }

        List<GuideSection> sections = new ArrayList<>();
        for (int sectionIndex = 0; sectionIndex < sectionGroups.size(); sectionIndex++) {
            SectionGroup group = sectionGroups.get(sectionIndex);
            if (group == null) {
                continue;
            }

            if (group.verticalCandidateGroups.isEmpty() || group.horizontalCandidateGroups.isEmpty()) {
                continue;
            }

            SectionGroupType groupType = group.getType();
            if (groupType == SectionGroupType.SHORT_ANSWER) {
                GuideSection shortAnswerSection = buildShortAnswerGuideSection(group);
                if (shortAnswerSection != null) {
                    sections.add(shortAnswerSection);
                }
                continue;
            }

            List<GroupPoint> sortedVerticalGroups = new ArrayList<>(group.verticalCandidateGroups);
            if (group.horizontalCandidateGroups.size() == 1 && sortedVerticalGroups.size() > 1) {
                // For one-horizontal multi-vertical sections, complete higher-index vertical group first.
                sortedVerticalGroups.sort((left, right) -> Integer.compare(right.groupId, left.groupId));
            } else {
                sortedVerticalGroups.sort(Comparator.comparingDouble(verticalGroup -> meanPointY(verticalGroup.points)));
            }

            List<Integer> rowCenters = new ArrayList<>();
            List<Integer> rowVerticalGroupIds = new ArrayList<>();
            for (GroupPoint verticalGroup : sortedVerticalGroups) {
                if (verticalGroup == null || verticalGroup.points == null || verticalGroup.points.isEmpty()) {
                    continue;
                }
                List<Integer> groupRows = toRoundedUniqueY(verticalGroup.points);
                for (Integer rowY : groupRows) {
                    rowCenters.add(rowY);
                    rowVerticalGroupIds.add(verticalGroup.groupId);
                }
            }
            if (rowCenters.size() < 2) {
                continue;
            }

            SectionType sectionType = toLayoutSectionType(groupType);
            List<GroupPoint> sortedHorizontalGroups = new ArrayList<>(group.horizontalCandidateGroups);
            sortedHorizontalGroups.sort(Comparator.comparingDouble(horizontalGroup -> meanPointX(horizontalGroup.points)));

            List<List<Integer>> blockChoiceXs = new ArrayList<>();
            List<List<Integer>> blockRows = new ArrayList<>();
            List<List<String>> blockLabels = new ArrayList<>();
            List<Integer> blockHorizontalGroupIds = new ArrayList<>();
            List<Point> horizontalRefs = new ArrayList<>();

            for (GroupPoint horizontalGroup : sortedHorizontalGroups) {
                if (horizontalGroup == null || horizontalGroup.points == null || horizontalGroup.points.isEmpty()) {
                    continue;
                }

                List<Integer> choiceCenters = toChoiceCentersFromHorizontalGroup(horizontalGroup, groupType);
                if (choiceCenters.isEmpty()) {
                    LOGGER.warning("Dropping horizontal block in section " + (sectionIndex + 1)
                        + " (groupId=" + horizontalGroup.groupId + ") - invalid centers for " + groupType);
                    continue;
                }

                blockChoiceXs.add(new ArrayList<>(choiceCenters));
                blockRows.add(new ArrayList<>(rowCenters));
                blockLabels.add(choiceLabelsForType(sectionType, choiceCenters.size()));
                blockHorizontalGroupIds.add(horizontalGroup.groupId);
                horizontalRefs.addAll(horizontalGroup.points);
            }

            if (blockChoiceXs.isEmpty()) {
                continue;
            }

            sections.add(new GuideSection(
                sectionType,
                new ArrayList<>(rowCenters),
                blockChoiceXs,
                blockLabels,
                blockRows,
                rowVerticalGroupIds,
                blockHorizontalGroupIds,
                flattenGroupPoints(group.verticalCandidateGroups),
                horizontalRefs
            ));
        }

        if (sections.isEmpty()) {
            return fallback;
        }

        sections.sort(Comparator.comparingDouble(section -> meanPointY(section.verticalCandidates)));
        return new LayoutCalibration(sections, true, true);
    }

    private GuideSection buildShortAnswerGuideSection(SectionGroup group) {
        if (group == null || group.verticalCandidateGroups == null || group.verticalCandidateGroups.isEmpty()
            || group.horizontalCandidateGroups == null || group.horizontalCandidateGroups.isEmpty()) {
            return null;
        }

        List<GroupPoint> verticalGroups = new ArrayList<>(group.verticalCandidateGroups);
        verticalGroups.sort(Comparator.comparingDouble(verticalGroup -> meanPointY(verticalGroup.points)));

        GroupPoint bestVertical = null;
        int bestDistance = Integer.MAX_VALUE;
        for (GroupPoint verticalGroup : verticalGroups) {
            if (verticalGroup == null || verticalGroup.points == null || verticalGroup.points.isEmpty()) {
                continue;
            }
            int rowCount = toRoundedUniqueY(verticalGroup.points).size();
            int distanceToExpected = Math.abs(rowCount - SHORT_ANSWER_SYMBOLS.size());
            if (bestVertical == null || distanceToExpected < bestDistance) {
                bestVertical = verticalGroup;
                bestDistance = distanceToExpected;
            }
        }
        if (bestVertical == null) {
            return null;
        }

        List<Integer> rowCenters = toRoundedUniqueY(bestVertical.points);
        Collections.sort(rowCenters);
        List<Integer> rowVerticalGroupIds = new ArrayList<>();
        for (int i = 0; i < rowCenters.size(); i++) {
            rowVerticalGroupIds.add(bestVertical.groupId);
        }

        List<GroupPoint> sortedHorizontalGroups = new ArrayList<>(group.horizontalCandidateGroups);
        sortedHorizontalGroups.sort(Comparator.comparingDouble(horizontalGroup -> meanPointX(horizontalGroup.points)));

        List<List<Integer>> blockChoiceXs = new ArrayList<>();
        List<List<Integer>> blockRows = new ArrayList<>();
        List<List<String>> blockLabels = new ArrayList<>();
        List<Integer> blockHorizontalGroupIds = new ArrayList<>();
        List<Double> blockRowSlopes = new ArrayList<>();
        List<Double> blockRowReferenceXs = new ArrayList<>();
        List<Point> horizontalRefs = new ArrayList<>();
        double verticalReferenceX = meanPointX(bestVertical.points);

        for (int blockIndex = 0; blockIndex < sortedHorizontalGroups.size(); blockIndex++) {
            GroupPoint horizontalGroup = sortedHorizontalGroups.get(blockIndex);
            if (horizontalGroup == null || horizontalGroup.points == null || horizontalGroup.points.isEmpty()) {
                continue;
            }

            List<Integer> choiceCenters = toRoundedUniqueX(horizontalGroup.points);
            Collections.sort(choiceCenters);
            if (choiceCenters.isEmpty()) {
                continue;
            }

            blockChoiceXs.add(new ArrayList<>(choiceCenters));
            blockRows.add(new ArrayList<>(rowCenters));
            blockLabels.add(choiceLabelsForType(SectionType.SHORT_ANSWER, choiceCenters.size()));
            blockHorizontalGroupIds.add(horizontalGroup.groupId);
            blockRowSlopes.add(clampSlope(estimateHorizontalSlope(horizontalGroup.points)));
            blockRowReferenceXs.add(verticalReferenceX);
            horizontalRefs.addAll(horizontalGroup.points);
        }

        if (blockChoiceXs.isEmpty()) {
            return null;
        }

        return new GuideSection(
            SectionType.SHORT_ANSWER,
            new ArrayList<>(rowCenters),
            blockChoiceXs,
            blockLabels,
            blockRows,
            rowVerticalGroupIds,
            blockHorizontalGroupIds,
            blockRowSlopes,
            blockRowReferenceXs,
            new ArrayList<>(bestVertical.points),
            horizontalRefs
        );
    }

    private double estimateHorizontalSlope(List<Point> points) {
        if (points == null || points.size() < 2) {
            return 0.0;
        }

        double sumX = 0.0;
        double sumY = 0.0;
        double sumXX = 0.0;
        double sumXY = 0.0;
        int n = 0;
        for (Point p : points) {
            if (p == null) {
                continue;
            }
            sumX += p.x;
            sumY += p.y;
            sumXX += p.x * p.x;
            sumXY += p.x * p.y;
            n++;
        }
        if (n < 2) {
            return 0.0;
        }

        double denominator = (n * sumXX) - (sumX * sumX);
        if (Math.abs(denominator) < 1e-6) {
            return 0.0;
        }
        return ((n * sumXY) - (sumX * sumY)) / denominator;
    }

    private double clampSlope(double slope) {
        // Guard against noisy candidates creating unrealistic tilt.
        double maxAbsSlope = 0.25;
        if (slope > maxAbsSlope) {
            return maxAbsSlope;
        }
        if (slope < -maxAbsSlope) {
            return -maxAbsSlope;
        }
        return slope;
    }

    private List<Integer> toChoiceCentersFromHorizontalGroup(GroupPoint horizontalGroup, SectionGroupType groupType) {
        List<Double> centers = new ArrayList<>();
        if (horizontalGroup == null || horizontalGroup.points == null || horizontalGroup.points.isEmpty()) {
            return new ArrayList<>();
        }

        for (Point p : horizontalGroup.points) {
            centers.add(p.x);
        }

        List<Integer> rounded = toRoundedUnique(uniqueSorted(centers, GUIDE_DEDUP_TOLERANCE));
        if (rounded.size() < 2) {
            return new ArrayList<>();
        }

        if (groupType == SectionGroupType.TRUE_FALSE && rounded.size() != 2) {
            return new ArrayList<>();
        }

        return rounded;
    }

    private SectionType toLayoutSectionType(SectionGroupType groupType) {
        if (groupType == SectionGroupType.TRUE_FALSE) {
            return SectionType.TRUE_FALSE;
        }
        if (groupType == SectionGroupType.SHORT_ANSWER) {
            return SectionType.SHORT_ANSWER;
        }
        return SectionType.MULTIPLE_CHOICE;
    }

    private List<Point> flattenGroupPoints(List<GroupPoint> groups) {
        List<Point> flattened = new ArrayList<>();
        for (GroupPoint group : groups) {
            if (group == null || group.points == null) {
                continue;
            }
            flattened.addAll(group.points);
        }
        return flattened;
    }

    private LayoutCalibration defaultCalibration() {
        List<List<Integer>> defaultChoiceXs = defaultBlockChoiceXs();
        List<List<String>> defaultLabels = new ArrayList<>();
        List<List<Integer>> defaultBlockRows = new ArrayList<>();
        List<Integer> defaultRows = defaultRowYs();
        for (List<Integer> xs : defaultChoiceXs) {
            defaultLabels.add(choiceLabelsForType(SectionType.MULTIPLE_CHOICE, xs.size()));
            defaultBlockRows.add(new ArrayList<>(defaultRows));
        }
        List<GuideSection> sections = new ArrayList<>();
        sections.add(new GuideSection(
            SectionType.MULTIPLE_CHOICE,
            defaultRows,
            defaultChoiceXs,
            defaultLabels,
            defaultBlockRows,
            new ArrayList<>(),
            new ArrayList<>(),
            new ArrayList<>(),
            new ArrayList<>()
        ));
        return new LayoutCalibration(sections, false, false);
    }

    private List<QuestionRegion> buildLayoutFromCalibration(LayoutCalibration calibration) {
        List<QuestionRegion> questions = new ArrayList<>();
        int questionNum = 1;

        for (int sectionIndex = 0; sectionIndex < calibration.sections.size(); sectionIndex++) {
            GuideSection section = calibration.sections.get(sectionIndex);
            int sectionQuestionNum = 1;
            int groupedQuestionNum = 1;
            boolean trueFalseSection = section.type == SectionType.TRUE_FALSE;

            if (section.type == SectionType.SHORT_ANSWER) {
                questionNum = appendShortAnswerQuestions(questions, section, sectionIndex, questionNum);
                continue;
            }

            boolean multiVerticalSection = hasMultipleVerticalGroups(section.rowVerticalGroupIds);
            if (multiVerticalSection) {
                List<Integer> orderedVerticalGroupIds = orderedVerticalGroupIds(section.rowVerticalGroupIds);
                for (Integer verticalGroupId : orderedVerticalGroupIds) {
                    for (int block = 0; block < section.blockChoiceXs.size(); block++) {
                        List<Integer> choiceXs = section.blockChoiceXs.get(block);
                        List<String> choiceLabels = section.blockChoiceLabels.get(block);
                        List<Integer> rowYs = section.blockRowYs.get(block);
                        List<Integer> orderedRowIndices = orderedRowIndicesForVerticalGroup(section, rowYs, verticalGroupId);

                        for (Integer rowIndex : orderedRowIndices) {
                            int questionY = rowYs.get(rowIndex);
                            int horizontalGroupId = block < section.blockHorizontalGroupIds.size()
                                ? section.blockHorizontalGroupIds.get(block)
                                : 0;
                            QuestionRegion region = new QuestionRegion(questionNum, sectionIndex + 1, sectionQuestionNum);
                            region.setVerticalGroupId(verticalGroupId);
                            region.setHorizontalGroupId(horizontalGroupId);
                            if (trueFalseSection) {
                                int groupedOffset = orderedRowIndices.indexOf(rowIndex);
                                region.setGroupedQuestionNumber(groupedQuestionNum);
                                region.setGroupedQuestionSuffix(suffixFromIndex(groupedOffset));
                            }
                            for (int choiceIdx = 0; choiceIdx < choiceXs.size(); choiceIdx++) {
                                int bubbleCenterX = choiceXs.get(choiceIdx);
                                Rect bubbleRect = rectFromCenter(bubbleCenterX, questionY);
                                region.addBubble(new Bubble(questionNum, choiceLabels.get(choiceIdx), bubbleRect));
                            }
                            LOGGER.info("QUESTION_LAYOUT " + formatQuestionDebugLabel(region));
                            questions.add(region);
                            questionNum++;
                            sectionQuestionNum++;
                        }
                        if (trueFalseSection && !orderedRowIndices.isEmpty()) {
                            groupedQuestionNum++;
                        }
                    }
                }
                continue;
            }

            // Single-vertical sections: vertical (row) order first inside each block.
            for (int block = 0; block < section.blockChoiceXs.size(); block++) {
                List<Integer> choiceXs = section.blockChoiceXs.get(block);
                List<String> choiceLabels = section.blockChoiceLabels.get(block);
                List<Integer> rowYs = section.blockRowYs.get(block);
                List<Integer> orderedRowIndices = orderedRowIndicesByY(rowYs);

                for (Integer rowIndex : orderedRowIndices) {
                    int questionY = rowYs.get(rowIndex);
                    int verticalGroupId = rowIndex < section.rowVerticalGroupIds.size()
                        ? section.rowVerticalGroupIds.get(rowIndex)
                        : 0;
                    int horizontalGroupId = block < section.blockHorizontalGroupIds.size()
                        ? section.blockHorizontalGroupIds.get(block)
                        : 0;
                    QuestionRegion region = new QuestionRegion(questionNum, sectionIndex + 1, sectionQuestionNum);
                    region.setVerticalGroupId(verticalGroupId);
                    region.setHorizontalGroupId(horizontalGroupId);
                    if (trueFalseSection) {
                        int groupedOffset = orderedRowIndices.indexOf(rowIndex);
                        region.setGroupedQuestionNumber(groupedQuestionNum);
                        region.setGroupedQuestionSuffix(suffixFromIndex(groupedOffset));
                    }
                    for (int choiceIdx = 0; choiceIdx < choiceXs.size(); choiceIdx++) {
                        int bubbleCenterX = choiceXs.get(choiceIdx);
                        Rect bubbleRect = rectFromCenter(bubbleCenterX, questionY);
                        region.addBubble(new Bubble(questionNum, choiceLabels.get(choiceIdx), bubbleRect));
                    }
                    LOGGER.info("QUESTION_LAYOUT " + formatQuestionDebugLabel(region));
                    questions.add(region);
                    questionNum++;
                    sectionQuestionNum++;
                }
                if (trueFalseSection && !orderedRowIndices.isEmpty()) {
                    groupedQuestionNum++;
                }
            }
        }
        LOGGER.info("Layout build END (guide-calibrated) - totalQuestions=" + questions.size());
        return questions;
    }

    private int appendShortAnswerQuestions(List<QuestionRegion> questions,
                                           GuideSection section,
                                           int sectionIndex,
                                           int startQuestionNum) {
        int questionNum = startQuestionNum;
        int sectionQuestionNum = 1;

        for (int block = 0; block < section.blockChoiceXs.size(); block++) {
            List<Integer> choiceXs = section.blockChoiceXs.get(block);
            List<Integer> rowYs = block < section.blockRowYs.size()
                ? section.blockRowYs.get(block)
                : section.rowYs;
            List<Integer> orderedRowIndices = orderedRowIndicesByY(rowYs);

            int verticalGroupId = !section.rowVerticalGroupIds.isEmpty()
                ? section.rowVerticalGroupIds.get(0)
                : 0;
            int horizontalGroupId = block < section.blockHorizontalGroupIds.size()
                ? section.blockHorizontalGroupIds.get(block)
                : 0;

            QuestionRegion region = new QuestionRegion(questionNum, sectionIndex + 1, sectionQuestionNum);
            region.setVerticalGroupId(verticalGroupId);
            region.setHorizontalGroupId(horizontalGroupId);
            region.setGroupedQuestionNumber(sectionQuestionNum);
            region.setGroupedQuestionSuffix(null);

            for (int colIndex = 0; colIndex < choiceXs.size(); colIndex++) {
                int bubbleCenterX = choiceXs.get(colIndex);
                for (int rowPosition = 0; rowPosition < orderedRowIndices.size(); rowPosition++) {
                    int rowIndex = orderedRowIndices.get(rowPosition);
                    int questionY = rowYs.get(rowIndex);
                    String symbol = shortAnswerSymbolAtRow(rowPosition);
                    String bubbleChoice = "C" + (colIndex + 1) + ":" + symbol;
                    // Keep bubble center exactly at guide intersection (choiceX, rowY).
                    Rect bubbleRect = rectFromCenter(bubbleCenterX, questionY);
                    region.addBubble(new Bubble(questionNum, bubbleChoice, bubbleRect));
                }
            }

            LOGGER.info("QUESTION_LAYOUT " + formatQuestionDebugLabel(region));
            questions.add(region);
            questionNum++;
            sectionQuestionNum++;
        }

        return questionNum;
    }

    private int adjustYByRowSlope(int baseY, int bubbleCenterX, double rowSlope, double rowRefX) {
        if (Math.abs(rowSlope) < 1e-6) {
            return baseY;
        }
        int shifted = (int) Math.round(baseY + rowSlope * (bubbleCenterX - rowRefX));
        return Math.max(0, Math.min(pageHeight - 1, shifted));
    }

    private double meanInt(List<Integer> values) {
        if (values == null || values.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (Integer value : values) {
            if (value != null) {
                sum += value;
            }
        }
        return sum / Math.max(1, values.size());
    }

    private List<Integer> orderedRowIndicesByY(List<Integer> rowYs) {
        List<Integer> rowIndices = new ArrayList<>();
        for (int i = 0; i < rowYs.size(); i++) {
            rowIndices.add(i);
        }
        rowIndices.sort(Comparator.comparingInt(rowYs::get));
        return rowIndices;
    }

    private List<Integer> orderedVerticalGroupIds(List<Integer> rowVerticalGroupIds) {
        List<Integer> unique = new ArrayList<>();
        for (Integer id : rowVerticalGroupIds) {
            if (id == null || id <= 0 || unique.contains(id)) {
                continue;
            }
            unique.add(id);
        }
        unique.sort(Comparator.reverseOrder());
        return unique;
    }

    private List<Integer> orderedRowIndicesForVerticalGroup(GuideSection section, List<Integer> rowYs, int verticalGroupId) {
        List<Integer> rowIndices = new ArrayList<>();
        for (int i = 0; i < rowYs.size(); i++) {
            if (verticalGroupIdAt(section, i) == verticalGroupId) {
                rowIndices.add(i);
            }
        }
        rowIndices.sort(Comparator.comparingInt(rowYs::get));
        return rowIndices;
    }

    private String suffixFromIndex(int index) {
        if (index < 0) {
            return "a";
        }
        return String.valueOf((char) ('a' + index));
    }

    private int verticalGroupIdAt(GuideSection section, int rowIndex) {
        if (rowIndex < 0 || rowIndex >= section.rowVerticalGroupIds.size()) {
            return 0;
        }
        return section.rowVerticalGroupIds.get(rowIndex);
    }

    private boolean hasMultipleVerticalGroups(List<Integer> rowVerticalGroupIds) {
        java.util.Set<Integer> unique = new java.util.HashSet<>();
        for (Integer id : rowVerticalGroupIds) {
            if (id != null && id > 0) {
                unique.add(id);
                if (unique.size() > 1) {
                    return true;
                }
            }
        }
        return false;
    }

    private LayoutCalibration calibrateFromGuides(List<Point> centers) {
        LayoutCalibration fallback = defaultCalibration();
        boolean rowGuidesUsed = false;
        boolean columnGuidesUsed = false;

        if (centers == null || centers.size() < 8) {
            return new LayoutCalibration(fallback.sections, rowGuidesUsed, columnGuidesUsed);
        }

        double cornerRadius = Math.max(40.0, Math.min(pageWidth, pageHeight) * 0.05);
        double rightBandMinX = pageWidth * RIGHT_BAND_MIN_RATIO;

        List<Double> rightYs = new ArrayList<>();
        List<Point> nonCornerPoints = new ArrayList<>();

        for (Point p : centers) {
            if (isNearAnyPageCorner(p, cornerRadius)) {
                continue;
            }
            nonCornerPoints.add(p);
            if (p.x >= rightBandMinX && p.y > 10 && p.y < pageHeight - 10) {
                rightYs.add(p.y);
            }
        }

        List<Double> uniqueRightYs = uniqueSorted(rightYs, GUIDE_DEDUP_TOLERANCE);
        List<List<Double>> rowSections = splitSectionsBySpacingGrowth(uniqueRightYs);
        if (rowSections.isEmpty()) {
            rowSections = splitSectionsByVerticalGap(uniqueRightYs);
        }

        List<HorizontalGuideCluster> horizontalClusters = extractHorizontalGuideClusters(nonCornerPoints, rightBandMinX);

        List<GuideSection> sections = new ArrayList<>();
        for (int sectionIndex = 0; sectionIndex < rowSections.size(); sectionIndex++) {
            List<Double> rowSection = rowSections.get(sectionIndex);
            if (rowSection.size() < 2) {
                continue;
            }

            List<Integer> rowCenters = toRoundedUnique(rowSection);
            rowGuidesUsed = true;

            double localGap = estimateMedianGap(rowSection, 6.0, 120.0);
            if (localGap <= 0) {
                localGap = rowGap;
            }
            double sectionBottomY = rowSection.get(rowSection.size() - 1);
            HorizontalGuideCluster belowHorizontal = findClosestHorizontalClusterBelow(horizontalClusters, sectionBottomY);
            double padY = Math.max(20.0, localGap * 0.75);
            double minY = rowSection.get(0) - padY;
            double maxY = rowSection.get(rowSection.size() - 1) + padY;
            double sectionBottomLimitY = belowHorizontal != null ? belowHorizontal.y : maxY;

            // Align step-6 layout with step-3/06 guide logic: vertical group + closest-below horizontal group = section zone.
            List<Double> sectionXs = belowHorizontal != null
                ? new ArrayList<>(belowHorizontal.xs)
                : new ArrayList<>();

            List<BlockGuide> blockGuides = deriveBlockGuides(sectionXs);
            if (!blockGuides.isEmpty()) {
                columnGuidesUsed = true;
            }

            if (blockGuides.isEmpty()) {
                // Per-section fallback: use default block centers with MC labels.
                List<List<Integer>> fallbackXs = defaultBlockChoiceXs();
                List<List<String>> fallbackLabels = new ArrayList<>();
                List<List<Integer>> fallbackBlockRows = new ArrayList<>();
                for (int i = 0; i < fallbackXs.size(); i++) {
                    fallbackLabels.add(choiceLabelsForType(SectionType.MULTIPLE_CHOICE, fallbackXs.get(i).size()));
                    fallbackBlockRows.add(new ArrayList<>(rowCenters));
                }
                sections.add(new GuideSection(
                    SectionType.MULTIPLE_CHOICE,
                    rowCenters,
                    fallbackXs,
                    fallbackLabels,
                    fallbackBlockRows,
                    new ArrayList<>(),
                    new ArrayList<>(),
                    new ArrayList<>(),
                    new ArrayList<>()
                ));
                continue;
            }

            List<List<Integer>> blockChoiceXs = new ArrayList<>();
            List<List<String>> blockChoiceLabels = new ArrayList<>();
            List<List<Integer>> blockRowYs = new ArrayList<>();
            SectionType sectionType = inferSectionType(blockGuides);
            for (BlockGuide blockGuide : blockGuides) {
                blockChoiceXs.add(blockGuide.choiceXs);
                blockChoiceLabels.add(choiceLabelsForType(sectionType, blockGuide.choiceXs.size()));
                // Keep each vertical group independent: use its own detected row centers directly.
                blockRowYs.add(new ArrayList<>(rowCenters));
            }
            sections.add(new GuideSection(sectionType, new ArrayList<>(rowCenters), blockChoiceXs, blockChoiceLabels, blockRowYs,
                new ArrayList<>(), new ArrayList<>(), new ArrayList<>(), new ArrayList<>()));
        }

        if (sections.isEmpty()) {
            return new LayoutCalibration(fallback.sections, rowGuidesUsed, columnGuidesUsed);
        }

        sections.sort(Comparator.comparingDouble(section -> section.rowYs.isEmpty() ? 0 : section.rowYs.get(0)));
        return new LayoutCalibration(sections, rowGuidesUsed, columnGuidesUsed);
    }

    private List<BlockGuide> deriveBlockGuides(List<Double> xCandidates) {
        List<Double> uniqueXs = uniqueSorted(xCandidates, GUIDE_DEDUP_TOLERANCE);
        if (uniqueXs.size() < 2) {
            return new ArrayList<>();
        }

        double splitGap = Math.max(95.0, choiceGap * 1.35);
        List<List<Double>> clusters = clusterByGap(uniqueXs, splitGap);
        if (clusters.size() <= 1) {
            clusters = clusterByGap(uniqueXs, Math.max(80.0, choiceGap * 1.15));
        }
        clusters.removeIf(cluster -> cluster.size() < 2);
        clusters.sort(Comparator.comparingDouble(this::mean));

        List<BlockGuide> blockGuides = new ArrayList<>();
        for (List<Double> cluster : clusters) {
            List<Integer> choiceXs = normalizeChoiceCenters(cluster);
            if (choiceXs.size() < 2) {
                continue;
            }
            blockGuides.add(new BlockGuide(choiceXs));
        }
        return blockGuides;
    }

    private List<Integer> normalizeChoiceCenters(List<Double> rawCluster) {
        List<Double> sorted = new ArrayList<>(rawCluster);
        Collections.sort(sorted);

        int targetCount = sorted.size() >= 4 ? 4 : 2;
        List<Integer> result = new ArrayList<>();

        if (sorted.size() == targetCount) {
            for (Double v : sorted) {
                result.add((int) Math.round(v));
            }
            return result;
        }

        if (sorted.size() > targetCount) {
            for (int i = 0; i < targetCount; i++) {
                double idx = i * (sorted.size() - 1.0) / Math.max(1, targetCount - 1);
                result.add((int) Math.round(sorted.get((int) Math.round(idx))));
            }
            return deduplicateCloseInts(result);
        }

        // Too few points: synthesize using measured center and default spacing.
        double center = mean(sorted);
        double start = center - ((targetCount - 1) * choiceGap / 2.0);
        for (int i = 0; i < targetCount; i++) {
            result.add((int) Math.round(start + i * choiceGap));
        }
        return result;
    }

    private List<Integer> deduplicateCloseInts(List<Integer> values) {
        Collections.sort(values);
        List<Integer> result = new ArrayList<>();
        for (Integer value : values) {
            if (result.isEmpty() || Math.abs(value - result.get(result.size() - 1)) > 4) {
                result.add(value);
            }
        }
        return result;
    }

    private SectionType inferSectionType(List<BlockGuide> blockGuides) {
        int tfLike = 0;
        int mcLike = 0;
        for (BlockGuide blockGuide : blockGuides) {
            if (blockGuide.choiceXs.size() <= 2) {
                tfLike++;
            } else {
                mcLike++;
            }
        }
        return tfLike > mcLike ? SectionType.TRUE_FALSE : SectionType.MULTIPLE_CHOICE;
    }

    private List<String> choiceLabelsForType(SectionType sectionType, int count) {
        List<String> labels = new ArrayList<>();
        if (sectionType == SectionType.TRUE_FALSE && count == 2) {
            labels.add("T");
            labels.add("F");
            return labels;
        }
        if (sectionType == SectionType.SHORT_ANSWER) {
            for (int i = 0; i < count; i++) {
                labels.add("C" + (i + 1));
            }
            return labels;
        }
        char label = 'A';
        for (int i = 0; i < count; i++) {
            labels.add(String.valueOf((char) (label + i)));
        }
        return labels;
    }

    private String shortAnswerSymbolAtRow(int rowPosition) {
        if (rowPosition < 0 || rowPosition >= SHORT_ANSWER_SYMBOLS.size()) {
            return "?";
        }
        return SHORT_ANSWER_SYMBOLS.get(rowPosition);
    }

    private static List<String> buildShortAnswerSymbols() {
        List<String> symbols = new ArrayList<>();
        symbols.add("-");
        symbols.add(",");
        for (int digit = 0; digit <= 9; digit++) {
            symbols.add(String.valueOf(digit));
        }
        return symbols;
    }

    private List<Integer> toRoundedUniqueX(List<Point> points) {
        List<Double> xs = new ArrayList<>();
        for (Point p : points) {
            xs.add(p.x);
        }
        return toRoundedUnique(uniqueSorted(xs, GUIDE_DEDUP_TOLERANCE));
    }

    private List<Integer> toRoundedUniqueY(List<Point> points) {
        List<Double> ys = new ArrayList<>();
        for (Point p : points) {
            ys.add(p.y);
        }
        return toRoundedUnique(uniqueSorted(ys, GUIDE_DEDUP_TOLERANCE));
    }

    private double meanPointY(List<Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (Point p : points) {
            sum += p.y;
        }
        return sum / points.size();
    }

    private double meanPointX(List<Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (Point p : points) {
            sum += p.x;
        }
        return sum / points.size();
    }

    private boolean isBottomCornerLike(Point p) {
        boolean inBottomBand = p.y >= pageHeight * BOTTOM_CORNER_BAND_RATIO;
        boolean inLeftEdge = p.x <= pageWidth * SIDE_CORNER_BAND_RATIO;
        boolean inRightEdge = p.x >= pageWidth * (1.0 - SIDE_CORNER_BAND_RATIO);
        return inBottomBand && (inLeftEdge || inRightEdge);
    }

    private List<Integer> buildRowsFromBottomAnchor(double anchorY, int rowCount, double localGap) {
        List<Integer> rows = new ArrayList<>();
        for (int i = 0; i < rowCount; i++) {
            int indexFromBottom = rowCount - 1 - i;
            int y = (int) Math.round(anchorY - indexFromBottom * localGap);
            rows.add(Math.max(0, Math.min(pageHeight - 1, y)));
        }
        return rows;
    }

    private List<Integer> mergeBlockRows(List<List<Integer>> blockRows) {
        LinkedHashSet<Integer> merged = new LinkedHashSet<>();
        for (List<Integer> rows : blockRows) {
            merged.addAll(rows);
        }
        List<Integer> result = new ArrayList<>(merged);
        Collections.sort(result);
        return result;
    }

    private List<List<Integer>> deepCopy(List<List<Integer>> source) {
        List<List<Integer>> copy = new ArrayList<>();
        for (List<Integer> row : source) {
            copy.add(new ArrayList<>(row));
        }
        return copy;
    }

    private List<List<String>> deepCopyString(List<List<String>> source) {
        List<List<String>> copy = new ArrayList<>();
        for (List<String> row : source) {
            copy.add(new ArrayList<>(row));
        }
        return copy;
    }

    private List<List<Double>> splitSectionsByVerticalGap(List<Double> sortedYs) {
        List<List<Double>> sections = new ArrayList<>();
        if (sortedYs.isEmpty()) {
            return sections;
        }
        List<Double> current = new ArrayList<>();
        current.add(sortedYs.get(0));
        for (int i = 1; i < sortedYs.size(); i++) {
            double prev = sortedYs.get(i - 1);
            double value = sortedYs.get(i);
            if (value - prev > Math.max(MIN_SECTION_GAP, rowGap * 1.8)) {
                sections.add(current);
                current = new ArrayList<>();
            }
            current.add(value);
        }
        sections.add(current);
        return sections;
    }

    private List<List<Double>> splitSectionsBySpacingGrowth(List<Double> sortedYs) {
        List<List<Double>> sections = new ArrayList<>();
        if (sortedYs.size() < 2) {
            if (!sortedYs.isEmpty()) {
                sections.add(new ArrayList<>(sortedYs));
            }
            return sections;
        }

        List<Double> current = new ArrayList<>();
        current.add(sortedYs.get(0));

        double prevGap = -1.0;
        for (int i = 1; i < sortedYs.size(); i++) {
            double value = sortedYs.get(i);
            double gap = value - sortedYs.get(i - 1);

            boolean split = false;
            if (prevGap > 0 && gap > prevGap * GROUP_SPLIT_GAP_RATIO && current.size() >= 2) {
                split = true;
            }

            if (split) {
                sections.add(current);
                current = new ArrayList<>();
            }

            current.add(value);
            prevGap = gap;
        }

        if (!current.isEmpty()) {
            sections.add(current);
        }
        return sections;
    }

    private List<HorizontalGuideCluster> extractHorizontalGuideClusters(List<Point> points, double rightBandMinX) {
        List<Point> horizontalCandidates = new ArrayList<>();
        for (Point p : points) {
            if (p.x >= rightBandMinX) {
                continue;
            }
            if (isBottomCornerLike(p)) {
                continue;
            }
            horizontalCandidates.add(p);
        }

        horizontalCandidates.sort(Comparator.comparingDouble(p -> p.y));

        List<HorizontalGuideCluster> result = new ArrayList<>();
        List<Point> current = new ArrayList<>();
        for (Point candidate : horizontalCandidates) {
            if (current.isEmpty()) {
                current.add(candidate);
                continue;
            }

            Point prev = current.get(current.size() - 1);
            if (Math.abs(candidate.y - prev.y) <= HORIZONTAL_CLUSTER_TOLERANCE) {
                current.add(candidate);
                continue;
            }

            HorizontalGuideCluster cluster = toHorizontalCluster(current);
            if (cluster != null) {
                result.add(cluster);
            }
            current = new ArrayList<>();
            current.add(candidate);
        }

        HorizontalGuideCluster tail = toHorizontalCluster(current);
        if (tail != null) {
            result.add(tail);
        }

        result.removeIf(cluster -> cluster.xs.size() < 2);
        result.sort(Comparator.comparingDouble(c -> c.y));
        return result;
    }

    private HorizontalGuideCluster toHorizontalCluster(List<Point> points) {
        if (points == null || points.size() < 2) {
            return null;
        }

        List<Double> xs = new ArrayList<>();
        double ySum = 0.0;
        for (Point p : points) {
            ySum += p.y;
            xs.add(p.x);
        }

        List<Double> uniqueXs = uniqueSorted(xs, GUIDE_DEDUP_TOLERANCE);
        if (uniqueXs.size() < 2) {
            return null;
        }

        return new HorizontalGuideCluster(ySum / points.size(), uniqueXs);
    }

    private HorizontalGuideCluster findClosestHorizontalClusterBelow(List<HorizontalGuideCluster> clusters, double minY) {
        HorizontalGuideCluster best = null;
        double bestDelta = Double.MAX_VALUE;
        for (HorizontalGuideCluster cluster : clusters) {
            double delta = cluster.y - minY;
            if (delta < MIN_HORIZONTAL_BELOW_DELTA) {
                continue;
            }
            if (delta < bestDelta) {
                best = cluster;
                bestDelta = delta;
            }
        }
        if (best != null) {
            return best;
        }

        // Keep per-group independence, but allow nearest fallback when no lower horizontal guide exists.
        for (HorizontalGuideCluster cluster : clusters) {
            double delta = Math.abs(cluster.y - minY);
            if (delta < bestDelta) {
                best = cluster;
                bestDelta = delta;
            }
        }
        return best;
    }

    private List<Integer> toRoundedUnique(List<Double> values) {
        LinkedHashSet<Integer> uniques = new LinkedHashSet<>();
        for (Double value : values) {
            uniques.add((int) Math.round(value));
        }
        return new ArrayList<>(uniques);
    }

    private List<Integer> defaultRowYs() {
        List<Integer> rowYs = new ArrayList<>();
        for (int i = 0; i < MAX_ROWS_PER_BLOCK; i++) {
            rowYs.add(blockStartY[0] + i * rowGap + bubbleHeight / 2);
        }
        return rowYs;
    }

    private List<List<Integer>> defaultBlockChoiceXs() {
        List<List<Integer>> result = new ArrayList<>();
        for (int block = 0; block < DEFAULT_TOTAL_BLOCKS; block++) {
            List<Integer> choiceXs = new ArrayList<>();
            for (int choice = 0; choice < DEFAULT_CHOICES_PER_QUESTION; choice++) {
                choiceXs.add(blockStartX[block] + bubbleOffsetX + choice * choiceGap + bubbleWidth / 2);
            }
            result.add(choiceXs);
        }
        return result;
    }

    private Rect rectFromCenter(int centerX, int centerY) {
        int x = centerX - bubbleWidth / 2;
        int y = centerY - bubbleHeight / 2;
        return new Rect(x, y, bubbleWidth, bubbleHeight);
    }

    private boolean isNearAnyPageCorner(Point p, double radius) {
        Point[] corners = {
            new Point(0, 0),
            new Point(pageWidth - 1, 0),
            new Point(pageWidth - 1, pageHeight - 1),
            new Point(0, pageHeight - 1)
        };
        for (Point c : corners) {
            double dx = p.x - c.x;
            double dy = p.y - c.y;
            if (Math.sqrt(dx * dx + dy * dy) <= radius) {
                return true;
            }
        }
        return false;
    }

    private List<Double> uniqueSorted(List<Double> values, double tolerance) {
        List<Double> sorted = new ArrayList<>(values);
        Collections.sort(sorted);
        List<Double> unique = new ArrayList<>();
        for (Double v : sorted) {
            if (unique.isEmpty() || Math.abs(v - unique.get(unique.size() - 1)) > tolerance) {
                unique.add(v);
            }
        }
        return unique;
    }

    private double estimateMedianGap(List<Double> sortedValues, double minGap, double maxGap) {
        List<Double> gaps = new ArrayList<>();
        for (int i = 1; i < sortedValues.size(); i++) {
            double gap = sortedValues.get(i) - sortedValues.get(i - 1);
            if (gap >= minGap && gap <= maxGap) {
                gaps.add(gap);
            }
        }
        if (gaps.isEmpty()) {
            return -1;
        }
        Collections.sort(gaps);
        return gaps.get(gaps.size() / 2);
    }

    private List<List<Double>> clusterByGap(List<Double> sortedValues, double splitGap) {
        List<List<Double>> clusters = new ArrayList<>();
        if (sortedValues.isEmpty()) {
            return clusters;
        }

        List<Double> current = new ArrayList<>();
        current.add(sortedValues.get(0));
        for (int i = 1; i < sortedValues.size(); i++) {
            double prev = sortedValues.get(i - 1);
            double value = sortedValues.get(i);
            if (value - prev > splitGap) {
                clusters.add(current);
                current = new ArrayList<>();
            }
            current.add(value);
        }
        clusters.add(current);
        return clusters;
    }

    private double mean(List<Double> values) {
        double sum = 0.0;
        for (double v : values) {
            sum += v;
        }
        return sum / Math.max(1, values.size());
    }

    private String clusterSizesToString(List<List<Double>> clusters) {
        List<Integer> sizes = new ArrayList<>();
        for (List<Double> cluster : clusters) {
            sizes.add(cluster.size());
        }
        return sizes.toString();
    }

    private String formatQuestionDebugLabel(QuestionRegion region) {
        if (region == null) {
            return "Q?";
        }
        if (region.getGroupedQuestionNumber() > 0) {
            String grouped = "q" + region.getGroupedQuestionNumber();
            if (region.getGroupedQuestionSuffix() != null && !region.getGroupedQuestionSuffix().trim().isEmpty()) {
                grouped = grouped + "-" + region.getGroupedQuestionSuffix();
            }
            if (region.getVerticalGroupId() > 0 && region.getHorizontalGroupId() > 0) {
                return grouped + " (V" + region.getVerticalGroupId() + ",H" + region.getHorizontalGroupId() + ")";
            }
            return grouped;
        }
        if (region.getSectionIndex() > 0 && region.getSectionQuestionNumber() > 0) {
            if (region.getVerticalGroupId() > 0 && region.getHorizontalGroupId() > 0) {
                return "S" + region.getSectionIndex() + "-Q" + region.getSectionQuestionNumber()
                    + " (V" + region.getVerticalGroupId() + ",H" + region.getHorizontalGroupId() + ")";
            }
            return "S" + region.getSectionIndex() + "-Q" + region.getSectionQuestionNumber();
        }
        return "Q" + region.getQuestionNumber();
    }

    private static class LayoutCalibration {
        List<GuideSection> sections;
        boolean rowGuidesUsed;
        boolean columnGuidesUsed;

        LayoutCalibration(List<GuideSection> sections,
                          boolean rowGuidesUsed,
                          boolean columnGuidesUsed) {
            this.sections = sections;
            this.rowGuidesUsed = rowGuidesUsed;
            this.columnGuidesUsed = columnGuidesUsed;
        }
    }

    private static class GuideSection {
        SectionType type;
        List<Integer> rowYs;
        List<List<Integer>> blockChoiceXs;
        List<List<String>> blockChoiceLabels;
        List<List<Integer>> blockRowYs;
        List<Integer> rowVerticalGroupIds;
        List<Integer> blockHorizontalGroupIds;
        List<Double> blockRowSlopes;
        List<Double> blockRowReferenceXs;
        List<Point> verticalCandidates;
        List<Point> horizontalCandidates;

        GuideSection(SectionType type,
                     List<Integer> rowYs,
                     List<List<Integer>> blockChoiceXs,
                     List<List<String>> blockChoiceLabels,
                     List<List<Integer>> blockRowYs,
                     List<Integer> rowVerticalGroupIds,
                     List<Integer> blockHorizontalGroupIds,
                     List<Double> blockRowSlopes,
                     List<Double> blockRowReferenceXs,
                     List<Point> verticalCandidates,
                     List<Point> horizontalCandidates) {
            this.type = type;
            this.rowYs = rowYs;
            this.blockChoiceXs = blockChoiceXs;
            this.blockChoiceLabels = blockChoiceLabels;
            this.blockRowYs = blockRowYs;
            this.rowVerticalGroupIds = rowVerticalGroupIds;
            this.blockHorizontalGroupIds = blockHorizontalGroupIds;
            this.blockRowSlopes = blockRowSlopes != null ? blockRowSlopes : new ArrayList<>();
            this.blockRowReferenceXs = blockRowReferenceXs != null ? blockRowReferenceXs : new ArrayList<>();
            this.verticalCandidates = verticalCandidates;
            this.horizontalCandidates = horizontalCandidates;
        }

        GuideSection(SectionType type,
                     List<Integer> rowYs,
                     List<List<Integer>> blockChoiceXs,
                     List<List<String>> blockChoiceLabels,
                     List<List<Integer>> blockRowYs,
                     List<Integer> rowVerticalGroupIds,
                     List<Integer> blockHorizontalGroupIds,
                     List<Point> verticalCandidates,
                     List<Point> horizontalCandidates) {
            this(
                type,
                rowYs,
                blockChoiceXs,
                blockChoiceLabels,
                blockRowYs,
                rowVerticalGroupIds,
                blockHorizontalGroupIds,
                new ArrayList<>(),
                new ArrayList<>(),
                verticalCandidates,
                horizontalCandidates
            );
        }
    }

    private static class BlockGuide {
        List<Integer> choiceXs;

        BlockGuide(List<Integer> choiceXs) {
            this.choiceXs = choiceXs;
        }
    }

    private static class HorizontalGuideCluster {
        double y;
        List<Double> xs;

        HorizontalGuideCluster(double y, List<Double> xs) {
            this.y = y;
            this.xs = xs;
        }
    }

    private enum SectionType {
        MULTIPLE_CHOICE,
        TRUE_FALSE,
        SHORT_ANSWER
    }

    public static class LayoutCalibrationDebug {
        private final List<Integer> rowYs;
        private final List<List<Integer>> blockChoiceXs;
        private final List<SectionGuideDebug> sections;
        private final boolean rowGuidesUsed;
        private final boolean columnGuidesUsed;

        LayoutCalibrationDebug(List<Integer> rowYs,
                               List<List<Integer>> blockChoiceXs,
                               List<SectionGuideDebug> sections,
                               boolean rowGuidesUsed,
                               boolean columnGuidesUsed) {
            this.rowYs = rowYs;
            this.blockChoiceXs = blockChoiceXs;
            this.sections = sections;
            this.rowGuidesUsed = rowGuidesUsed;
            this.columnGuidesUsed = columnGuidesUsed;
        }

        public List<Integer> getRowYs() {
            return new ArrayList<>(rowYs);
        }

        public List<List<Integer>> getBlockChoiceXs() {
            List<List<Integer>> copy = new ArrayList<>();
            for (List<Integer> block : blockChoiceXs) {
                copy.add(new ArrayList<>(block));
            }
            return copy;
        }

        public boolean isRowGuidesUsed() {
            return rowGuidesUsed;
        }

        public boolean isColumnGuidesUsed() {
            return columnGuidesUsed;
        }

        public List<SectionGuideDebug> getSections() {
            List<SectionGuideDebug> copy = new ArrayList<>();
            for (SectionGuideDebug section : sections) {
                List<List<Integer>> blockXsCopy = new ArrayList<>();
                for (List<Integer> block : section.getBlockChoiceXs()) {
                    blockXsCopy.add(new ArrayList<>(block));
                }

                List<List<String>> blockLabelsCopy = new ArrayList<>();
                for (List<String> labels : section.getBlockChoiceLabels()) {
                    blockLabelsCopy.add(new ArrayList<>(labels));
                }

                List<List<Integer>> blockRowsCopy = new ArrayList<>();
                for (List<Integer> rows : section.getBlockRowYs()) {
                    blockRowsCopy.add(new ArrayList<>(rows));
                }

                copy.add(new SectionGuideDebug(
                    section.getType(),
                    new ArrayList<>(section.getRowYs()),
                    blockXsCopy,
                    blockLabelsCopy,
                    blockRowsCopy,
                    section.getVerticalCandidates(),
                    section.getHorizontalCandidates()
                ));
            }
            return copy;
        }
    }

    public static class SectionGuideDebug {
        private final String type;
        private final List<Integer> rowYs;
        private final List<List<Integer>> blockChoiceXs;
        private final List<List<String>> blockChoiceLabels;
        private final List<List<Integer>> blockRowYs;
        private final List<Point> verticalCandidates;
        private final List<Point> horizontalCandidates;

        SectionGuideDebug(String type,
                          List<Integer> rowYs,
                          List<List<Integer>> blockChoiceXs,
                          List<List<String>> blockChoiceLabels,
                          List<List<Integer>> blockRowYs,
                          List<Point> verticalCandidates,
                          List<Point> horizontalCandidates) {
            this.type = type;
            this.rowYs = rowYs;
            this.blockChoiceXs = blockChoiceXs;
            this.blockChoiceLabels = blockChoiceLabels;
            this.blockRowYs = blockRowYs;
            this.verticalCandidates = verticalCandidates;
            this.horizontalCandidates = horizontalCandidates;
        }

        SectionGuideDebug(SectionType type,
                          List<Integer> rowYs,
                          List<List<Integer>> blockChoiceXs,
                          List<List<String>> blockChoiceLabels,
                          List<List<Integer>> blockRowYs,
                          List<Point> verticalCandidates,
                          List<Point> horizontalCandidates) {
            this(type.name(), rowYs, blockChoiceXs, blockChoiceLabels, blockRowYs, verticalCandidates, horizontalCandidates);
        }

        public String getType() {
            return type;
        }

        public List<Integer> getRowYs() {
            return rowYs;
        }

        public List<List<Integer>> getBlockChoiceXs() {
            return blockChoiceXs;
        }

        public List<List<String>> getBlockChoiceLabels() {
            return blockChoiceLabels;
        }

        public List<List<Integer>> getBlockRowYs() {
            return blockRowYs;
        }

        public List<Point> getVerticalCandidates() {
            return new ArrayList<>(verticalCandidates);
        }

        public List<Point> getHorizontalCandidates() {
            return new ArrayList<>(horizontalCandidates);
        }
    }

    public static class SectionGroup {
        private final SectionGroupType type;
        private final List<GroupPoint> verticalCandidateGroups;
        private final List<GroupPoint> horizontalCandidateGroups;

        public SectionGroup(SectionGroupType type,
                            List<GroupPoint> verticalCandidateGroups,
                            List<GroupPoint> horizontalCandidateGroups) {
            this.type = type != null ? type : SectionGroupType.MULTIPLE_ANSWER;
            this.verticalCandidateGroups = verticalCandidateGroups != null ? new ArrayList<>(verticalCandidateGroups) : new ArrayList<>();
            this.horizontalCandidateGroups = horizontalCandidateGroups != null ? new ArrayList<>(horizontalCandidateGroups) : new ArrayList<>();
        }

        public SectionGroupType getType() {
            return type;
        }

        public List<GroupPoint> getVerticalCandidateGroups() {
            return new ArrayList<>(verticalCandidateGroups);
        }

        public List<GroupPoint> getHorizontalCandidateGroups() {
            return new ArrayList<>(horizontalCandidateGroups);
        }
    }

    public enum SectionGroupType {
        MULTIPLE_ANSWER(1),
        TRUE_FALSE(2),
        SHORT_ANSWER(3);

        private final int code;

        SectionGroupType(int code) {
            this.code = code;
        }

        public int getCode() {
            return code;
        }
    }

    public static class GroupPoint {
        private final int groupId;
        private final List<Point> points;

        public GroupPoint(int groupId, List<Point> points) {
            this.groupId = groupId;
            this.points = points != null ? new ArrayList<>(points) : new ArrayList<>();
        }

        public int getGroupId() {
            return groupId;
        }

        public List<Point> getPoints() {
            return new ArrayList<>(points);
        }
    }

    // Getters for layout parameters (useful for debugging and calibration)
    public int getPageWidth() { return pageWidth; }
    public int getPageHeight() { return pageHeight; }
    public int getBubbleWidth() { return bubbleWidth; }
    public int getBubbleHeight() { return bubbleHeight; }
    public int getRowGap() { return rowGap; }
    public int getChoiceGap() { return choiceGap; }

    /**
     * Update layout parameters if you have measured different values.
     * This is useful during calibration phase.
     */
    public void setLayoutParameters(int bubbleW, int bubbleH, int rGap, int cGap,
                                    int[] blockX, int[] blockY, int bubbleOff) {
        this.bubbleWidth = bubbleW;
        this.bubbleHeight = bubbleH;
        this.rowGap = rGap;
        this.choiceGap = cGap;
        this.blockStartX = blockX;
        this.blockStartY = blockY;
        this.bubbleOffsetX = bubbleOff;
        LOGGER.info("Layout parameters updated - bubble=" + bubbleW + "x" + bubbleH
            + ", rowGap=" + rGap + ", choiceGap=" + cGap);
    }

    @Override
    public String toString() {
        return "SheetLayout{" +
                "page=" + pageWidth + "x" + pageHeight +
                ", bubble=" + bubbleWidth + "x" + bubbleHeight +
                ", rowGap=" + rowGap +
                ", choiceGap=" + choiceGap +
                '}';
    }
}



