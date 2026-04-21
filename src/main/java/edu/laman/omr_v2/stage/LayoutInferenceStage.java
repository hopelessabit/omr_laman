package edu.laman.omr_v2.stage;

import edu.laman.omr.MarkerDetector;
import edu.laman.omr.SheetLayout;
import edu.laman.omr.model.QuestionRegion;
import org.opencv.core.Mat;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Stage 6: infer question layout from marker/candidate guide points.
 *
 * Note: This stage currently carries most of the legacy grouping logic from v1.
 * The v2 refactor goal is to keep it isolated here so the pipeline stays readable.
 */
public class LayoutInferenceStage {
    private static final double GUIDE_CLUSTER_TOLERANCE = 10.0;
    private static final int GUIDE_CLUSTER_MIN_SIZE = 3;
    private static final int HORIZONTAL_GROUP_MIN_SIZE = 2;
    private static final double VERTICAL_SPACING_TOLERANCE = 20.0;
    private static final double HORIZONTAL_SPACING_TOLERANCE = 20.0;
    private static final double HORIZONTAL_ROW_ATTACH_TOLERANCE = 30.0;
    private static final double HORIZONTAL_ROW_GROUP_TOLERANCE = GUIDE_CLUSTER_TOLERANCE * 10.0;
    private static final double HORIZONTAL_ROW_MERGE_TOLERANCE = 100;
    private static final double HORIZONTAL_ROW_SIGNATURE_TOLERANCE = 100;
    private static final boolean MULTI_ROW_ATTACH_ENABLED = true;
    private static final int SECTION3_H_RANGE_START = 9;
    private static final int SECTION3_H_RANGE_END = 14;

    private final MarkerDetector markerDetector;
    private final SheetLayout sheetLayout;
    private final int normalizedWidth;
    private final int normalizedHeight;

    public LayoutInferenceStage(MarkerDetector markerDetector,
                               SheetLayout sheetLayout,
                               int normalizedWidth,
                               int normalizedHeight) {
        this.markerDetector = markerDetector;
        this.sheetLayout = sheetLayout;
        this.normalizedWidth = normalizedWidth;
        this.normalizedHeight = normalizedHeight;
    }

    public LayoutInferenceResult run(Mat warpedBinary,
                                    List<org.opencv.core.Point> corners) {
        if (warpedBinary == null || warpedBinary.empty()) {
            throw new IllegalArgumentException("warpedBinary is required for layout inference");
        }
        if (markerDetector == null) {
            throw new IllegalStateException("MarkerDetector is required");
        }
        List<org.opencv.core.Point> sourceCandidateCenters = markerDetector.getLastCandidateCenters();
        if (sourceCandidateCenters == null) {
            sourceCandidateCenters = new ArrayList<>();
        }

        Set<Integer> excludedCornerIndices = findCornerCandidateIndices(sourceCandidateCenters, corners);
        CandidateGuideGrouping guideGrouping = analyzeCandidateGuideGrouping(sourceCandidateCenters, excludedCornerIndices);
        List<SheetLayout.SectionGroup> warpedSectionGroups = buildWarpedAnswerGroups(sourceCandidateCenters, guideGrouping, corners);
        List<QuestionRegion> questions = sheetLayout.buildLayoutFromAnswerGroups(warpedSectionGroups);

        LayoutInferenceResult result = new LayoutInferenceResult();
        result.questions = questions;
        result.sectionGroups = warpedSectionGroups;
        return result;
    }

    public static class LayoutInferenceResult {
        public List<QuestionRegion> questions;
        public List<SheetLayout.SectionGroup> sectionGroups;
    }

    private static class GuideCluster {
        final double value;
        final List<Integer> indices;

        GuideCluster(double value, List<Integer> indices) {
            this.value = value;
            this.indices = indices;
        }
    }

    private static class CandidateGuideGrouping {
        final List<GuideCluster> verticalClusters;
        final List<GuideCluster> horizontalClusters;
        final Set<Integer> verticalCandidateIndices;
        final Set<Integer> horizontalCandidateIndices;

        CandidateGuideGrouping(List<GuideCluster> verticalClusters,
                               List<GuideCluster> horizontalClusters,
                               Set<Integer> verticalCandidateIndices,
                               Set<Integer> horizontalCandidateIndices) {
            this.verticalClusters = verticalClusters;
            this.horizontalClusters = horizontalClusters;
            this.verticalCandidateIndices = verticalCandidateIndices;
            this.horizontalCandidateIndices = horizontalCandidateIndices;
        }
    }

    private CandidateGuideGrouping analyzeCandidateGuideGrouping(List<org.opencv.core.Point> candidateCenters,
                                                                 Set<Integer> excludedCandidateIndices) {
        List<Integer> includedIndices = new ArrayList<>();
        if (candidateCenters != null) {
            for (int i = 0; i < candidateCenters.size(); i++) {
                if (excludedCandidateIndices == null || !excludedCandidateIndices.contains(i)) {
                    includedIndices.add(i);
                }
            }
        }

        List<GuideCluster> verticalClusters = clusterCandidatesByAxis(candidateCenters, includedIndices, true, GUIDE_CLUSTER_TOLERANCE, GUIDE_CLUSTER_MIN_SIZE);
        verticalClusters = splitVerticalClustersBySpacing(candidateCenters, verticalClusters, VERTICAL_SPACING_TOLERANCE);
        List<GuideCluster> horizontalClusters = clusterCandidatesByAxis(candidateCenters, includedIndices, false, GUIDE_CLUSTER_TOLERANCE, HORIZONTAL_GROUP_MIN_SIZE);
        horizontalClusters = splitHorizontalClustersBySpacing(candidateCenters, horizontalClusters, HORIZONTAL_SPACING_TOLERANCE);

        Set<Integer> verticalIndices = new LinkedHashSet<>();
        for (GuideCluster cluster : verticalClusters) {
            verticalIndices.addAll(cluster.indices);
        }

        Set<Integer> horizontalIndices = new LinkedHashSet<>();
        for (GuideCluster cluster : horizontalClusters) {
            horizontalIndices.addAll(cluster.indices);
        }

        return new CandidateGuideGrouping(verticalClusters, horizontalClusters, verticalIndices, horizontalIndices);
    }

    private List<GuideCluster> splitVerticalClustersBySpacing(List<org.opencv.core.Point> centers,
                                                              List<GuideCluster> verticalClusters,
                                                              double spacingTolerance) {
        List<GuideCluster> splitClusters = new ArrayList<>();
        if (centers == null || verticalClusters == null || verticalClusters.isEmpty()) {
            return splitClusters;
        }

        for (GuideCluster cluster : verticalClusters) {
            if (cluster.indices == null || cluster.indices.size() < GUIDE_CLUSTER_MIN_SIZE) {
                continue;
            }

            List<Integer> sortedByYDesc = new ArrayList<>(cluster.indices);
            sortedByYDesc.sort((a, b) -> Double.compare(centers.get(b).y, centers.get(a).y));

            List<Integer> current = new ArrayList<>();
            current.add(sortedByYDesc.get(0));

            double expectedGap = -1.0;
            int gapCount = 0;
            for (int i = 1; i < sortedByYDesc.size(); i++) {
                int prevIdx = sortedByYDesc.get(i - 1);
                int idx = sortedByYDesc.get(i);
                double gap = Math.abs(centers.get(prevIdx).y - centers.get(idx).y);

                if (expectedGap < 0.0) {
                    current.add(idx);
                    expectedGap = gap;
                    gapCount = 1;
                    continue;
                }

                if (Math.abs(gap - expectedGap) <= spacingTolerance) {
                    current.add(idx);
                    gapCount++;
                    expectedGap = ((expectedGap * (gapCount - 1)) + gap) / gapCount;
                    continue;
                }

                addClusterIfValid(splitClusters, centers, current, true, GUIDE_CLUSTER_MIN_SIZE);
                current = new ArrayList<>();
                current.add(idx);
                expectedGap = -1.0;
                gapCount = 0;
            }

            addClusterIfValid(splitClusters, centers, current, true, GUIDE_CLUSTER_MIN_SIZE);
        }

        return splitClusters;
    }

    private List<GuideCluster> splitHorizontalClustersBySpacing(List<org.opencv.core.Point> centers,
                                                                List<GuideCluster> horizontalClusters,
                                                                double spacingTolerance) {
        List<GuideCluster> splitClusters = new ArrayList<>();
        if (centers == null || horizontalClusters == null || horizontalClusters.isEmpty()) {
            return splitClusters;
        }

        for (GuideCluster cluster : horizontalClusters) {
            if (cluster.indices == null || cluster.indices.size() < HORIZONTAL_GROUP_MIN_SIZE) {
                continue;
            }

            List<Integer> sortedByXAsc = new ArrayList<>(cluster.indices);
            sortedByXAsc.sort((a, b) -> Double.compare(centers.get(a).x, centers.get(b).x));

            List<Integer> current = new ArrayList<>();
            current.add(sortedByXAsc.get(0));

            double expectedGap = -1.0;
            int gapCount = 0;
            for (int i = 1; i < sortedByXAsc.size(); i++) {
                int prevIdx = sortedByXAsc.get(i - 1);
                int idx = sortedByXAsc.get(i);
                double gap = Math.abs(centers.get(prevIdx).x - centers.get(idx).x);

                if (expectedGap < 0.0) {
                    current.add(idx);
                    expectedGap = gap;
                    gapCount = 1;
                    continue;
                }

                if (Math.abs(gap - expectedGap) <= spacingTolerance) {
                    current.add(idx);
                    gapCount++;
                    expectedGap = ((expectedGap * (gapCount - 1)) + gap) / gapCount;
                    continue;
                }

                addClusterIfValid(splitClusters, centers, current, false, HORIZONTAL_GROUP_MIN_SIZE);
                current = new ArrayList<>();
                current.add(idx);
                expectedGap = -1.0;
                gapCount = 0;
            }

            addClusterIfValid(splitClusters, centers, current, false, HORIZONTAL_GROUP_MIN_SIZE);
        }

        return splitClusters;
    }

    private List<GuideCluster> clusterCandidatesByAxis(List<org.opencv.core.Point> centers,
                                                       List<Integer> candidateIndices,
                                                       boolean useX,
                                                       double tolerance,
                                                       int minClusterSize) {
        List<GuideCluster> clusters = new ArrayList<>();
        if (centers == null || centers.isEmpty() || candidateIndices == null || candidateIndices.isEmpty()) {
            return clusters;
        }

        List<Integer> sortedIndices = new ArrayList<>(candidateIndices);
        sortedIndices.sort((a, b) -> {
            double va = useX ? centers.get(a).x : centers.get(a).y;
            double vb = useX ? centers.get(b).x : centers.get(b).y;
            return Double.compare(va, vb);
        });

        List<Integer> current = new ArrayList<>();
        for (int i = 0; i < sortedIndices.size(); i++) {
            int idx = sortedIndices.get(i);
            if (current.isEmpty()) {
                current.add(idx);
                continue;
            }

            int prevIdx = current.get(current.size() - 1);
            double prevValue = useX ? centers.get(prevIdx).x : centers.get(prevIdx).y;
            double currentValue = useX ? centers.get(idx).x : centers.get(idx).y;

            if (Math.abs(currentValue - prevValue) <= tolerance) {
                current.add(idx);
            } else {
                addClusterIfValid(clusters, centers, current, useX, minClusterSize);
                current = new ArrayList<>();
                current.add(idx);
            }
        }
        addClusterIfValid(clusters, centers, current, useX, minClusterSize);
        return clusters;
    }

    private void addClusterIfValid(List<GuideCluster> out,
                                   List<org.opencv.core.Point> centers,
                                   List<Integer> indices,
                                   boolean useX,
                                   int minClusterSize) {
        if (indices.size() < minClusterSize) {
            return;
        }

        double sum = 0.0;
        for (Integer index : indices) {
            sum += useX ? centers.get(index).x : centers.get(index).y;
        }
        out.add(new GuideCluster(sum / indices.size(), new ArrayList<>(indices)));
    }

    private Set<Integer> findCornerCandidateIndices(List<org.opencv.core.Point> candidateCenters,
                                                    List<org.opencv.core.Point> corners) {
        Set<Integer> excluded = new LinkedHashSet<>();
        if (candidateCenters == null || candidateCenters.isEmpty() || corners == null || corners.isEmpty()) {
            return excluded;
        }

        final double maxDistance = 12.0;
        for (org.opencv.core.Point corner : corners) {
            int nearest = findNearestCandidateIndex(candidateCenters, corner, excluded);
            if (nearest < 0) {
                continue;
            }
            org.opencv.core.Point center = candidateCenters.get(nearest);
            double dx = center.x - corner.x;
            double dy = center.y - corner.y;
            double distance = Math.sqrt(dx * dx + dy * dy);
            if (distance <= maxDistance || excluded.size() < 4) {
                excluded.add(nearest);
            }
        }

        return excluded;
    }

    private int findNearestCandidateIndex(List<org.opencv.core.Point> candidateCenters,
                                          org.opencv.core.Point target,
                                          Set<Integer> skipIndices) {
        int bestIndex = -1;
        double bestDist = Double.MAX_VALUE;
        for (int i = 0; i < candidateCenters.size(); i++) {
            if (skipIndices != null && skipIndices.contains(i)) {
                continue;
            }
            org.opencv.core.Point center = candidateCenters.get(i);
            double dx = center.x - target.x;
            double dy = center.y - target.y;
            double dist = dx * dx + dy * dy;
            if (dist < bestDist) {
                bestDist = dist;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private List<SheetLayout.SectionGroup> buildWarpedAnswerGroups(List<org.opencv.core.Point> sourceCandidateCenters,
                                                                   CandidateGuideGrouping guideGrouping,
                                                                   List<org.opencv.core.Point> corners) {
        List<SheetLayout.SectionGroup> groups = new ArrayList<>();
        if (sourceCandidateCenters == null || sourceCandidateCenters.isEmpty()
            || guideGrouping == null
            || guideGrouping.verticalClusters == null || guideGrouping.verticalClusters.isEmpty()
            || guideGrouping.horizontalClusters == null || guideGrouping.horizontalClusters.isEmpty()
            || corners == null || corners.size() != 4) {
            return groups;
        }

        List<GuideCluster> sortedVerticalClusters = new ArrayList<>(guideGrouping.verticalClusters);
        Map<GuideCluster, Integer> verticalOriginalIds = buildOriginalClusterIdMap(guideGrouping.verticalClusters);
        sortedVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(sourceCandidateCenters, cluster.indices))));

        List<GuideCluster> sortedHorizontalClusters = new ArrayList<>(guideGrouping.horizontalClusters);
        Map<GuideCluster, Integer> horizontalOriginalIds = buildOriginalClusterIdMap(guideGrouping.horizontalClusters);
        sortedHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(sourceCandidateCenters, cluster.indices))));
        if (sortedHorizontalClusters.isEmpty()) {
            return groups;
        }

        List<List<GuideCluster>> horizontalRows = groupHorizontalClustersByY(sortedHorizontalClusters, sourceCandidateCenters);
        if (horizontalRows.isEmpty()) {
            return groups;
        }

        Map<Integer, List<GuideCluster>> rowAssignments = assignVerticalClustersToHorizontalRows(
            sortedVerticalClusters,
            horizontalRows,
            sourceCandidateCenters
        );

        List<List<SheetLayout.GroupPoint>> provisionalVerticalGroups = new ArrayList<>();
        List<List<SheetLayout.GroupPoint>> provisionalHorizontalGroups = new ArrayList<>();
        List<Boolean> provisionalAllHorizontalTwo = new ArrayList<>();
        List<Boolean> provisionalHasExact12Vertical = new ArrayList<>();
        List<Double> provisionalMeanY = new ArrayList<>();

        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            List<GuideCluster> sectionVerticalClusters = rowAssignments.get(rowIndex);
            if (sectionVerticalClusters == null || sectionVerticalClusters.isEmpty()) {
                continue;
            }

            sectionVerticalClusters.sort(Comparator.comparingDouble(cluster -> meanY(indicesToPoints(sourceCandidateCenters, cluster.indices))));

            List<SheetLayout.GroupPoint> horizontalGroups = new ArrayList<>();
            List<GuideCluster> sectionHorizontalClusters = new ArrayList<>(horizontalRows.get(rowIndex));
            sectionHorizontalClusters.sort(Comparator.comparingDouble(cluster -> meanX(indicesToPoints(sourceCandidateCenters, cluster.indices))));
            for (int hIndex = 0; hIndex < sectionHorizontalClusters.size(); hIndex++) {
                GuideCluster horizontalCluster = sectionHorizontalClusters.get(hIndex);
                List<org.opencv.core.Point> sourceHorizontalPoints = indicesToPoints(sourceCandidateCenters, horizontalCluster.indices);
                List<org.opencv.core.Point> warpedHorizontal = mapCandidateCentersToWarped(
                    sourceHorizontalPoints,
                    corners,
                    normalizedWidth,
                    normalizedHeight
                );
                if (!warpedHorizontal.isEmpty()) {
                    int originalHorizontalId = horizontalOriginalIds.getOrDefault(horizontalCluster, hIndex + 1);
                    horizontalGroups.add(new SheetLayout.GroupPoint(originalHorizontalId, warpedHorizontal));
                }
            }

            List<SheetLayout.GroupPoint> verticalGroups = new ArrayList<>();
            for (int vIndex = 0; vIndex < sectionVerticalClusters.size(); vIndex++) {
                GuideCluster verticalCluster = sectionVerticalClusters.get(vIndex);
                List<org.opencv.core.Point> sourceVerticalPoints = indicesToPoints(sourceCandidateCenters, verticalCluster.indices);
                if (sourceVerticalPoints.size() < 2) {
                    continue;
                }
                List<org.opencv.core.Point> warpedVertical = mapCandidateCentersToWarped(
                    sourceVerticalPoints,
                    corners,
                    normalizedWidth,
                    normalizedHeight
                );
                if (warpedVertical.size() >= 2) {
                    int originalVerticalId = verticalOriginalIds.getOrDefault(verticalCluster, vIndex + 1);
                    verticalGroups.add(new SheetLayout.GroupPoint(originalVerticalId, warpedVertical));
                }
            }

            if (!verticalGroups.isEmpty() && !horizontalGroups.isEmpty()) {
                boolean allHorizontalGroupsHaveTwoCandidates = allHorizontalGroupsHaveTwoCandidates(horizontalGroups);
                boolean hasExact12VerticalRows = hasExact12VerticalRows(verticalGroups);

                provisionalVerticalGroups.add(verticalGroups);
                provisionalHorizontalGroups.add(horizontalGroups);
                provisionalAllHorizontalTwo.add(allHorizontalGroupsHaveTwoCandidates);
                provisionalHasExact12Vertical.add(hasExact12VerticalRows);
                provisionalMeanY.add(meanY(flattenGroupPoints(verticalGroups)));
            }
        }

        mergeHRangeSections(
            provisionalVerticalGroups,
            provisionalHorizontalGroups,
            provisionalAllHorizontalTwo,
            provisionalHasExact12Vertical,
            provisionalMeanY
        );

        int shortAnswerIndex = -1;
        double shortAnswerY = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            if (!provisionalHasExact12Vertical.get(i)) {
                continue;
            }
            double y = provisionalMeanY.get(i);
            if (shortAnswerIndex < 0 || y > shortAnswerY) {
                shortAnswerIndex = i;
                shortAnswerY = y;
            }
        }

        List<SheetLayout.SectionGroupType> provisionalTypes = new ArrayList<>();
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            List<SheetLayout.GroupPoint> horizontalGroups = provisionalHorizontalGroups.get(i);
            SheetLayout.SectionGroupType sectionType;
            if (isSection3HorizontalRange(horizontalGroups) || i == shortAnswerIndex) {
                sectionType = SheetLayout.SectionGroupType.SHORT_ANSWER;
            } else if (provisionalAllHorizontalTwo.get(i)) {
                sectionType = SheetLayout.SectionGroupType.TRUE_FALSE;
            } else {
                sectionType = SheetLayout.SectionGroupType.MULTIPLE_ANSWER;
            }
            provisionalTypes.add(sectionType);
        }

        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < provisionalVerticalGroups.size(); i++) {
            order.add(i);
        }
        order.sort((left, right) -> {
            int byType = Integer.compare(sectionTypePriority(provisionalTypes.get(left)), sectionTypePriority(provisionalTypes.get(right)));
            if (byType != 0) {
                return byType;
            }
            return Double.compare(provisionalMeanY.get(left), provisionalMeanY.get(right));
        });

        for (Integer idx : order) {
            groups.add(new SheetLayout.SectionGroup(
                provisionalTypes.get(idx),
                provisionalVerticalGroups.get(idx),
                provisionalHorizontalGroups.get(idx)
            ));
        }

        return groups;
    }

    private void mergeHRangeSections(List<List<SheetLayout.GroupPoint>> provisionalVerticalGroups,
                                     List<List<SheetLayout.GroupPoint>> provisionalHorizontalGroups,
                                     List<Boolean> provisionalAllHorizontalTwo,
                                     List<Boolean> provisionalHasExact12Vertical,
                                     List<Double> provisionalMeanY) {
        List<Integer> candidates = new ArrayList<>();
        for (int i = 0; i < provisionalHorizontalGroups.size(); i++) {
            if (hasHorizontalIdInRange(provisionalHorizontalGroups.get(i), SECTION3_H_RANGE_START, SECTION3_H_RANGE_END)) {
                candidates.add(i);
            }
        }
        if (candidates.size() <= 1) {
            return;
        }

        List<SheetLayout.GroupPoint> mergedVertical = mergeGroupPointListsById(candidates, provisionalVerticalGroups);
        List<SheetLayout.GroupPoint> mergedHorizontal = mergeGroupPointListsById(candidates, provisionalHorizontalGroups);
        boolean mergedAllTwo = allHorizontalGroupsHaveTwoCandidates(mergedHorizontal);
        boolean mergedHasExact12 = hasExact12VerticalRows(mergedVertical);
        double mergedY = meanY(flattenGroupPoints(mergedVertical));

        for (int i = candidates.size() - 1; i >= 0; i--) {
            int idx = candidates.get(i);
            provisionalVerticalGroups.remove(idx);
            provisionalHorizontalGroups.remove(idx);
            provisionalAllHorizontalTwo.remove(idx);
            provisionalHasExact12Vertical.remove(idx);
            provisionalMeanY.remove(idx);
        }

        int insertAt = candidates.get(0);
        provisionalVerticalGroups.add(insertAt, mergedVertical);
        provisionalHorizontalGroups.add(insertAt, mergedHorizontal);
        provisionalAllHorizontalTwo.add(insertAt, mergedAllTwo);
        provisionalHasExact12Vertical.add(insertAt, mergedHasExact12);
        provisionalMeanY.add(insertAt, mergedY);
    }

    private boolean isSection3HorizontalRange(List<SheetLayout.GroupPoint> groups) {
        if (groups == null || groups.isEmpty()) {
            return false;
        }
        Set<Integer> inRange = new LinkedHashSet<>();
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null) {
                continue;
            }
            if (group.getGroupId() >= SECTION3_H_RANGE_START && group.getGroupId() <= SECTION3_H_RANGE_END) {
                inRange.add(group.getGroupId());
            }
        }
        return inRange.contains(SECTION3_H_RANGE_START)
            && inRange.contains(SECTION3_H_RANGE_END)
            && inRange.size() >= 4;
    }

    private boolean hasHorizontalIdInRange(List<SheetLayout.GroupPoint> groups, int startInclusive, int endInclusive) {
        if (groups == null) {
            return false;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null) {
                continue;
            }
            int id = group.getGroupId();
            if (id >= startInclusive && id <= endInclusive) {
                return true;
            }
        }
        return false;
    }

    private boolean allHorizontalGroupsHaveTwoCandidates(List<SheetLayout.GroupPoint> groups) {
        if (groups == null || groups.isEmpty()) {
            return false;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null || group.getPoints() == null || group.getPoints().size() != 2) {
                return false;
            }
        }
        return true;
    }

    private boolean hasExact12VerticalRows(List<SheetLayout.GroupPoint> verticalGroups) {
        if (verticalGroups == null) {
            return false;
        }
        for (SheetLayout.GroupPoint verticalGroup : verticalGroups) {
            if (verticalGroup == null || verticalGroup.getPoints() == null) {
                continue;
            }
            if (toRoundedUniqueAxis(verticalGroup.getPoints(), false).size() == 12) {
                return true;
            }
        }
        return false;
    }

    private List<SheetLayout.GroupPoint> mergeGroupPointListsById(List<Integer> indexes,
                                                                   List<List<SheetLayout.GroupPoint>> source) {
        Map<Integer, List<org.opencv.core.Point>> mergedById = new LinkedHashMap<>();
        for (Integer idx : indexes) {
            if (idx == null || idx < 0 || idx >= source.size()) {
                continue;
            }
            List<SheetLayout.GroupPoint> groups = source.get(idx);
            if (groups == null) {
                continue;
            }
            for (SheetLayout.GroupPoint group : groups) {
                if (group == null) {
                    continue;
                }
                mergedById.computeIfAbsent(group.getGroupId(), k -> new ArrayList<>()).addAll(group.getPoints());
            }
        }

        List<SheetLayout.GroupPoint> merged = new ArrayList<>();
        for (Map.Entry<Integer, List<org.opencv.core.Point>> entry : mergedById.entrySet()) {
            merged.add(new SheetLayout.GroupPoint(entry.getKey(), entry.getValue()));
        }
        return merged;
    }

    private int sectionTypePriority(SheetLayout.SectionGroupType type) {
        if (type == SheetLayout.SectionGroupType.MULTIPLE_ANSWER) {
            return 0;
        }
        if (type == SheetLayout.SectionGroupType.TRUE_FALSE) {
            return 1;
        }
        if (type == SheetLayout.SectionGroupType.SHORT_ANSWER) {
            return 2;
        }
        return 99;
    }

    private List<Integer> toRoundedUniqueAxis(List<org.opencv.core.Point> points, boolean useX) {
        List<Double> values = new ArrayList<>();
        if (points == null) {
            return new ArrayList<>();
        }
        for (org.opencv.core.Point p : points) {
            values.add(useX ? p.x : p.y);
        }
        values.sort(Double::compareTo);
        List<Integer> unique = new ArrayList<>();
        double last = Double.NEGATIVE_INFINITY;
        for (Double value : values) {
            if (unique.isEmpty() || Math.abs(value - last) > GUIDE_CLUSTER_TOLERANCE) {
                unique.add((int) Math.round(value));
                last = value;
            }
        }
        return unique;
    }

    private List<org.opencv.core.Point> flattenGroupPoints(List<SheetLayout.GroupPoint> groups) {
        List<org.opencv.core.Point> flattened = new ArrayList<>();
        if (groups == null) {
            return flattened;
        }
        for (SheetLayout.GroupPoint group : groups) {
            if (group == null || group.getPoints() == null) {
                continue;
            }
            flattened.addAll(group.getPoints());
        }
        return flattened;
    }

    private Map<GuideCluster, Integer> buildOriginalClusterIdMap(List<GuideCluster> clusters) {
        Map<GuideCluster, Integer> ids = new IdentityHashMap<>();
        if (clusters == null) {
            return ids;
        }
        for (int i = 0; i < clusters.size(); i++) {
            GuideCluster cluster = clusters.get(i);
            if (cluster != null) {
                ids.put(cluster, i + 1);
            }
        }
        return ids;
    }

    private Map<Integer, List<GuideCluster>> assignVerticalClustersToHorizontalRows(List<GuideCluster> verticalClusters,
                                                                                    List<List<GuideCluster>> horizontalRows,
                                                                                    List<org.opencv.core.Point> candidateCenters) {
        Map<Integer, List<GuideCluster>> assignments = new LinkedHashMap<>();
        for (int rowIndex = 0; rowIndex < horizontalRows.size(); rowIndex++) {
            assignments.put(rowIndex, new ArrayList<>());
        }

        for (GuideCluster verticalCluster : verticalClusters) {
            List<org.opencv.core.Point> sourceVerticalPoints = indicesToPoints(candidateCenters, verticalCluster.indices);
            if (sourceVerticalPoints.size() < 2) {
                continue;
            }
            double verticalBottom = maxY(sourceVerticalPoints);
            List<Integer> attachedRows = findAttachedHorizontalRows(horizontalRows, candidateCenters, verticalBottom);
            if (attachedRows.isEmpty()) {
                continue;
            }
            for (Integer horizontalRowIndex : attachedRows) {
                if (horizontalRowIndex == null || horizontalRowIndex < 0) {
                    continue;
                }
                assignments.computeIfAbsent(horizontalRowIndex, key -> new ArrayList<>()).add(verticalCluster);
            }
        }
        return assignments;
    }

    private List<Integer> findAttachedHorizontalRows(List<List<GuideCluster>> horizontalRows,
                                                     List<org.opencv.core.Point> candidateCenters,
                                                     double verticalBottom) {
        List<Integer> attached = new ArrayList<>();
        int anchorIndex = findClosestHorizontalRowBelowStrict(horizontalRows, candidateCenters, verticalBottom);
        if (anchorIndex < 0) {
            return attached;
        }

        attached.add(anchorIndex);
        if (!MULTI_ROW_ATTACH_ENABLED) {
            return attached;
        }
        double anchorY = meanYForHorizontalRow(horizontalRows.get(anchorIndex), candidateCenters);

        for (int rowIndex = anchorIndex + 1; rowIndex < horizontalRows.size(); rowIndex++) {
            double rowY = meanYForHorizontalRow(horizontalRows.get(rowIndex), candidateCenters);
            if (rowY - anchorY > HORIZONTAL_ROW_ATTACH_TOLERANCE) {
                break;
            }
            attached.add(rowIndex);
        }

        return attached;
    }

    private int findClosestHorizontalRowBelowStrict(List<List<GuideCluster>> horizontalRows,
                                                    List<org.opencv.core.Point> candidateCenters,
                                                    double bottomY) {
        int bestIndex = -1;
        double bestDelta = Double.MAX_VALUE;

        for (int i = 0; i < horizontalRows.size(); i++) {
            double rowY = meanYForHorizontalRow(horizontalRows.get(i), candidateCenters);
            if (rowY < bottomY) {
                continue;
            }
            double delta = rowY - bottomY;
            if (delta < bestDelta) {
                bestDelta = delta;
                bestIndex = i;
            }
        }
        return bestIndex;
    }

    private List<List<GuideCluster>> groupHorizontalClustersByY(List<GuideCluster> horizontalClusters,
                                                                List<org.opencv.core.Point> candidateCenters) {
        List<List<GuideCluster>> rows = new ArrayList<>();
        if (horizontalClusters == null || horizontalClusters.isEmpty()) {
            return rows;
        }

        List<GuideCluster> current = new ArrayList<>();
        current.add(horizontalClusters.get(0));
        double currentY = meanY(indicesToPoints(candidateCenters, horizontalClusters.get(0).indices));

        for (int i = 1; i < horizontalClusters.size(); i++) {
            GuideCluster cluster = horizontalClusters.get(i);
            double y = meanY(indicesToPoints(candidateCenters, cluster.indices));
            if (Math.abs(y - currentY) <= HORIZONTAL_ROW_GROUP_TOLERANCE) {
                current.add(cluster);
                currentY = (currentY * (current.size() - 1) + y) / current.size();
            } else {
                rows.add(new ArrayList<>(current));
                current = new ArrayList<>();
                current.add(cluster);
                currentY = y;
            }
        }
        if (!current.isEmpty()) {
            rows.add(current);
        }
        return mergeNearDuplicateHorizontalRows(rows, candidateCenters);
    }

    private List<List<GuideCluster>> mergeNearDuplicateHorizontalRows(List<List<GuideCluster>> rows,
                                                                      List<org.opencv.core.Point> candidateCenters) {
        List<List<GuideCluster>> merged = new ArrayList<>();
        if (rows == null || rows.isEmpty()) {
            return merged;
        }

        List<GuideCluster> current = new ArrayList<>(rows.get(0));
        for (int i = 1; i < rows.size(); i++) {
            List<GuideCluster> next = rows.get(i);
            double currentY = meanYForHorizontalRow(current, candidateCenters);
            double nextY = meanYForHorizontalRow(next, candidateCenters);
            boolean closeByY = Math.abs(nextY - currentY) <= HORIZONTAL_ROW_MERGE_TOLERANCE;
            if (closeByY && horizontalRowsHaveSimilarSignature(current, next, candidateCenters)) {
                current.addAll(next);
                continue;
            }
            merged.add(current);
            current = new ArrayList<>(next);
        }
        merged.add(current);
        return merged;
    }

    private boolean horizontalRowsHaveSimilarSignature(List<GuideCluster> rowA,
                                                       List<GuideCluster> rowB,
                                                       List<org.opencv.core.Point> candidateCenters) {
        List<Double> xA = extractHorizontalRowClusterXs(rowA, candidateCenters);
        List<Double> xB = extractHorizontalRowClusterXs(rowB, candidateCenters);
        if (xA.isEmpty() || xB.isEmpty()) {
            return false;
        }
        if (Math.abs(xA.size() - xB.size()) > 1) {
            return false;
        }

        int matched = 0;
        for (Double x : xA) {
            if (hasNeighborWithinTolerance(x, xB, HORIZONTAL_ROW_SIGNATURE_TOLERANCE)) {
                matched++;
            }
        }
        int required = Math.max(1, Math.min(xA.size(), xB.size()) - 1);
        return matched >= required;
    }

    private List<Double> extractHorizontalRowClusterXs(List<GuideCluster> row,
                                                       List<org.opencv.core.Point> candidateCenters) {
        List<Double> xs = new ArrayList<>();
        if (row == null || candidateCenters == null) {
            return xs;
        }
        for (GuideCluster cluster : row) {
            if (cluster == null || cluster.indices == null || cluster.indices.isEmpty()) {
                continue;
            }
            xs.add(meanX(indicesToPoints(candidateCenters, cluster.indices)));
        }
        xs.sort(Double::compareTo);
        return xs;
    }

    private boolean hasNeighborWithinTolerance(double value,
                                               List<Double> points,
                                               double tolerance) {
        for (Double point : points) {
            if (point != null && Math.abs(point - value) <= tolerance) {
                return true;
            }
        }
        return false;
    }

    private double meanYForHorizontalRow(List<GuideCluster> row,
                                         List<org.opencv.core.Point> candidateCenters) {
        double sum = 0.0;
        int count = 0;
        for (GuideCluster cluster : row) {
            sum += meanY(indicesToPoints(candidateCenters, cluster.indices));
            count++;
        }
        return count == 0 ? 0.0 : (sum / count);
    }

    private List<org.opencv.core.Point> indicesToPoints(List<org.opencv.core.Point> allPoints, List<Integer> indices) {
        List<org.opencv.core.Point> points = new ArrayList<>();
        if (allPoints == null || indices == null) {
            return points;
        }
        for (Integer idx : indices) {
            if (idx == null || idx < 0 || idx >= allPoints.size()) {
                continue;
            }
            points.add(allPoints.get(idx));
        }
        return points;
    }

    private double meanY(List<org.opencv.core.Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (org.opencv.core.Point p : points) {
            sum += p.y;
        }
        return sum / points.size();
    }

    private double meanX(List<org.opencv.core.Point> points) {
        if (points == null || points.isEmpty()) {
            return 0.0;
        }
        double sum = 0.0;
        for (org.opencv.core.Point p : points) {
            sum += p.x;
        }
        return sum / points.size();
    }

    private double maxY(List<org.opencv.core.Point> points) {
        double max = Double.NEGATIVE_INFINITY;
        for (org.opencv.core.Point p : points) {
            max = Math.max(max, p.y);
        }
        return max;
    }

    private List<org.opencv.core.Point> mapCandidateCentersToWarped(List<org.opencv.core.Point> sourcePoints,
                                                                     List<org.opencv.core.Point> corners,
                                                                     int outputWidth,
                                                                     int outputHeight) {
        List<org.opencv.core.Point> warpedPoints = new ArrayList<>();
        if (sourcePoints == null || sourcePoints.isEmpty() || corners == null || corners.size() != 4) {
            return warpedPoints;
        }

        org.opencv.core.MatOfPoint2f srcPts = new org.opencv.core.MatOfPoint2f(
            corners.get(0),
            corners.get(1),
            corners.get(2),
            corners.get(3)
        );
        org.opencv.core.MatOfPoint2f dstPts = new org.opencv.core.MatOfPoint2f(
            new org.opencv.core.Point(0, 0),
            new org.opencv.core.Point(outputWidth - 1, 0),
            new org.opencv.core.Point(outputWidth - 1, outputHeight - 1),
            new org.opencv.core.Point(0, outputHeight - 1)
        );

        Mat transform = new Mat();
        org.opencv.core.MatOfPoint2f srcCandidate = new org.opencv.core.MatOfPoint2f();
        org.opencv.core.MatOfPoint2f warpedCandidate = new org.opencv.core.MatOfPoint2f();
        try {
            transform = org.opencv.imgproc.Imgproc.getPerspectiveTransform(srcPts, dstPts);
            srcCandidate.fromList(sourcePoints);
            org.opencv.core.Core.perspectiveTransform(srcCandidate, warpedCandidate, transform);
            warpedPoints.addAll(warpedCandidate.toList());
        } finally {
            transform.release();
            srcPts.release();
            dstPts.release();
            srcCandidate.release();
            warpedCandidate.release();
        }

        return warpedPoints;
    }
}


