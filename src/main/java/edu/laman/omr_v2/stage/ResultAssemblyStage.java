package edu.laman.omr_v2.stage;

import edu.laman.omr.model.QuestionRegion;
import edu.laman.omr.model.ScanResult;

import java.util.List;
import java.util.Map;

/**
 * Stage 9: assemble {@link ScanResult} from intermediate values.
 */
public class ResultAssemblyStage {

    public void populate(ScanResult result,
                         Map<Integer, String> answers,
                         Map<Integer, Map<String, Double>> scores,
                         Map<Integer, String> diagnostics,
                         List<QuestionRegion> questions) {
        if (result == null) {
            return;
        }

        if (answers != null) {
            for (Map.Entry<Integer, String> entry : answers.entrySet()) {
                result.addAnswer(entry.getKey(), entry.getValue());
            }
        }

        if (questions != null) {
            for (QuestionRegion region : questions) {
                if (region == null) {
                    continue;
                }
                // Keep label-building local to layout for now. v2 will move this into a dedicated assembler.
                int q = region.getQuestionNumber();
                result.addQuestionLabel(q, (region.getSectionIndex() > 0 ? ("S" + region.getSectionIndex() + "-Q" + region.getSectionQuestionNumber()) : ("Q" + q)));
            }
        }

        if (scores != null) {
            for (Map.Entry<Integer, Map<String, Double>> entry : scores.entrySet()) {
                result.addScores(entry.getKey(), entry.getValue());
            }
        }

        if (diagnostics != null) {
            for (Map.Entry<Integer, String> entry : diagnostics.entrySet()) {
                result.addAnswerDiagnostic(entry.getKey(), entry.getValue());
            }
        }

        result.setSuccessful(true);
    }
}

