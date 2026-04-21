package edu.laman.omr_v2.stage;

import edu.laman.omr.AnswerInterpreter;

import java.util.Map;

/**
 * Stage 8: interpret answers from per-question bubble scores.
 */
public class InterpretationStage {
    private final AnswerInterpreter interpreter;

    public InterpretationStage(AnswerInterpreter interpreter) {
        this.interpreter = interpreter;
    }

    public Map<Integer, String> run(Map<Integer, Map<String, Double>> scores) {
        return interpreter.interpretAllQuestions(scores);
    }

    public Map<Integer, String> lastDiagnostics() {
        return interpreter.getLastInvalidReasons();
    }
}

