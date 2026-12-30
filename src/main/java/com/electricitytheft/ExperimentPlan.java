package com.electricitytheft;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.DoubleFunction;

/** Configurations are planned before any native fit and checked at the call site. */
record ExperimentPlan(String algorithm, String implementation, String methodology,
                      Map<String, Object> settings, List<Fit> fits) {
    record Fit(int trial, int validationFold, int rounds, Map<String, Object> parameters) {}

    static List<Double> classRatios(DevelopmentDataAccess access) {
        int[] positives = new int[5];
        int[] negatives = new int[5];
        for (var assignment : access.assignments().values()) {
            for (int fold = 0; fold < 5; fold++) {
                if (fold != assignment.fold()) {
                    if (assignment.label() == 1) positives[fold]++;
                    else negatives[fold]++;
                }
            }
        }
        List<Double> ratios = new ArrayList<>();
        for (int fold = 0; fold < 5; fold++) ratios.add((double) negatives[fold] / positives[fold]);
        return ratios;
    }

    static List<Fit> folds(List<Double> ratios, int trial, int rounds,
                           DoubleFunction<Map<String, Object>> parameters) {
        List<Fit> fits = new ArrayList<>();
        for (int fold = 0; fold < ratios.size(); fold++) {
            fits.add(new Fit(trial, fold, rounds, Map.copyOf(parameters.apply(ratios.get(fold)))));
        }
        return List.copyOf(fits);
    }

    static ExperimentPlan training(String methodology, Map<String, Object> settings, List<Fit> fits) {
        return new ExperimentPlan("XGBoost", "XGBoost4J", methodology, settings, List.copyOf(fits));
    }

    static ExperimentPlan screening(String methodology, Map<String, Object> settings) {
        return new ExperimentPlan("Tier-1 OOF screening", "POWER GUARD Java", methodology, settings, List.of());
    }
}
