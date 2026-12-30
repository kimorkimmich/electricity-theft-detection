package com.electricitytheft;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import org.junit.Test;
import static org.junit.Assert.*;
import com.electricitytheft.XGBoostDataLoader.Prediction;

public class XGBoostMetricsTest {
    @Test
    public void groupedAveragePrecisionAndRocGiveHalfCreditForRocTies() {
        var rows = List.of(new Prediction("A", 0, 1, .9), new Prediction("B", 0, 0, .9),
                new Prediction("C", 0, 1, .2), new Prediction("D", 0, 0, .1));
        var scores = rows.stream().mapToDouble(Prediction::score).toArray();
        var labels = rows.stream().mapToInt(Prediction::label).toArray();
        var optimized = rows.stream().map(p -> new XGBoostOptimizedTrainer.Prediction(
                p.consumerId(), p.fold(), p.label(), p.score())).toList();
        assertEquals(7.0 / 12, XGBoostTrainer.averagePrecision(scores, labels), 1e-14);
        assertEquals(7.0 / 12, XGBoostOptimizedTrainer.averagePrecision(optimized), 1e-14);
        assertEquals(5.0 / 8, XGBoostOptimizedTrainer.rocAuc(optimized), 1e-14);
        assertEquals(7.0 / 12, PredictionMetrics.calculate(rows).ap(), 1e-14);
        assertEquals(5.0 / 8, PredictionMetrics.calculate(rows).roc(), 1e-14);
    }

    @Test
    public void confusionMetricsUsePopulationDenominators() {
        var m = XGBoostTrainer.calculateMetrics(6, 2, 1, 3);
        assertEquals(.75, m.accuracy(), 0);
        assertEquals(.6, m.precision(), 0);
        assertEquals(.75, m.recall(), 0);
        assertEquals(2.0 / 3, m.f1(), 1e-14);
        assertEquals(5.0 / 7, m.f2(), 1e-14);
        assertEquals(.25, m.fpr(), 0);
        assertEquals(7.0 / 12, m.workloadReduction(), 1e-14);
    }

    @Test
    public void tiedCutoffIsInclusiveAndRankingIndependentOfFileOrder() {
        var rows = new ArrayList<>(List.of(new Prediction("B", 0, 0, .7), new Prediction("A", 0, 1, .7),
                new Prediction("C", 0, 1, .1), new Prediction("D", 0, 0, .1)));
        for (int i = 0; i < 4; i++) {
            Collections.rotate(rows, 1);
            var top = XGBoostTrainer.evaluateTopK(0, rows.stream().mapToDouble(Prediction::score).toArray(),
                    rows.stream().mapToInt(Prediction::label).toArray(), 0.5);
            assertEquals(2, top.k());
            var one = XGBoostTrainer.evaluateTopK(0, rows.stream().mapToDouble(Prediction::score).toArray(),
                    rows.stream().mapToInt(Prediction::label).toArray(), 0.25);
            assertEquals(1, one.selection().requestedK());
            assertEquals(2, one.k());
            assertEquals(1, one.selection().additionalTiedConsumers());
            assertEquals(.7, one.selection().cutoffScore(), 0);
            assertEquals(1, one.captured());
            var screen = XGBoostShortlistEvaluator.evaluate(rows, 90, .7, 50);
            assertEquals(2, screen.thresholdPassed());
            assertEquals(2, screen.forwarded());
            assertEquals(1, screen.selection().requestedK());
            assertEquals(1, screen.selection().additionalTiedConsumers());
            assertEquals(1, screen.tp());
            assertEquals(.5, screen.recall(), 0);
            assertEquals(.5, screen.precision(), 0);
            assertEquals(1, screen.conditionalRecall(), 0);
            assertEquals(1, screen.lift(), 0);
            assertEquals(.5, screen.workloadReduction(), 0);
        }
    }

    @Test
    public void allScoresEqualIncludesEveryoneRegardlessOfIdOrLabel() {
        var rows = List.of(new Prediction("Z", 0, 1, .4), new Prediction("A", 0, 0, .4),
                new Prediction("B", 0, 0, .4), new Prediction("X", 0, 1, .4));
        var screen = XGBoostShortlistEvaluator.evaluate(rows, 90, .4, 25);
        assertEquals(1, screen.selection().requestedK());
        assertEquals(4, screen.forwarded());
        assertEquals(3, screen.selection().additionalTiedConsumers());
        assertEquals(0, screen.workloadReduction(), 0);
        assertEquals(1, screen.recall(), 0);
    }

    @Test
    public void noEligibleConsumersHaveNoCutoff() {
        var rows = List.of(new Prediction("A", 2, 1, .1), new Prediction("B", 2, 0, .2));
        var empty = XGBoostShortlistEvaluator.evaluate(rows, 90, .3, 50);
        assertEquals(0, empty.selection().requestedK());
        assertEquals(0, empty.forwarded());
        assertEquals(0, empty.selection().additionalTiedConsumers());
        assertEquals(1, empty.workloadReduction(), 0);
        assertEquals("0,0,0,NA,NA,NA,NA,NA", empty.selection().csv());
    }

    @Test
    public void optimizedTrainerRetainsOnlyScoresAtOrAboveBoundary() {
        var rows = List.of(new XGBoostOptimizedTrainer.Prediction("W", 0, 1, .9),
                new XGBoostOptimizedTrainer.Prediction("Y", 0, 0, .4),
                new XGBoostOptimizedTrainer.Prediction("Z", 0, 1, .4),
                new XGBoostOptimizedTrainer.Prediction("A", 0, 0, Math.nextDown(.4)));
        var result = XGBoostOptimizedTrainer.evaluateTopK(rows, 0, .5);
        assertEquals(new InclusiveTopK(2, 3, .4, 1, .25), result.selection());
        assertEquals(2.0 / 3, result.precision(), 0);
        assertEquals(1, result.recall(), 0);
    }

    @Test
    public void nativeFitSeparatesTwoSyntheticGroupsInOriginalValidationOrder() throws Exception {
        var data = new ArrayList<XGBoostDataLoader.Consumer>();
        for (int i = 0; i < 20; i++) {
            float[] features = new float[17];
            features[0] = i % 2;
            data.add(new XGBoostDataLoader.Consumer("S" + i, i % 2, features, i / 4));
        }
        var spec = new ExperimentPlan.Fit(1, 0, 2, java.util.Map.of("objective", "binary:logistic",
                "tree_method", "hist", "nthread", NativeFold.THREADS, "seed", 42));
        try (var fold = new NativeFold(data, 0); var fit = fold.train(spec)) {
            assertEquals(4, fit.rows().size());
            for (int i = 0; i < 4; i++) {
                var row = fit.rows().get(i);
                assertEquals("S" + i, row.consumerId());
                assertEquals(i % 2 == 1, row.score() > .5);
            }
            assertEquals(1.0, fit.evidence().averagePrecision(), 0);
            assertEquals(1.0, fit.evidence().rocAuc(), 0);
            assertFalse(fit.evidence().trainingIdsSha256().equals(fit.evidence().validationIdsSha256()));
        }
    }

    @Test
    public void nativeOutputRequiresExactlyOneProbabilityPerRow() throws Exception {
        NativeFold.validate(new float[][]{{0}, {1}}, 2);
        for (float[][] invalid : new float[][][]{null, {}, {null}, {{}}, {{0, 1}}, {{0}, {1}},
                {{Float.NaN}}, {{Float.POSITIVE_INFINITY}}, {{-1}}, {{1.01f}}}) {
            SyntheticDevelopment.rejects(() -> NativeFold.validate(invalid, 1));
        }
    }
}
