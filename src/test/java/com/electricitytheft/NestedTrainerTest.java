package com.electricitytheft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import static org.junit.Assert.*;
import static com.electricitytheft.NestedScreening.*;
import com.electricitytheft.XGBoostDataLoader.Consumer;
import com.electricitytheft.XGBoostDataLoader.Prediction;

public class NestedTrainerTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    private static List<Consumer> fixture(boolean informative, boolean mutate) {
        var data = new ArrayList<Consumer>();
        for (int fold = 0; fold < 5; fold++) {
            for (int i = 0; i < 40; i++) {
                float[] features = new float[17];
                Arrays.fill(features, informative ? i : 1);
                int label = i >= 30 + fold ? 1 : 0;
                if (mutate && fold == 0) label = 1 - label;
                data.add(new Consumer("item" + (fold * 40 + i), label, features, fold));
            }
        }
        if (informative) Collections.reverse(data);
        return data;
    }

    private Path root() { return tmp.getRoot().toPath(); }

    interface Attempt { void run() throws Exception; }
    private static void rejected(Attempt action) throws Exception {
        try {
            action.run();
            fail("Expected rejection");
        } catch (IOException expected) {
            // fail closed
        }
    }

    @Test public void nativeSelectionUsesOnlyAllowedConsumersAndSealsEvidence() throws Exception {
        var data = fixture(false, false);
        var first = NestedTrainer.synthetic(root(), data, fixture(true, false), null);
        var changed = NestedTrainer.synthetic(root(), fixture(false, true), fixture(true, true), null);
        assertEquals(165, first.fits().size());
        assertEquals(first.locks().getFirst(), changed.locks().getFirst());
        assertTrue(first.locks().getFirst().winner().startsWith("UNCAPPED-"));
        assertEquals(first.outer().getFirst().predictions().stream().map(Prediction::score).toList(),
                changed.outer().getFirst().predictions().stream().map(Prediction::score).toList());
        var seen = new HashSet<String>();
        var order = Comparator.comparing((Consumer c) -> c.consumerId);
        for (var fit : first.fits()) {
            int outer = fit.outer(), validation = fit.configuration().validationFold();
            boolean refit = fit.stage().equals("REFIT");
            assertEquals(refit, outer == validation);
            var train = data.stream().filter(c -> c.fold != outer && c.fold != validation).sorted(order).toList();
            var held = data.stream().filter(c -> c.fold == validation).sorted(order).toList();
            assertEquals(refit ? 160 : 120, train.size());
            assertEquals(NativeFold.membership(train), fit.nativeEvidence().trainingIdsSha256());
            assertEquals(NativeFold.membership(held), fit.nativeEvidence().validationIdsSha256());
            assertEquals(40, fit.nativeEvidence().predictionCount());
            int positives = train.stream().mapToInt(c -> c.label).sum();
            double multiplier = fit.configuration().trial() == 94 ? .1 : 1;
            assertEquals((train.size() - positives) / (double) positives * multiplier,
                    (double) fit.configuration().parameters().get("scale_pos_weight"), 0);
            assertEquals(42, fit.configuration().parameters().get("seed"));
            assertEquals(1, fit.configuration().parameters().get("nthread"));
            assertEquals(150, fit.configuration().rounds());
        }
        for (var outer : first.outer()) {
            assertEquals(20, outer.outcomes().size());
            assertEquals(40, outer.predictions().size());
            for (var p : outer.predictions()) {
                assertTrue(seen.add(p.consumerId()));
                var source = data.get(Integer.parseInt(p.consumerId().substring(4)));
                assertEquals(source.fold, p.fold());
                assertEquals(source.label, p.label());
                assertEquals(p.fold(), outer.outer());
            }
        }
        assertEquals(200, seen.size());
        System.out.println("Synthetic nested check: 2 x 165 fits, outer 0 " + first.locks().getFirst().winner()
                + ", inner mean AP " + first.locks().getFirst().meanInnerAp().get(first.locks().getFirst().winner())
                + ", covered " + seen.size());
        NestedTrainer.verify(first.directory(), first.pin(), "SYNTHETIC");
        rejected(() -> NestedTrainer.verify(first.directory(), first.pin(), "DEVELOPMENT"));
        rejected(() -> NestedTrainer.verify(first.directory(), changed.pin(), "SYNTHETIC"));
        Files.writeString(first.directory().resolve("lock-2.json"), "{}");
        rejected(() -> NestedTrainer.verify(first.directory(), first.pin(), "SYNTHETIC"));
    }

    @Test public void benchmarkCannotBeUsedAsEvaluation() throws Exception {
        var run = NestedTrainer.synthetic(root(), fixture(false, false), fixture(true, false), null, true);
        assertEquals(8, run.fits().size());
        assertTrue(run.outer().isEmpty());
        assertFalse(Files.readString(run.directory().resolve("timings.json")).contains("averagePrecision"));
        rejected(() -> NestedTrainer.verify(run.directory(), run.pin(), "SYNTHETIC"));
    }

    @Test public void rejectsIncompatibleInputsAndIncompleteArtifacts() throws Exception {
        var bad = fixture(true, false);
        bad.removeFirst();
        rejected(() -> NestedTrainer.synthetic(root(), fixture(false, false), bad, null));
        rejected(() -> NestedTrainer.synthetic(root(), fixture(false, false), fixture(true, true), null));
        rejected(() -> DevelopmentDataAccess.selection("V2_CAPPED", DevelopmentDataAccess.PHASE_1C_PIN));
        rejected(() -> DevelopmentDataAccess.selection("V1", ReleaseV2.PIN));
        rejected(() -> NestedTrainer.verify(root(), ReleaseV2.PIN, "DEVELOPMENT"));
    }

    private static List<Prediction> batch(int f) {
        return List.of(new Prediction("a" + f, f, 1, .9), new Prediction("b" + f, f, 0, .8),
                new Prediction("c" + f, f, 1, .8), new Prediction("d" + f, f, 0, .6),
                new Prediction("e" + f, f, 1, .2), new Prediction("f" + f, f, 0, .1));
    }

    @Test public void inclusiveMetricsUseRealizedWorkloadAndExactCutoffs() {
        var ranking = new Ranking(batch(0).reversed());
        var policy = new NestedScreening.Rule(Family.THRESHOLD_SURVIVORS, .6, 50);
        var result = ranking.apply(policy, null);
        assertEquals(result, new Ranking(batch(0)).apply(policy, null));
        assertEquals(.8, result.cutoff(), 0);
        assertEquals(2, result.metrics().requestedK());
        assertEquals(3, result.metrics().realizedK());
        assertEquals(1, result.metrics().additionalTies());
        assertEquals(2.0 / 3, result.metrics().recall(), 0);
        assertEquals(2.0 / 3, result.metrics().precision(), 0);
        assertEquals(4.0 / 3, result.metrics().lift(), 0);
        assertEquals(.5, result.metrics().reduction(), 0);
        assertEquals(1, result.metrics().permanentMisses());
        assertEquals("INFEASIBLE", ranking.apply(policy, 2).status());
        assertEquals(3, ranking.apply(new NestedScreening.Rule(Family.THRESHOLD_POPULATION, .6, 50), null).metrics().requestedK());
        var empty = ranking.apply(new NestedScreening.Rule(Family.THRESHOLD_SURVIVORS, 1, 50), null);
        assertEquals(0, empty.metrics().realizedK());
        assertNull(empty.metrics().precision());
        assertNull(empty.cutoff());
        assertEquals(0, ranking.apply(new NestedScreening.Rule(Family.DIRECT_POPULATION, 0, 0), null).metrics().realizedK());
    }

    @Test public void locksOnlyFeasibleParetoPointsAndNeverRetunesOnAssessment() {
        var folds = List.of(batch(1), batch(2), batch(3), batch(4));
        var search = search(folds, null);
        assertEquals(20, search.locks().size());
        for (var lock : search.locks()) {
            assertEquals(20, lock.selected().pooled().realizedK());
            assertTrue(lock.selected().pooled().recall() >= lock.targetPercent() / 100.0);
        }
        for (var front : search.frontiers().values()) {
            int previous = -1, hits = -1;
            for (var p : front) {
                assertTrue(p.pooled().hits() > hits && p.pooled().realizedK() > previous);
                previous = p.pooled().realizedK();
                hits = p.pooled().hits();
            }
        }
        var impossible = search(folds, 3);
        assertTrue(impossible.locks().stream().allMatch(c -> c.status().equals("INFEASIBLE")));
        assertTrue(assess(impossible, batch(0), 3).stream().allMatch(o -> o.assessed() == null));
        var equal = batch(0).stream().map(p -> new Prediction(p.consumerId(), 0, p.label(), .9)).toList();
        assertTrue(assess(search(folds, 5), equal, 5).stream().allMatch(o -> o.status().equals("INFEASIBLE")));
    }
}
