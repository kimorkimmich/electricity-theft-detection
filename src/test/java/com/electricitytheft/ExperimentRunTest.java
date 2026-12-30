package com.electricitytheft;

import static com.electricitytheft.ExperimentRun.Type.*;
import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ObjectNode;

public class ExperimentRunTest {
    @Rule public TemporaryFolder temporary = new TemporaryFolder();
    private final ObjectMapper json = new ObjectMapper();
    private SyntheticDevelopment fixture;
    private DevelopmentDataAccess access;
    private ExperimentPlan plan;

    @Before
    public void setup() throws Exception {
        fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        fixture.variant = "CAPPED";
        fixture.put(PreprocessingVariant.CAPPED.featureName(), features());
        access = fixture.open();
        plan = XGBoostOptimizedTrainer.plan(access);
    }

    // Ten consumers with identical features and balanced folds yield one tied native score.
    // Use an independently specified table, without running any threshold search.
    private void nativeArtifacts(ExperimentRun run, String rows) throws Exception {
        double score = -1;
        for (var fit : plan.fits()) {
            try (var result = run.fit(fit.trial(), fit.validationFold(), fit.rounds(), fit.parameters())) {
                if (score < 0) score = result.rows().getFirst().score();
                for (var row : result.rows()) assertEquals(score, row.score(), 0);
            }
        }
        Path dir = run.artifacts();
        Files.writeString(dir.resolve(OOF), rows.replace("0.25", Double.toString(score)));
        String header = "threshold,tn,fp,fn,tp,accuracy,precision,recall,f1,f2,fpr,shortlist_rate,workload_reduction\n";
        String all = score + ",0,5,0,5,0.5,0.5,1,0.66666667,0.83333333,1,1,0\n";
        Files.writeString(dir.resolve("threshold_sweep.csv"), header
                + Math.nextUp(score) + ",5,0,5,0,0.5,0,0,0,0,0,0,1\n" + all);
        var candidates = new StringBuilder("criterion," + header);
        for (String name : List.of("MAX_F1", "MAX_F2", "THRESHOLD_AT_RECALL_80", "THRESHOLD_AT_RECALL_85",
                "THRESHOLD_AT_RECALL_90", "THRESHOLD_AT_RECALL_95", "THRESHOLD_AT_RECALL_98")) {
            candidates.append(name).append(",").append(all);
        }
        Files.writeString(dir.resolve("threshold_candidates.csv"), candidates);
        var folds = new StringBuilder("fold,average_precision,roc_auc,training_seconds,inference_seconds\n");
        var top = new StringBuilder("fold,top_percent_of_all_consumers,total,requested_k,realized_k,"
                + "cutoff_score,additional_tied_consumers,positives,captured,missed,"
                + "precision,recall,lift,workload_reduction\n");
        var summary = new StringBuilder("top_percent_of_all_consumers,mean_precision,sd_precision,"
                + "mean_recall,sd_recall,mean_lift,sd_lift,mean_workload_reduction\n");
        for (int i = 0; i < 5; i++) {
            folds.append(i + ",0.5,0.5,0,0\n");
            for (int percent : List.of(10, 15, 20, 25, 30)) {
                top.append(i + "," + percent + ",2,1,2," + score + ",1,1,1,0,0.5,1,1,0\n");
                if (i == 0) summary.append(percent + ",0.5,0,1,0,1,0,0\n");
            }
        }
        Files.writeString(dir.resolve("fold_summary.csv"), folds);
        Files.writeString(dir.resolve("topk_per_fold.csv"), top);
        Files.writeString(dir.resolve("topk_summary.csv"), summary);
    }

    private static void artifacts(ExperimentRun run, String rows) throws IOException {
        for (String name : OPTIMIZED.outputs) {
            Files.writeString(run.artifacts().resolve(name), name.equals(OOF) ? rows : "synthetic\n",
                    StandardOpenOption.CREATE_NEW);
        }
    }

    private ExperimentRun.Receipt produce(String rows) throws Exception {
        return ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            assertTrue(Files.isRegularFile(run.artifacts().getParent().resolve("running.json")));
            assertFalse(Files.exists(run.artifacts().getParent().resolve("completed.json")));
            nativeArtifacts(run, rows);
        });
    }

    private Path directory(ExperimentRun.Receipt receipt) throws IOException {
        return access.experiments().resolve(receipt.id());
    }

    private ObjectNode read(Path path) throws IOException {
        return (ObjectNode) json.readTree(Files.readAllBytes(path));
    }

    @FunctionalInterface
    interface Action { void run() throws Exception; }

    private void refused(Action action) throws Exception {
        try {
            action.run();
            fail("Expected an integrity failure");
        } catch (IOException expected) {
            // Other exceptions must fail the test.
        }
    }

    private void rejectParent(String id, String pin) throws Exception {
        refused(() -> ExperimentRun.execute(access, SHORTLIST, XGBoostShortlistEvaluator.plan(access),
                new ExperimentRun.Parent(id, pin), run -> fail("Unauthorized callback")));
    }

    @Test
    public void publishesUniqueRunsWithoutReplacingPriorArtifacts() throws Exception {
        var first = produce(predictions());
        var second = produce(predictions());
        assertFalse(first.id().equals(second.id()));
        Path manifest = directory(first).resolve("completed.json");
        assertEquals(first.manifestSha256(), hash(manifest));
        var doc = read(manifest);
        assertEquals(3, doc.get("schemaVersion").asInt());
        assertEquals("SYNTHETIC", doc.path("inputScope").asText());
        assertEquals(5, doc.path("successfulFits").size());
        assertEquals(2, doc.at("/successfulFits/0/predictionCount").asInt());
        for (String field : List.of("trainingIdsSha256", "validationIdsSha256", "predictionsSha256")) {
            assertTrue(doc.at("/successfulFits/0/" + field).asText().matches("[0-9a-f]{64}"));
        }
        assertEquals("1", doc.at("/environment/native/nthread").asText());
        if (doc.at("/environment/dirty").asBoolean()) {
            assertEquals("DEVELOPMENT", doc.at("/environment/executionClass").asText());
        }
        assertEquals("UNAVAILABLE", doc.at("/environment/native/nativeVersion").asText());
        assertEquals(1, doc.at("/configuration/fits/0/parameters/nthread").asInt());
        assertEquals(0.5, doc.at("/pooledMetrics/ap").asDouble(), 0);
        assertTrue(doc.at("/environment/sourceSha256").asText().matches("[0-9a-f]{64}"));
        assertTrue(doc.at("/environment/compiledSha256").asText().matches("[0-9a-f]{64}"));
        assertEquals(first.id(), doc.get("id").asText());
        assertEquals("completed", doc.get("status").asText());
        assertFalse(Instant.parse(doc.get("finishedUtc").asText()).isBefore(Instant.parse(doc.get("startedUtc").asText())));
        assertEquals(fixture.pin, doc.at("/inputs/manifestSha256").asText());
        assertEquals("UNAVAILABLE", doc.at("/inputs/sourceRawSha256").asText());
        assertEquals("UNVERIFIED", doc.get("historicalProvenance").asText());
        assertEquals(17, doc.at("/featureSchema/orderedNames").size());
        assertEquals(5, doc.at("/configuration/fits").size());
        assertEquals(94, doc.at("/configuration/fits/0/trial").asInt());
        assertEquals(42, doc.at("/configuration/fits/0/parameters/seed").asInt());
        assertEquals(10, doc.at("/prediction/coverage").asInt());
        assertEquals(first.id(), doc.at("/prediction/producerId").asText());
        assertEquals(hash(directory(first).resolve("artifacts").resolve(OOF)), doc.at("/prediction/sha256").asText());
        assertEquals(doc.get("configurationSha256"), read(directory(second).resolve("completed.json"))
                .get("configurationSha256"));
        assertFalse(doc.toString().contains(fixture.root.toString().replace("\\", "\\\\")));
    }

    @Test
    public void acceptsPinnedOptimizedParentAndRecordsDependency() throws Exception {
        var parent = produce(predictions());
        var ref = new ExperimentRun.Parent(parent.id(), parent.manifestSha256());
        var receipt = ExperimentRun.execute(access, SHORTLIST, ExperimentPlan.screening(
                "Synthetic fixed cutoff", Map.of("thresholds", new double[]{0.0},
                        "historicalNominalRecallPercent", new int[]{90}, "topPercent", new int[]{100})), ref, run -> {
            assertEquals(10, run.predictions().size());
            String cutoff = Double.toString(run.predictions().getFirst().score());
            Files.writeString(run.artifacts().resolve("threshold_topk_results.csv"),
                    "historical_nominal_recall_percent,threshold,top_percent_of_survivors,total,total_fraud,"
                    + "threshold_passed,threshold_fraud,forwarded,tp,fp,tn,fn,precision,overall_recall,"
                    + "conditional_recall,lift,fpr,workload_reduction," + InclusiveTopK.SCREEN_COLUMNS
                    + "\n90,0,100,10,5,10,5,10,5,5,0,0,0.5,1,1,1,1,0,10,10,0" + ("," + cutoff).repeat(5) + "\n");
        });
        var doc = read(directory(receipt).resolve("completed.json"));
        assertEquals(parent.id(), doc.at("/parents/0/id").asText());
        assertEquals(parent.manifestSha256(), doc.at("/parents/0/manifestSha256").asText());
        assertEquals(hash(directory(parent).resolve("artifacts").resolve(OOF)), doc.at("/parents/0/sha256").asText());
        rejectParent(receipt.id(), receipt.manifestSha256());
    }

    @Test
    public void recordsFailureWithoutPublishingPartialOutputs() throws Exception {
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            Files.writeString(run.artifacts().resolve(OOF), "partial");
            throw new IOException("sensitive detail");
        }));
        Path path;
        try (var dirs = Files.list(access.experiments())) {
            path = dirs.findFirst().orElseThrow();
        }
        assertFalse(Files.exists(path.resolve("completed.json")));
        var doc = read(path.resolve("failed.json"));
        assertEquals("failed", doc.get("status").asText());
        assertFalse(doc.toString().contains("sensitive detail"));
        rejectParent(path.getFileName().toString(), hash(path.resolve("failed.json")));
    }

    @Test
    public void rejectsUnfinishedAndUnexpectedArtifacts() throws Exception {
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> artifacts(run, predictions())));
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            var fit = plan.fits().getFirst();
            for (int i = 0; i < 5; i++) run.checkFit(94, 0, fit.rounds(), fit.parameters());
            artifacts(run, predictions());
        }));
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            nativeArtifacts(run, predictions());
            Files.writeString(run.artifacts().resolve("unexpected.csv"), "extra");
        }));
    }

    @Test
    public void neverOverwritesExistingManifest() throws Exception {
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            nativeArtifacts(run, predictions());
            Files.writeString(run.artifacts().getParent().resolve("completed.json"), "reserved");
        }));
        try (var dirs = Files.list(access.experiments())) {
            assertEquals("reserved", Files.readString(dirs.findFirst().orElseThrow().resolve("completed.json")));
        }
    }

    @Test
    public void rejectsModifiedPredictionsAndSiblingArtifacts() throws Exception {
        var r = produce(predictions());
        Path dir = directory(r).resolve("artifacts");
        String original = Files.readString(dir.resolve(OOF));
        Files.writeString(dir.resolve(OOF), predictions().replace("0.25", "0.75"));
        rejectParent(r.id(), r.manifestSha256());
        Files.writeString(dir.resolve(OOF), original);
        Files.writeString(dir.resolve("fold_summary.csv"), "different");
        rejectParent(r.id(), r.manifestSha256());
    }

    @Test
    public void rejectsInvalidReferencesAndHistoricalFiles() throws Exception {
        fixture.put(OOF, predictions());
        // The Phase 1A fixture helper binds OOF to its historical feature filename.
        Path manifest = fixture.root.resolve(DevelopmentDataAccess.MANIFEST);
        var metadata = read(manifest);
        metadata.put("oofFeatureSha256", fixture.hashes.get(PreprocessingVariant.CAPPED.featureName()));
        fixture.pin = hash(Files.write(manifest, json.writeValueAsBytes(metadata)));
        access = fixture.open();
        assertEquals(10, XGBoostDataLoader.loadPredictions(access).size());
        for (String id : List.of("../holdout", "results", UUID.randomUUID().toString())) {
            rejectParent(id, fixture.pin);
        }
        rejectParent(null, null);
        var r = produce(predictions());
        rejectParent(r.id(), "0".repeat(64));
        rejectParent(r.id(), null);
        rejectParent(r.id(), hash(directory(r).resolve("running.json")));
    }

    @Test
    public void rejectsUnsupportedSchemaAndMissingMetadataEvenWithNewPin() throws Exception {
        var r = produce(predictions());
        var path = directory(r).resolve("completed.json");
        var original = read(path);
        for (String field : List.of("schemaVersion", "startedUtc", "environment", "configuration",
                "featureSchema", "metrics", "successfulFits", "pooledMetrics", "type", "prediction", "outputs", "parents", "crossValidation")) {
            var modified = original.deepCopy();
            modified.remove(field);
            Files.write(path, json.writeValueAsBytes(modified));
            rejectParent(r.id(), hash(path));
        }
        Files.write(path, json.writeValueAsBytes(original.deepCopy().put("schemaVersion", 1)));
        rejectParent(r.id(), hash(path));
        Files.write(path, json.writeValueAsBytes(original.deepCopy().put("status", "running")));
        rejectParent(r.id(), hash(path));
    }

    @Test
    public void rejectsIncompatibleInputsAndModelConfiguration() throws Exception {
        var r = produce(predictions());
        var path = directory(r).resolve("completed.json");
        var original = read(path);
        for (String field : List.of("featureSha256", "assignmentSha256", "manifestSha256", "variant")) {
            var modified = original.deepCopy();
            ((ObjectNode) modified.get("inputs")).put(field, "0".repeat(64));
            Files.write(path, json.writeValueAsBytes(modified));
            rejectParent(r.id(), hash(path));
        }
        ((ObjectNode) original.at("/configuration/fits/0/parameters")).put("seed", 99);
        Files.write(path, json.writeValueAsBytes(original));
        rejectParent(r.id(), hash(path));
    }

    @Test
    public void rejectsBadCoverageLabelsAndFoldsBeforePublication() throws Exception {
        for (String rows : List.of(predictions().replace("C1,", "C0,"), predictions().replace("C1,", "H,"),
                predictions().replace("C0,0,0,", "C0,1,0,"), predictions().replace("C0,0,0,", "C0,0,1,"),
                predictions().replace("C0,0,0,0.25\n", ""), predictions().replace("0.25", "NaN"))) {
            refused(() -> produce(rows));
        }
    }

    @Test
    public void rejectsRehashedInvalidPredictionsAtConsumption() throws Exception {
        var r = produce(predictions());
        Path path = directory(r).resolve("completed.json");
        Path scores = directory(r).resolve("artifacts").resolve(OOF);
        Files.writeString(scores, predictions().replace("C0,0,0,", "H,0,0,"));
        var doc = read(path);
        ((ObjectNode) doc.get("outputs")).put(OOF, hash(scores));
        ((ObjectNode) doc.get("prediction")).put("sha256", hash(scores));
        Files.write(path, json.writeValueAsBytes(doc));
        rejectParent(r.id(), hash(path));
    }

    @Test
    public void rejectsActualFitDriftAndMissingConfiguration() throws Exception {
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run ->
                run.checkFit(94, 0, 1, plan.fits().getFirst().parameters())));
        refused(() -> ExperimentRun.execute(access, OPTIMIZED,
                new ExperimentPlan("", "", "", Map.of(), List.of()), run -> fail()));
    }

    @Test
    public void blocksHistoricalFeaturesAndChangedProvisionedData() throws Exception {
        var old = new SyntheticDevelopment(temporary.newFolder().toPath());
        old.put(FEATURES, features());
        refused(() -> old.open().experimentInputs());
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            nativeArtifacts(run, predictions());
            Files.writeString(fixture.root.resolve(ASSIGN), assignments().replace("C0", "H"));
        }));
    }

    @Test
    public void serializesConfigurationDeterministically() throws Exception {
        assertArrayEquals(ExperimentManifest.serialize(plan),
                ExperimentManifest.serialize(XGBoostOptimizedTrainer.plan(fixture.open())));
        assertArrayEquals(ExperimentManifest.serialize(Map.of("a", 1, "b", 2)),
                ExperimentManifest.serialize(Map.of("b", 2, "a", 1)));
        assertEquals(5, XGBoostTrainer.plan(access).fits().size());
        assertEquals(plan.fits(), XGBoostFeatureImportance.plan(access).fits());
        assertEquals(0.9, XGBoostTier1Finalizer.plan(access, 0.9, 1).settings().get("target"));
    }

    @Test
    public void rejectsSubstitutedFiniteScoresAndInvalidSiblingMetrics() throws Exception {
        refused(() -> produce(predictions().replace("0.25", "0.75")));
        for (String replacement : List.of("placeholder", "incorrect AP")) {
            refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
                nativeArtifacts(run, predictions());
                Path summary = run.artifacts().resolve("fold_summary.csv");
                Files.writeString(summary, replacement.equals("placeholder") ? replacement
                        : Files.readString(summary).replace("0.5,0.5", "0.8,0.5"));
            }));
        }
    }

    @Test
    public void nativeImportanceWriterPreservesFrozenFoldKeys() throws Exception {
        var receipt = ExperimentRun.execute(access, IMPORTANCE, XGBoostFeatureImportance.plan(access),
                run -> XGBoostFeatureImportance.perform(access, run));
        var rows = Files.readAllLines(directory(receipt).resolve("artifacts/feature_importance_per_fold.csv"));
        assertEquals(86, rows.size());
        for (int i = 0; i < 85; i++) assertTrue(rows.get(i + 1).startsWith((i / 17) + ","));
    }

    @Test
    public void tamperedFitMembershipFailsEvenWithNewParentPin() throws Exception {
        var receipt = produce(predictions());
        Path path = directory(receipt).resolve("completed.json");
        var doc = read(path);
        ((ObjectNode) doc.at("/successfulFits/0")).put("trainingIdsSha256", "f".repeat(64));
        Files.write(path, json.writeValueAsBytes(doc));
        rejectParent(receipt.id(), hash(path));
    }

    @Test
    public void failedNativeCallCannotRecordSuccess() throws Exception {
        var fits = new java.util.ArrayList<>(plan.fits());
        var first = fits.getFirst();
        var invalid = new java.util.HashMap<>(first.parameters());
        invalid.put("objective", "synthetic_invalid_objective");
        fits.set(0, new ExperimentPlan.Fit(94, 0, first.rounds(), invalid));
        var badPlan = ExperimentPlan.training(plan.methodology(), plan.settings(), fits);
        try {
            ExperimentRun.execute(access, OPTIMIZED, badPlan, run -> {
                try (var ignored = run.fit(94, 0, first.rounds(), invalid)) {
                    fail("Native library accepted invalid objective");
                }
            });
            fail();
        } catch (ml.dmlc.xgboost4j.java.XGBoostError expected) {
            try (var paths = Files.list(access.experiments())) {
                Path dir = paths.findFirst().orElseThrow();
                assertFalse(Files.exists(dir.resolve("completed.json")));
                assertEquals(0, read(dir.resolve("failed.json")).path("successfulFits").size());
            }
        }
    }

    @Test
    public void distinguishesFixedFeasibleAndImpossibleSyntheticBudgets() throws Exception {
        var parent = produce(predictions());
        var ref = new ExperimentRun.Parent(parent.id(), parent.manifestSha256());
        // Fixed 50% target requests five places. All ten scores tie, so even nine places are insufficient.
        for (double budget : List.of(0.01, 0.5, 0.9, 1.0)) {
            var policy = ExperimentPlan.screening("Synthetic single fixed policy", Map.of("target", 0.9,
                    "budget", budget, "initialRecallPercent", new int[]{90}, "topPercent", new int[]{50}));
            var result = ExperimentRun.execute(access, FINALIZATION, policy, ref,
                    run -> XGBoostTier1Finalizer.perform(run, 0.9, budget, new int[]{90}, new int[]{50}));
            var artifacts = directory(result).resolve("artifacts");
            var csv = Files.readAllLines(artifacts.resolve("all_configurations.csv")).get(1);
            assertTrue(csv.contains(",5,10,5,"));
            assertTrue(csv.endsWith(budget == 1 ? ",FEASIBLE" : ",INFEASIBLE"));
            if (budget == 1) {
                var rows = Files.readAllLines(artifacts.resolve("tier2_development_consumers.csv"));
                assertEquals(11, rows.size());
                assertTrue(rows.stream().skip(1).allMatch(row -> row.endsWith(",1")));
            }
            var doc = read(directory(result).resolve("completed.json"));
            assertEquals(budget == 1 ? "SELECTED" : "INFEASIBLE", doc.path("selectionOutcome").asText());
            assertEquals(budget == 1, result.shortlistAvailable());
            assertEquals(budget == 1, doc.path("shortlistAvailable").asBoolean());
            assertEquals(budget == 1, Files.exists(directory(result).resolve("artifacts/tier2_development_consumers.csv")));
            rejectParent(result.id(), result.manifestSha256());
        }
    }
}
