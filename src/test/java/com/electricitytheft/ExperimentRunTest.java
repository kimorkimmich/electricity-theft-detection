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

    private static void simulateCalls(ExperimentRun run, ExperimentPlan plan) throws IOException {
        for (var fit : plan.fits()) {
            run.checkFit(fit.trial(), fit.validationFold(), fit.rounds(), fit.parameters());
        }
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
            simulateCalls(run, plan);
            artifacts(run, rows);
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
        assertEquals(1, doc.get("schemaVersion").asInt());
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
        var receipt = ExperimentRun.execute(access, SHORTLIST, XGBoostShortlistEvaluator.plan(access), ref, run -> {
            assertEquals(10, run.predictions().size());
            Files.writeString(run.artifacts().resolve("threshold_topk_results.csv"), "fixture");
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
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> simulateCalls(run, plan)));
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            simulateCalls(run, plan);
            artifacts(run, predictions());
            Files.writeString(run.artifacts().resolve("unexpected.csv"), "extra");
        }));
    }

    @Test
    public void neverOverwritesExistingManifest() throws Exception {
        refused(() -> ExperimentRun.execute(access, OPTIMIZED, plan, run -> {
            simulateCalls(run, plan);
            artifacts(run, predictions());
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
        Files.writeString(dir.resolve(OOF), predictions().replace("0.25", "0.75"));
        rejectParent(r.id(), r.manifestSha256());
        Files.writeString(dir.resolve(OOF), predictions());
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
                "featureSchema", "metrics", "type", "prediction", "outputs", "parents", "crossValidation")) {
            var modified = original.deepCopy();
            modified.remove(field);
            Files.write(path, json.writeValueAsBytes(modified));
            rejectParent(r.id(), hash(path));
        }
        Files.write(path, json.writeValueAsBytes(original.deepCopy().put("schemaVersion", 2)));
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
            simulateCalls(run, plan);
            artifacts(run, predictions());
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
}
