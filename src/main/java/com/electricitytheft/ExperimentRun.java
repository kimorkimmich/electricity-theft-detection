package com.electricitytheft;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;

import static com.electricitytheft.DevelopmentDataAccess.*;
import static com.electricitytheft.ExperimentManifest.*;

/** Single-use run. Files become consumable only through a pinned completed.json. */
final class ExperimentRun {
    enum Type {
        BASELINE(OOF, "fold_summary.csv", "threshold_sweep.csv", "threshold_candidates.csv",
                "topk_per_fold.csv", "topk_summary.csv"),
        OPTIMIZED(OOF, "fold_summary.csv", "threshold_sweep.csv", "threshold_candidates.csv",
                "topk_per_fold.csv", "topk_summary.csv"),
        TUNING("all_trials.csv", "ranked_trials.csv", "best_configuration.csv"),
        IMPORTANCE("feature_importance_per_fold.csv", "feature_importance_summary.csv"),
        SHORTLIST("threshold_topk_results.csv"),
        FINALIZATION("all_configurations.csv", "selected_configuration.csv", "tier2_development_consumers.csv");

        final Set<String> outputs;

        Type(String... files) {
            outputs = Set.of(files);
        }

        boolean downstream() {
            return this == SHORTLIST || this == FINALIZATION;
        }
    }

    record Parent(String id, String manifestSha256) {}
    record Receipt(String id, String manifestSha256) {}

    @FunctionalInterface
    interface Work {
        void perform(ExperimentRun run) throws Exception;
    }

    private final String id = UUID.randomUUID().toString();
    private final Path directory;
    private final ExperimentPlan plan;
    private final Map<String, Object> document;
    private List<XGBoostDataLoader.Prediction> predictions;
    private int checkedFits;

    private ExperimentRun(DevelopmentDataAccess access, Type type, ExperimentPlan plan,
                          Map<String, Object> inputs) throws IOException {
        this.plan = plan;
        document = new TreeMap<>(definition(type, plan, inputs));
        document.put("id", id);
        document.put("startedUtc", Instant.now().toString());
        document.put("environment", ExperimentEnvironment.capture());
        document.put("parents", List.of());
        directory = Files.createDirectory(access.experiments().resolve(id));
        Files.createDirectory(artifacts());
        publish("running");
    }

    Path artifacts() {
        return directory.resolve("artifacts");
    }

    List<XGBoostDataLoader.Prediction> predictions() {
        if (predictions == null) throw new IllegalStateException("Verified parent required");
        return predictions;
    }

    void checkFit(int trial, int fold, int rounds, Map<String, Object> parameters) throws IOException {
        check(checkedFits < plan.fits().size() && plan.fits().get(checkedFits)
                .equals(new ExperimentPlan.Fit(trial, fold, rounds, parameters)),
                "Native fit differs from the recorded configuration");
        checkedFits++;
    }

    private String publish(String status) throws IOException {
        document.put("status", status);
        document.put("checkedFits", checkedFits);
        if (!status.equals("running")) document.put("finishedUtc", Instant.now().toString());
        byte[] bytes = serialize(document);
        String pin = digest(bytes);
        checkDirectory(directory);
        Path staging = directory.resolve(status + ".partial");
        Files.write(staging, bytes, StandardOpenOption.CREATE_NEW);
        check(pin.equals(fingerprint(staging)), "Staged manifest changed");
        Files.move(staging, directory.resolve(status + ".json"));
        return pin;
    }

    private static List<XGBoostDataLoader.Prediction> validateOOF(DevelopmentDataAccess access,
                                                               Path artifacts, String hash) throws IOException {
        byte[] bytes = snapshot(file(artifacts, OOF), hash);
        var reader = new InputStreamReader(new ByteArrayInputStream(bytes), StandardCharsets.UTF_8.newDecoder());
        return XGBoostDataLoader.readPredictions(access, reader);
    }

    private void attach(DevelopmentDataAccess access, Parent parent, Map<String, Object> inputs) throws IOException {
        check(parent != null && parent.id() != null
                && parent.id().matches("[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
                && !id.equals(parent.id()), "Invalid parent experiment ID");
        Path source = access.experiments().resolve(parent.id());
        String hash = verifyParent(source, parent.id(), parent.manifestSha256(), access, inputs);
        predictions = validateOOF(access, source.resolve("artifacts"), hash);
        document.put("parents", List.of(Map.of("id", parent.id(), "manifestSha256", parent.manifestSha256(),
                "artifact", OOF, "sha256", hash, "verification", "VERIFIED")));
    }

    static Receipt execute(DevelopmentDataAccess access, Type type, ExperimentPlan plan, Work work)
            throws Exception {
        Parent parent = type.downstream() ? new Parent(System.getProperty("powerguard.parent.id"),
                System.getProperty("powerguard.parent.manifestSha256")) : null;
        return execute(access, type, plan, parent, work);
    }

    static Receipt execute(DevelopmentDataAccess access, Type type, ExperimentPlan plan, Parent parent, Work work)
            throws Exception {
        var inputs = access.experimentInputs();
        var run = new ExperimentRun(access, type, plan, inputs);
        String pin;
        try {
            if (type.downstream()) run.attach(access, parent, inputs);
            else check(parent == null, "Unexpected parent");
            work.perform(run);
            check(run.checkedFits == plan.fits().size(), "Missing planned fit");
            check(inputs.equals(access.experimentInputs()), "Development inputs changed");
            var hashes = outputs(run.artifacts(), type);
            if (hashes.containsKey(OOF)) {
                validateOOF(access, run.artifacts(), hashes.get(OOF));
                run.document.put("prediction", prediction(run.id, run.document, hashes.get(OOF)));
            }
            run.document.put("outputs", hashes);
            pin = run.publish("completed");
        } catch (Exception | Error ex) {
            run.document.put("failureClass", ex.getClass().getName());
            try {
                run.publish("failed");
            } catch (IOException failure) {
                ex.addSuppressed(failure);
            }
            throw ex;
        }
        System.out.println("Completed experiment " + run.id + " manifest SHA-256 " + pin);
        return new Receipt(run.id, pin);
    }
}
