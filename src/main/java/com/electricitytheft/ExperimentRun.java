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
    enum Selection { SELECTED, INFEASIBLE }
    record Receipt(String id, String manifestSha256, Selection selection) {
        boolean shortlistAvailable() { return selection == Selection.SELECTED; }
    }

    @FunctionalInterface
    interface Work {
        void perform(ExperimentRun run) throws Exception;
    }

    private final String id = UUID.randomUUID().toString();
    private final Path directory;
    private final ExperimentPlan plan;
    private final Map<String, Object> document;
    private List<XGBoostDataLoader.Prediction> predictions;
    private final DevelopmentDataAccess access;
    private final Type type;
    private final List<NativeFold.Evidence> successfulFits = new java.util.ArrayList<>();
    private final Map<Integer, NativeFold> matrices = new TreeMap<>();
    private List<XGBoostDataLoader.Consumer> consumers;
    private Selection selection;
    private final List<Map<String, Object>> trialCutoffs = new java.util.ArrayList<>();

    static String scope(DevelopmentDataAccess access) {
        return access.assignments().size() == DatasetPartitioner.ORIGINAL.development()
                ? "DEVELOPMENT" : "SYNTHETIC";
    }

    void selection(Selection value) throws IOException {
        check(type == Type.FINALIZATION && selection == null && value != null, "Invalid selection state");
        selection = value;
    }

    private ExperimentRun(DevelopmentDataAccess access, Type type, ExperimentPlan plan,
                          Map<String, Object> inputs) throws IOException {
        this.plan = plan;
        this.access = access;
        this.type = type;
        document = new TreeMap<>(definition(type, plan, inputs));
        document.put("inputScope", scope(access));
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
        return List.copyOf(predictions);
    }

    void checkFit(int trial, int fold, int rounds, Map<String, Object> parameters) throws IOException {
        int next = successfulFits.size();
        check(next < plan.fits().size() && plan.fits().get(next)
                .equals(new ExperimentPlan.Fit(trial, fold, rounds, parameters)),
                "Native fit differs from the recorded configuration");
    }

    NativeFold.Result fit(int trial, int fold, int rounds, Map<String, Object> parameters) throws Exception {
        checkFit(trial, fold, rounds, parameters);
        if (consumers == null) consumers = XGBoostDataLoader.loadDevelopment(access);
        if (!matrices.containsKey(fold)) matrices.put(fold, new NativeFold(consumers, fold));
        var result = matrices.get(fold).train(plan.fits().get(successfulFits.size()));
        successfulFits.add(result.evidence());
        if (type == Type.TUNING) {
            var scores = result.rows().stream().mapToDouble(XGBoostDataLoader.Prediction::score).sorted().toArray();
            java.util.function.IntToDoubleFunction descending = i -> scores[scores.length - 1 - i];
            trialCutoffs.add(Map.of("trial", trial, "fold", fold, "allConsumers", scores.length,
                    "top20", InclusiveTopK.all(scores.length, 0.20, descending),
                    "top30", InclusiveTopK.all(scores.length, 0.30, descending)));
        }
        return result;
    }

    // Reconstruct the original validation order even when an OOF writer sorts by score.
    static List<NativeFold.Evidence> replay(DevelopmentDataAccess access, ExperimentPlan plan,
                                           List<XGBoostDataLoader.Prediction> rows) throws IOException {
        var data = XGBoostDataLoader.loadDevelopment(access);
        var scores = new java.util.HashMap<String, XGBoostDataLoader.Prediction>();
        for (var row : rows) scores.put(row.consumerId(), row);
        var result = new java.util.ArrayList<NativeFold.Evidence>();
        for (var fit : plan.fits()) {
            int fold = fit.validationFold();
            var train = data.stream().filter(c -> c.fold != fold).toList();
            var validation = data.stream().filter(c -> c.fold == fold).toList();
            var ordered = validation.stream().map(c -> scores.get(c.consumerId)).toList();
            result.add(NativeFold.evidence(fit, NativeFold.membership(train), NativeFold.membership(validation), ordered));
        }
        return result;
    }

    private String publish(String status) throws IOException {
        document.put("status", status);
        document.put("checkedFits", successfulFits.size());
        document.put("successfulFits", successfulFits);
        if (type == Type.TUNING) document.put("topKPerTrialAndFold", trialCutoffs);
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

    static List<XGBoostDataLoader.Prediction> validateOOF(DevelopmentDataAccess access,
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
            check(run.successfulFits.size() == plan.fits().size(), "Missing planned fit");
            check(inputs.equals(access.experimentInputs()), "Development inputs changed");
            var hashes = outputs(run.artifacts(), type);
            if (hashes.containsKey(OOF)) {
                run.predictions = validateOOF(access, run.artifacts(), hashes.get(OOF));
                check(run.successfulFits.equals(replay(access, plan, run.predictions)), "Scores differ from native fits");
                run.document.put("pooledMetrics", PredictionMetrics.calculate(run.predictions));
                run.document.put("prediction", prediction(run.id, run.document, hashes.get(OOF)));
            }
            ExperimentArtifacts.validate(run.artifacts(), type, hashes, run.predictions, run.successfulFits,
                    plan, run.selection);
            if (type == Type.FINALIZATION) {
                run.document.put("selectionOutcome", run.selection.name());
                run.document.put("shortlistAvailable", run.selection == Selection.SELECTED);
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
        } finally {
            run.matrices.values().forEach(NativeFold::close);
        }
        System.out.println("Completed experiment " + run.id + " manifest SHA-256 " + pin);
        return new Receipt(run.id, pin, run.selection);
    }
}
