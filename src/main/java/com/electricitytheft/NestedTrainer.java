package com.electricitytheft;

import java.io.IOException;
import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.time.Instant;
import java.util.*;

import com.electricitytheft.NestedEvaluation.Member;
import com.electricitytheft.NestedEvaluation.Score;
import com.electricitytheft.XGBoostDataLoader.Consumer;
import com.electricitytheft.XGBoostDataLoader.Prediction;
import com.fasterxml.jackson.databind.ObjectMapper;
import static com.electricitytheft.ExperimentManifest.*;

/** Native Tier-1 entry point. The only production inputs are the two pinned R4 feature matrices. */
public final class NestedTrainer {
    private static final String TYPE = "NESTED_TIER1_V1";
    private static final List<String> VARIANTS = List.of("CAPPED", "UNCAPPED");
    record Candidate(String variant, int trial, int rounds, double multiplier, Map<String, Object> base) {
        ExperimentPlan.Fit fit(int fold, int negatives, int positives) {
            if (positives <= 0 || negatives <= 0) throw new IllegalArgumentException("Both training classes required");
            var parameters = new TreeMap<>(base);
            parameters.put("scale_pos_weight", ((double) negatives / positives) * multiplier);
            return new ExperimentPlan.Fit(trial, fold, rounds, Map.copyOf(parameters));
        }
    }

    static Map<String, Candidate> candidates() {
        var result = new LinkedHashMap<String, Candidate>();
        for (String variant : VARIANTS) {
            for (int id : List.of(1, 94, 2, 3)) {
                var settings = id == 94 ? XGBoostOptimizedTrainer.buildParameters(1)
                        : XGBoostTrainer.buildParameters(1);
                settings.remove("scale_pos_weight");
                if (id == 2 || id == 3) settings.put("max_depth", id == 2 ? 4 : 6);
                result.put(variant + "-" + id, new Candidate(variant, id,
                        id == 94 ? XGBoostOptimizedTrainer.BOOSTING_ROUNDS : XGBoostTrainer.BOOSTING_ROUNDS,
                        id == 94 ? XGBoostOptimizedTrainer.WEIGHT_MULTIPLIER : 1, Map.copyOf(settings)));
            }
        }
        return Collections.unmodifiableMap(result);
    }

    record Receipt(int outer, String candidate, String stage, int negatives, int positives,
                   ExperimentPlan.Fit configuration, NativeFold.Evidence nativeEvidence,
                   double trainSeconds, double predictSeconds, double wallSeconds, long heapUsedBytes) {}
    record Locked(int outer, String winner, Map<String, Double> meanInnerAp, Integer strictFoldCapacity,
                  String winningInnerPredictionsSha256, NestedScreening.Search screening) {}
    record Assessment(int outer, String lockSha256, List<Prediction> predictions, PredictionMetrics metrics,
                      List<NestedScreening.Outcome> outcomes) {}
    record Summary(String family, int targetPercent, String status, NestedScreening.Metrics pooled) {}
    record Run(Path directory, String pin, List<Locked> locks, List<Assessment> outer, List<Receipt> fits) {}

    private final Map<String, Candidate> configurations = candidates();
    private final List<Member> population;
    private final Map<String, Map<String, Consumer>> matrices = new HashMap<>();
    private final List<Receipt> fits = new ArrayList<>();
    private final Map<String, String> artifacts = new TreeMap<>();
    private final Path directory;
    private final Integer capacity;
    private final String scope;
    private double releaseSeconds;

    private NestedTrainer(Path directory, Map<String, List<Consumer>> releases, Integer capacity, String scope)
            throws IOException {
        this.directory = directory;
        this.capacity = capacity;
        this.scope = scope;
        check(capacity == null || capacity >= 0, "Negative capacity");
        check(releases.keySet().equals(Set.copyOf(VARIANTS)), "Both v2 variants required");
        var members = new TreeMap<String, Member>();
        for (String variant : VARIANTS) {
            var rows = new TreeMap<String, Consumer>();
            for (var c : releases.get(variant)) {
                check(!c.consumerId.isBlank() && c.fold >= 0 && c.fold < 5 && (c.label == 0 || c.label == 1)
                        && c.features.length == 17 && rows.put(c.consumerId, c) == null, "Invalid consumer");
                for (float x : c.features) check(Float.isFinite(x), "Invalid feature");
                var m = new Member(c.consumerId, c.fold, c.label);
                if (matrices.isEmpty()) members.put(m.id(), m);
                else check(m.equals(members.get(m.id())), "Incompatible variant membership");
            }
            check(rows.keySet().equals(members.keySet()), "Incomplete release");
            matrices.put(variant, rows);
        }
        population = List.copyOf(members.values());
        for (int fold = 0; fold < 5; fold++) {
            int id = fold;
            check(population.stream().filter(m -> m.fold() == id).map(Member::label).distinct().count() == 2,
                    "Each assessment fold requires both classes");
        }
    }

    private static double elapsed(long start) {
        return (System.nanoTime() - start) / 1e9;
    }

    private List<Score> fit(int outer, boolean refit, String name, List<Member> training, List<String> ids) {
        try {
            long start = System.nanoTime();
            var candidate = configurations.get(name);
            var rows = matrices.get(candidate.variant());
            int validation = rows.get(ids.getFirst()).fold;
            check(refit == (validation == outer), "Invalid assessment scope");
            var allowed = population.stream().filter(m -> m.fold() != outer && m.fold() != validation).toList();
            var expected = population.stream().filter(m -> m.fold() == validation).map(Member::id).toList();
            check(allowed.equals(training) && expected.equals(ids), "Unexpected native membership");
            var train = training.stream().map(m -> rows.get(m.id())).toList();
            var held = ids.stream().map(rows::get).toList();
            int positives = (int) train.stream().filter(c -> c.label == 1).count();
            int negatives = train.size() - positives;
            var plan = candidate.fit(validation, negatives, positives);
            var local = new ArrayList<>(train);
            local.addAll(held);
            try (var fold = new NativeFold(local, validation); var result = fold.train(plan)) {
                var e = result.evidence();
                check(e.trainingIdsSha256().equals(NativeFold.membership(train))
                        && e.validationIdsSha256().equals(NativeFold.membership(held))
                        && e.predictionCount() == ids.size(), "Native receipt mismatch");
                var scores = new ArrayList<Score>();
                for (int i = 0; i < held.size(); i++) {
                    var p = result.rows().get(i);
                    check(p.consumerId().equals(ids.get(i)) && p.label() == held.get(i).label
                            && p.fold() == validation, "Misaligned native predictions");
                    scores.add(new Score(p.consumerId(), p.score()));
                }
                fits.add(new Receipt(outer, name, refit ? "REFIT" : "INNER", negatives, positives,
                        plan, e, result.trainingSeconds(), result.inferenceSeconds(), elapsed(start),
                        ManagementFactory.getMemoryMXBean().getHeapMemoryUsage().getUsed()));
                return scores;
            }
        } catch (Exception failure) {
            throw new IllegalStateException("Native fold failed", failure);
        }
    }

    private String save(String name, Object value) throws IOException {
        byte[] bytes = serialize(value);
        String hash = digest(bytes);
        Files.write(directory.resolve(name), bytes, StandardOpenOption.CREATE_NEW);
        snapshot(file(directory, name), hash);
        artifacts.put(name, hash);
        return hash;
    }

    private static List<Summary> summarize(List<Assessment> outer) {
        var summaries = new ArrayList<Summary>();
        for (var family : NestedScreening.Family.values()) {
            for (int target : NestedScreening.TARGETS) {
                var rows = outer.stream().flatMap(a -> a.outcomes().stream())
                        .filter(o -> o.family() == family && o.targetPercent() == target)
                        .filter(o -> o.status().equals("SELECTED")).map(NestedScreening.Outcome::assessed).toList();
                summaries.add(new Summary(family.name(), target, rows.size() == 5 ? "SELECTED" : "INFEASIBLE",
                        rows.size() == 5 ? NestedScreening.pool(rows) : null));
            }
        }
        return summaries;
    }

    private Run execute(Map<String, ?> inputs, boolean benchmark, Map<String, DevelopmentDataAccess> access)
            throws Exception {
        long start = System.nanoTime();
        var config = new TreeMap<String, Object>();
        config.put("startedUtc", Instant.now().toString());
        config.put("scope", scope);
        config.put("releaseLoadSeconds", releaseSeconds);
        config.put("mode", benchmark ? "BENCHMARK" : "NESTED");
        config.put("inputs", inputs);
        config.put("environment", ExperimentEnvironment.capture());
        config.put("candidates", configurations);
        config.put("candidateOrder", List.copyOf(configurations.keySet()));
        config.put("strictFoldCapacity", capacity);
        config.put("recallPercent", NestedScreening.TARGETS);
        config.put("modelSelection", "mean four inner AP, first candidate on ties");
        config.put("screening", "fold local inclusive ties, primary THRESHOLD_SURVIVORS, 1..100 percent, "
                + "ceil survivors or round population min 1, hybrid pooled percentile knots plus 0, "
                + "threshold only all distinct scores plus 0, minimum workload then hits then worst recall");
        config.put("featureOrder", List.of(XGBoostDataLoader.FEATURE_NAMES));
        config.put("historicalProvenance", "UNVERIFIED");
        save("plan.json", config);
        var locks = new ArrayList<Locked>();
        var assessments = new ArrayList<Assessment>();
        var order = List.copyOf(configurations.keySet());
        if (benchmark) {
            var train = population.stream().filter(m -> m.fold() >= 2).toList();
            var ids = population.stream().filter(m -> m.fold() == 1).map(Member::id).toList();
            for (String name : order) fit(0, false, name, train, ids);
        } else {
            for (int i = 0; i < 5; i++) {
                int outer = i;
                var inside = population.stream().filter(m -> m.fold() != outer).toList();
                var selected = NestedEvaluation.select(inside, outer, order,
                        (name, train, ids) -> fit(outer, false, name, train, ids));
                var search = NestedScreening.search(selected.winningFolds(), capacity);
                var locked = new Locked(outer, selected.winner(), selected.means(), capacity,
                        save("inner-" + outer + ".json", selected.winningFolds()), search);
                save("lock-" + outer + ".json", locked);
                locks.add(locked);
            }
            // Freeze every choice before the first outer refit.
            var seen = new HashSet<String>();
            for (var locked : locks) {
                int outer = locked.outer();
                String hash = digest(serialize(locked));
                snapshot(file(directory, "lock-" + outer + ".json"), hash);
                var inside = population.stream().filter(m -> m.fold() != outer).toList();
                var outside = population.stream().filter(m -> m.fold() == outer).toList();
                var predictions = NestedEvaluation.score(locked.winner(), inside, outside,
                        (name, train, ids) -> fit(outer, true, name, train, ids));
                for (var p : predictions) check(seen.add(p.consumerId()), "Duplicate outer prediction");
                var result = new Assessment(outer, hash, predictions, PredictionMetrics.calculate(predictions),
                        NestedScreening.assess(locked.screening(), predictions, locked.strictFoldCapacity()));
                save("outer-" + outer + ".json", result);
                assessments.add(result);
            }
            check(seen.equals(matrices.get("CAPPED").keySet()), "Incomplete outer assessment");
            save("tradeoffs.json", summarize(assessments));
        }
        check(fits.size() == (benchmark ? 8 : 165), "Incomplete native execution");
        if (benchmark) {
            // Do not surface performance on a fold used to size the subsequent run.
            save("timings.json", fits.stream().map(f -> Map.of(
                    "candidate", f.candidate(), "trainingIdsSha256", f.nativeEvidence().trainingIdsSha256(),
                    "validationIdsSha256", f.nativeEvidence().validationIdsSha256(),
                    "parameters", f.configuration(), "wallSeconds", f.wallSeconds(),
                    "trainSeconds", f.trainSeconds(), "predictSeconds", f.predictSeconds(),
                    "heapUsedBytes", f.heapUsedBytes(), "predictionCount", f.nativeEvidence().predictionCount()
            )).toList());
        } else {
            save("fits.json", fits);
            for (var outer : assessments) {
                var ordered = outer.predictions().stream().sorted(Comparator.comparing(Prediction::consumerId)).toList();
                var refit = fits.get(160 + outer.outer());
                check(refit.candidate().equals(locks.get(outer.outer()).winner())
                        && refit.nativeEvidence().predictionsSha256().equals(digest(serialize(ordered)))
                        && refit.nativeEvidence().averagePrecision() == outer.metrics().ap()
                        && refit.nativeEvidence().rocAuc() == outer.metrics().roc(), "Outer evidence mismatch");
            }
        }
        for (var entry : access.entrySet()) {
            check(entry.getValue().experimentInputs().equals(inputs.get(entry.getKey())), "Changed release");
        }
        for (var entry : artifacts.entrySet()) snapshot(file(directory, entry.getKey()), entry.getValue());
        var manifest = Map.of("type", TYPE, "scope", scope, "mode", benchmark ? "BENCHMARK" : "NESTED",
                "status", "COMPLETED", "artifacts", Map.copyOf(artifacts), "fitCount", fits.size(),
                "wallSeconds", elapsed(start), "completedUtc", Instant.now().toString(),
                "heapPoolPeakBytes", heapPeaks());
        String pin = save("completed.json", manifest);
        return new Run(directory, pin, List.copyOf(locks), List.copyOf(assessments), List.copyOf(fits));
    }

    private static Map<String, Long> heapPeaks() {
        var peaks = new TreeMap<String, Long>();
        for (var pool : ManagementFactory.getMemoryPoolMXBeans()) {
            if (pool.getType() == java.lang.management.MemoryType.HEAP && pool.getPeakUsage() != null) {
                peaks.put(pool.getName(), pool.getPeakUsage().getUsed());
            }
        }
        return peaks;
    }

    // Accept only an externally pinned, complete nested bundle. Benchmark results cannot serve as parents.
    static void verify(Path directory, String pin, String scope) throws IOException {
        var mapper = new ObjectMapper().enable(com.fasterxml.jackson.core.JsonParser.Feature.STRICT_DUPLICATE_DETECTION)
                .enable(com.fasterxml.jackson.databind.DeserializationFeature.FAIL_ON_TRAILING_TOKENS);
        var manifest = mapper.readTree(snapshot(file(directory, "completed.json"), pin));
        check(TYPE.equals(manifest.path("type").asText()) && scope.equals(manifest.path("scope").asText())
                && "NESTED".equals(manifest.path("mode").asText())
                && "COMPLETED".equals(manifest.path("status").asText())
                && manifest.path("fitCount").asInt() == 165, "Incompatible experiment");
        var names = new TreeSet<>(Set.of("plan.json", "fits.json", "tradeoffs.json"));
        for (int i = 0; i < 5; i++) {
            for (String kind : List.of("inner", "lock", "outer")) names.add(kind + "-" + i + ".json");
        }
        var hashes = manifest.path("artifacts");
        check(hashes.size() == names.size(), "Unexpected artifact set");
        for (String name : names) {
            byte[] content = snapshot(file(directory, name), hashes.path(name).asText());
            if (name.equals("fits.json")) {
                var receipts = mapper.readValue(content, Receipt[].class);
                check(receipts.length == 165, "Missing fit receipts");
                for (int i = 0; i < receipts.length; i++) {
                    var receipt = receipts[i];
                    var e = receipt.nativeEvidence();
                    check(receipt.outer() == (i < 160 ? i / 32 : i - 160)
                            && (i >= 160) == (e.fold() == receipt.outer())
                            && receipt.stage().equals(i < 160 ? "INNER" : "REFIT")
                            && e.predictionCount() > 0 && e.rounds() == receipt.configuration().rounds()
                            && e.parametersSha256().equals(digest(serialize(receipt.configuration().parameters()))),
                            "Invalid native evidence");
                }
            }
            if (name.startsWith("outer-")) {
                var result = mapper.readValue(content, Assessment.class);
                check(name.equals("outer-" + result.outer() + ".json")
                        && hashes.path("lock-" + result.outer() + ".json").asText().equals(result.lockSha256())
                        && result.outcomes().size() == 20
                        && PredictionMetrics.calculate(result.predictions()).equals(result.metrics()),
                        "Outer artifact mismatch");
            }
            if (name.equals("plan.json")) {
                var plan = mapper.readTree(content);
                check(scope.equals(plan.path("scope").asText()) && "NESTED".equals(plan.path("mode").asText()),
                        "Plan scope mismatch");
                if ("DEVELOPMENT".equals(scope)) {
                    for (String key : VARIANTS) {
                        var release = plan.path("inputs").path(key);
                        check(key.equals(release.path("variant").asText())
                                && ReleaseV2.PIN.equals(release.path("manifestSha256").asText())
                                && DevelopmentDataAccess.PHASE_1C_PIN.equals(release.path("parentManifestSha256").asText()),
                                "Incompatible release");
                    }
                }
            }
        }
    }

    static Run synthetic(Path parent, List<Consumer> capped, List<Consumer> uncapped, Integer capacity)
            throws Exception {
        return synthetic(parent, capped, uncapped, capacity, false);
    }

    static Run synthetic(Path parent, List<Consumer> capped, List<Consumer> uncapped, Integer capacity,
                         boolean benchmark) throws Exception {
        check(capped.size() < DatasetPartitioner.ORIGINAL.development(), "Synthetic fixtures only");
        var dir = Files.createTempDirectory(parent.toRealPath(), "synthetic-");
        var rows = Map.of("CAPPED", capped, "UNCAPPED", uncapped);
        var fixtureHashes = new TreeMap<String, String>();
        for (String key : VARIANTS) fixtureHashes.put(key, digest(serialize(rows.get(key))));
        return new NestedTrainer(dir, rows, capacity, "SYNTHETIC").execute(fixtureHashes, benchmark, Map.of());
    }

    public static void main(String[] args) throws Exception {
        check(args.length == 1 && Set.of("benchmark", "evaluate").contains(args[0]),
                "Specify benchmark or evaluate explicitly");
        check("V2_BOTH".equals(System.getProperty("powerguard.development.release")),
                "Nested comparison requires explicit V2_BOTH");
        String pin = System.getProperty("powerguard.development.manifestSha256");
        String budget = System.getProperty("powerguard.nested.strictFoldCapacity");
        Integer capacity = budget == null ? null : Integer.valueOf(budget);
        var inputs = new TreeMap<String, Map<String, Object>>();
        var access = new TreeMap<String, DevelopmentDataAccess>();
        var rows = new TreeMap<String, List<Consumer>>();
        long start = System.nanoTime();
        for (String key : VARIANTS) {
            var release = DevelopmentDataAccess.open("V2_" + key, pin);
            access.put(key, release);
            inputs.put(key, release.experimentInputs());
            rows.put(key, XGBoostDataLoader.loadDevelopment(release));
        }
        System.out.println("Release validation and loading seconds " + elapsed(start));
        var dir = access.get("CAPPED").newRun("nested-");
        var trainer = new NestedTrainer(dir, rows, capacity, "DEVELOPMENT");
        trainer.releaseSeconds = elapsed(start);
        var result = trainer.execute(inputs, args[0].equals("benchmark"), access);
        System.out.println("Completed " + args[0] + " " + dir.getFileName() + " SHA-256 " + result.pin());
    }
}
