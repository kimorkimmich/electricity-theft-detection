package com.electricitytheft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;

import static com.electricitytheft.DevelopmentDataAccess.*;

/** Version 1 uses sorted map keys, ordered lists and explicit, externally pinned parent references. */
final class ExperimentManifest {
    private ExperimentManifest() {}

    private static final ObjectMapper JSON = new ObjectMapper()
            .enable(SerializationFeature.ORDER_MAP_ENTRIES_BY_KEYS)
            .enable(JsonParser.Feature.STRICT_DUPLICATE_DETECTION)
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS);

    private static final Map<String, String> METRICS = Map.ofEntries(
            Map.entry("AP", "sum of precision times recall increment at distinct descending scores"),
            Map.entry("ROC_AUC", "area under true positive rate vs false positive rate"),
            Map.entry("accuracy", "(TP+TN)/N"),
            Map.entry("precision", "TP/(TP+FP)"),
            Map.entry("recall", "TP/(TP+FN)"),
            Map.entry("conditionalRecall", "selected positives / threshold-passing positives"),
            Map.entry("Fbeta", "(1+b^2)*precision*recall/(b^2*precision+recall), b=1 or 2"),
            Map.entry("FPR", "FP/(FP+TN)"),
            Map.entry("lift", "precision / prevalence"),
            Map.entry("shortlistRate", "selected / N"),
            Map.entry("workloadReduction", "1 - selected/N"),
            Map.entry("gain", "average split improvement"),
            Map.entry("weight", "split count"),
            Map.entry("cover", "average split coverage"));

    static byte[] serialize(Object value) throws IOException {
        return JSON.writeValueAsBytes(value);
    }

    static String digest(byte[] bytes) {
        return HexFormat.of().formatHex(sha256().digest(bytes));
    }

    static Map<String, Object> definition(ExperimentRun.Type type, ExperimentPlan plan,
                                          Map<String, Object> inputs) throws IOException {
        check(plan != null && !plan.algorithm().isBlank() && !plan.implementation().isBlank()
                && !plan.methodology().isBlank() && !plan.settings().isEmpty(), "Missing experiment metadata");
        int fits = type.downstream() ? 0 : type == ExperimentRun.Type.TUNING ? 500 : 5;
        check(plan.fits().size() == fits, "Invalid number of planned fits");
        for (int i = 0; i < fits; i++) {
            var fit = plan.fits().get(i);
            check(fit.validationFold() == i % 5 && fit.rounds() > 0 && fit.trial() > 0
                    && fit.parameters().keySet().containsAll(List.of("seed", "objective", "scale_pos_weight",
                            "tree_method", "booster", "eval_metric")), "Incomplete model configuration");
        }
        return Map.of("schemaVersion", 1, "type", type.name(), "inputs", inputs,
                "featureSchema", Map.of("version", 1, "orderedNames", List.of(XGBoostDataLoader.FEATURE_NAMES)),
                "crossValidation", Map.of("folds", 5, "strategy", "fixed stratified consumer folds 0..4",
                        "validation", "each ID once; training uses the other four folds"),
                "configuration", plan, "configurationSha256", digest(serialize(plan)),
                "metrics", METRICS, "inputIntegrity", "VERIFIED", "historicalProvenance", HISTORICAL_PROVENANCE);
    }

    static void check(boolean condition, String message) throws IOException {
        if (!condition) throw new IOException(message);
    }

    static Path file(Path directory, String name) throws IOException {
        checkDirectory(directory);
        Path path = directory.resolve(name);
        check(Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS) && path.toRealPath().equals(path)
                && Files.size(path) > 0, "Missing, linked or empty experiment artifact");
        return path;
    }

    static byte[] snapshot(Path path, String expected) throws IOException {
        try (var stream = Files.newInputStream(path, LinkOption.NOFOLLOW_LINKS)) {
            byte[] bytes = stream.readAllBytes();
            check(digest(bytes).equals(expected), "Experiment fingerprint mismatch");
            return bytes;
        }
    }

    static Map<String, String> outputs(Path dir, ExperimentRun.Type type) throws IOException {
        checkDirectory(dir);
        Map<String, String> hashes = new TreeMap<>();
        try (var paths = Files.list(dir)) {
            for (Path path : paths.toList()) {
                String name = path.getFileName().toString();
                check(type.outputs.contains(name), "Unexpected experiment artifact");
                hashes.put(name, fingerprint(file(dir, name)));
            }
        }
        check(hashes.keySet().equals(type.outputs) || (type == ExperimentRun.Type.FINALIZATION
                && hashes.keySet().equals(java.util.Set.of("all_configurations.csv"))),
                "Incomplete experiment artifacts");
        return hashes;
    }

    static Map<String, Object> prediction(String id, Map<String, Object> definition, String hash) {
        var inputs = JSON.valueToTree(definition.get("inputs"));
        return Map.of("producerId", id, "file", OOF, "sha256", hash,
                "featureSha256", inputs.get("featureSha256").asText(),
                "assignmentSha256", inputs.get("assignmentSha256").asText(),
                "configurationSha256", definition.get("configurationSha256"),
                "coverage", inputs.get("population").asInt(), "validation", "VERIFIED");
    }

    /** Only the optimized root experiment can supply the two historical screening workflows. */
    static String verifyParent(Path directory, String id, String pin, DevelopmentDataAccess access,
                               Map<String, Object> inputs) throws IOException {
        check(validDigest(pin), "External parent manifest fingerprint required");
        checkDirectory(directory);
        check(Files.notExists(directory.resolve("failed.json"), LinkOption.NOFOLLOW_LINKS),
                "Failed experiment cannot be a parent");
        JsonNode doc = JSON.readTree(snapshot(file(directory, "completed.json"), pin));
        check(doc != null && doc.isObject() && id.equals(doc.path("id").textValue())
                && doc.path("status").asText().equals("completed") && doc.path("parents").isArray()
                && doc.get("parents").isEmpty() && doc.path("checkedFits").isInt()
                && doc.get("checkedFits").asInt() == 5, "Invalid parent identity, lifecycle or ancestry");
        var type = ExperimentRun.Type.OPTIMIZED;
        var expected = definition(type, XGBoostOptimizedTrainer.plan(access), inputs);
        for (var field : expected.entrySet()) {
            check(doc.path(field.getKey()).equals(JSON.readTree(serialize(field.getValue()))),
                    "Incompatible parent " + field.getKey());
        }
        try {
            Instant start = Instant.parse(doc.path("startedUtc").asText());
            check(!Instant.parse(doc.path("finishedUtc").asText()).isBefore(start), "Invalid run interval");
        } catch (DateTimeParseException ex) {
            throw new IOException("Invalid run timestamps", ex);
        }
        JsonNode env = doc.path("environment");
        for (String key : List.of("commit", "java", "vendor", "os", "osVersion", "arch")) {
            check(env.path(key).isTextual() && !env.path(key).asText().isBlank(), "Missing environment metadata");
        }
        check(env.path("commit").asText().matches("UNAVAILABLE|[0-9a-f]{40}|[0-9a-f]{64}")
                && (env.path("dirty").isBoolean() || "UNAVAILABLE".equals(env.path("dirty").textValue()))
                && env.path("processors").isInt() && env.path("processors").asInt() > 0,
                "Invalid Git or processor metadata");
        var nativeSettings = env.path("native");
        for (String key : List.of("nthread", "effectiveThreads", "OMP_NUM_THREADS", "nativeVersion")) {
            check(nativeSettings.path(key).isTextual() && !nativeSettings.path(key).asText().isBlank(),
                    "Missing native settings");
        }
        check(nativeSettings.path("bitwiseVerified").isBoolean()
                && !nativeSettings.get("bitwiseVerified").asBoolean(), "Unsupported determinism claim");
        for (String key : List.of("xgboost4j", "commons-csv", "jackson-core", "jackson-databind")) {
            var dependency = env.path("dependencies").path(key);
            check(dependency.path("version").isTextual() && !dependency.path("version").asText().isBlank()
                    && dependency.path("sha256").asText().matches("UNAVAILABLE|[0-9a-f]{64}"),
                    "Missing dependency metadata");
        }
        Map<String, String> hashes = outputs(directory.resolve("artifacts"), type);
        check(doc.path("outputs").equals(JSON.valueToTree(hashes))
                && doc.path("prediction").equals(JSON.valueToTree(prediction(id, expected, hashes.get(OOF)))),
                "Parent artifact or prediction lineage mismatch");
        return hashes.get(OOF);
    }
}
