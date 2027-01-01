package com.electricitytheft;

import java.io.IOException;
import java.io.InputStream;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/** The trusted pin must come from outside the provisioned, read-only inputs. */
public final class DevelopmentDataAccess {
    static final String MANIFEST = "development_manifest.json";
    static final String ASSIGNMENTS = "sgcc_development_assignments.csv";
    static final String FEATURES = "sgcc_development_features.csv"; // Historical, UNVERIFIED
    static final String OOF = "oof_predictions.csv";
    private static final Set<String> INPUTS = Set.of(ASSIGNMENTS, FEATURES, OOF,
            PreprocessingVariant.CAPPED.featureName(), PreprocessingVariant.UNCAPPED.featureName(),
            PreprocessingVariant.CAPPED.legacyFeatureName(), PreprocessingVariant.UNCAPPED.legacyFeatureName(),
            "sgcc_development_capped.csv", "sgcc_development_uncapped.csv",
            "sgcc_development_raw.csv", "cascade_predictions.csv");
    private static final String PIN = "powerguard.development.manifestSha256";
    // Phase 1C issuance record confirmed during R2. A new release needs independent approval.
    static final String PHASE_1C_PIN = "0b50901bae63f81c545b29f647c7583de2d565edb516151f709558c9ee079162";
    public static final String HISTORICAL_PROVENANCE = "UNVERIFIED";

    public record Assignment(int label, int fold) {}

    private final Path root;
    private final boolean staging;
    private final String trustedPin;
    private final JsonNode metadata;
    private final JsonNode hashes;
    private final String featureFile;
    private final Map<String, Assignment> assignments;

    private final DevelopmentDataAccess parent;
    private final PreprocessingVariant selected;

    public static DevelopmentDataAccess open() throws IOException {
        String release = System.getProperty("powerguard.development.release", "");
        String pin = System.getProperty(PIN);
        return open(release, pin);
    }

    static DevelopmentDataAccess open(String release, String pin) throws IOException {
        PreprocessingVariant variant = selection(release, pin);
        var original = new DevelopmentDataAccess(Path.of("dataset", "isolated", "development"),
                PHASE_1C_PIN, DatasetPartitioner.ORIGINAL.development());
        return variant == null ? original : new DevelopmentDataAccess(original, variant);
    }

    static PreprocessingVariant selection(String release, String pin) throws IOException {
        if ("V1".equals(release) && PHASE_1C_PIN.equals(pin)) return null;
        if (ReleaseV2.PIN.equals(pin)) {
            if ("V2_CAPPED".equals(release)) return PreprocessingVariant.CAPPED;
            if ("V2_UNCAPPED".equals(release)) return PreprocessingVariant.UNCAPPED;
        }
        throw new IOException("Explicit development release and matching approved fingerprint required");
    }

    private DevelopmentDataAccess(DevelopmentDataAccess parent, PreprocessingVariant selected) throws IOException {
        this.parent = parent;
        this.selected = selected;
        staging = false;
        trustedPin = ReleaseV2.PIN;
        root = Path.of("dataset", "r4-v2").toAbsolutePath().normalize();
        assignments = parent.assignments;
        featureFile = selected.featureName();
        metadata = ReleaseV2.validate(root, parent);
        hashes = metadata.get("sha256");
    }

    // Package-private for isolated synthetic tests. Real-sized releases must match the issuance record.
    DevelopmentDataAccess(Path directory, String pin, int population) throws IOException {
        this(directory, pin, population, false);
    }

    // Only the offline partitioner constructs intermediate manifests. They cannot start experiments.
    static DevelopmentDataAccess staging(Path directory, String pin, int population) throws IOException {
        Path parent = directory.toAbsolutePath().normalize().getParent();
        require(parent != null && parent.getNameCount() >= 2 && parent.getFileName().toString().equals("pending")
                && parent.getParent().getFileName().toString().startsWith(".preparation-"), "Invalid preparation path");
        return new DevelopmentDataAccess(directory, pin, population, true);
    }

    private DevelopmentDataAccess(Path directory, String pin, int population, boolean staging) throws IOException {
        parent = null;
        selected = null;
        this.staging = staging;
        require(staging || population != DatasetPartitioner.ORIGINAL.development() || PHASE_1C_PIN.equals(pin),
                "Manifest fingerprint differs from approved Phase 1C release");
        require(validDigest(pin), "Missing or invalid external manifest pin: " + PIN);
        trustedPin = pin;
        root = directory.toAbsolutePath().normalize();
        checkDirectory(root);
        var manifest = VerifiedInput.capture(root.resolve(MANIFEST), pin);
        JsonNode doc;
        try (var reader = manifest.reader()) {
            doc = new ObjectMapper()
                    .enable(JsonParser.Feature.STRICT_DUPLICATE_DETECTION)
                    .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS).readTree(reader);
        }
        require(doc != null && doc.isObject()
                && "development".equals(doc.path("partition").textValue())
                && doc.path("version").isInt() && doc.path("version").intValue() == 1
                && doc.path("expectedConsumers").isInt()
                && doc.path("expectedConsumers").intValue() == population
                && doc.path("foldCount").isInt() && doc.path("foldCount").intValue() == 5
                && doc.path("featureCount").isInt() && doc.path("featureCount").intValue() == 17
                && HISTORICAL_PROVENANCE.equals(doc.path("historicalProvenance").textValue()),
                "Invalid development manifest metadata");
        metadata = doc;
        hashes = doc.path("sha256");
        require(hashes.isObject(), "Missing development file fingerprints");
        for (var entry : hashes.properties()) {
            require(INPUTS.contains(entry.getKey()) && validDigest(entry.getValue().textValue()),
                    "Unapproved input or invalid fingerprint");
        }
        String variant = doc.path("featureVariant").asText("");
        featureFile = switch (variant) {
            case HISTORICAL_PROVENANCE -> FEATURES;
            case "CAPPED", "UNCAPPED" -> {
                var selected = PreprocessingVariant.valueOf(variant);
                yield hashes.has(selected.legacyFeatureName()) ? selected.legacyFeatureName() : selected.featureName();
            }
            default -> throw new IOException("Missing or invalid feature variant");
        };
        for (String name : List.of(FEATURES, PreprocessingVariant.CAPPED.featureName(),
                PreprocessingVariant.UNCAPPED.featureName(), PreprocessingVariant.CAPPED.legacyFeatureName(),
                PreprocessingVariant.UNCAPPED.legacyFeatureName())) {
            require(!hashes.has(name) || name.equals(featureFile), "Feature variant mismatch");
        }
        if (population == DatasetPartitioner.ORIGINAL.development()) {
            var original = DatasetPartitioner.ORIGINAL;
            require(original.developmentHash().equals(hashes.path(ASSIGNMENTS).asText())
                    && original.rawHash().equals(doc.path("sourceRawSha256").asText())
                    && original.splitHash().equals(doc.path("sourceSplitSha256").asText())
                    && !featureFile.equals(FEATURES), "Unverified preparation or changed split");
        }
        if (hashes.has(OOF)) {
            require(hashes.has(featureFile) && hashes.has(ASSIGNMENTS)
                    && hashes.get(featureFile).equals(doc.path("oofFeatureSha256"))
                    && hashes.get(ASSIGNMENTS).equals(doc.path("oofAssignmentSha256")),
                    "OOF lineage differs from active features or assignments");
        }
        assignments = readAssignments(captureInput(ASSIGNMENTS), population);
    }

    public Map<String, Assignment> assignments() {
        return assignments;
    }

    // Only report digests after revalidating the files against the original external pin.
    Map<String, Object> experimentInputs() throws IOException {
        require(!staging, "Preparation inputs cannot start experiments");
        if (parent != null) {
            parent.input(ASSIGNMENTS);
            features();
            return Map.ofEntries(Map.entry("partition", "development"), Map.entry("manifestSha256", trustedPin),
                    Map.entry("parentManifestSha256", PHASE_1C_PIN), Map.entry("population", assignments.size()),
                    Map.entry("variant", selected.name()), Map.entry("features", featureFile),
                    Map.entry("featureSha256", hashes.get(featureFile).asText()), Map.entry("assignments", ASSIGNMENTS),
                    Map.entry("assignmentSha256", DatasetPartitioner.ORIGINAL.developmentHash()),
                    Map.entry("maskSha256", hashes.get(ReleaseV2.MASK).asText()),
                    Map.entry("readingsSha256", hashes.get(ReleaseV2.series(selected)).asText()));
        }
        VerifiedInput.capture(root.resolve(MANIFEST), trustedPin);
        require(!FEATURES.equals(featureFile), "Historical features cannot start experiments");
        captureInput(ASSIGNMENTS);
        captureInput(featureFile);
        return Map.of("partition", "development", "manifestSha256", trustedPin,
                "sourceRawSha256", metadata.path("sourceRawSha256").asText("UNAVAILABLE"),
                "sourceSplitSha256", metadata.path("sourceSplitSha256").asText("UNAVAILABLE"),
                "population", assignments.size(), "variant", metadata.get("featureVariant").asText(),
                "features", featureFile, "featureSha256", hashes.get(featureFile).asText(),
                "assignments", ASSIGNMENTS, "assignmentSha256", hashes.get(ASSIGNMENTS).asText());
    }

    Path experiments() throws IOException {
        Path dir = generated().resolve("experiments");
        try {
            Files.createDirectory(dir);
        } catch (java.nio.file.FileAlreadyExistsException exists) {
            // Another run may have initialized this shared directory.
        }
        checkDirectory(dir);
        return dir;
    }

    public VerifiedInput features() throws IOException {
        return input(featureFile);
    }

    public VerifiedInput readings(PreprocessingVariant variant) throws IOException {
        return input(parent == null ? variant.inputName() : ReleaseV2.series(variant));
    }

    public VerifiedInput observationMask() throws IOException {
        return input(ReleaseV2.MASK);
    }

    public VerifiedInput predictions() throws IOException {
        require(parent == null, "No historical predictions for v2");
        features(); // Recheck the input fingerprint as well as the pinned OOF lineage.
        return captureInput(OOF);
    }

    public VerifiedInput input(String name) throws IOException {
        if (parent != null) {
            require(featureFile.equals(name) || ReleaseV2.series(selected).equals(name)
                    || ReleaseV2.MASK.equals(name), "Input outside selected v2 release");
            VerifiedInput.capture(root.resolve(ReleaseV2.MANIFEST), trustedPin);
            return VerifiedInput.capture(root.resolve(name), hashes.get(name).asText());
        }
        VerifiedInput.capture(root.resolve(MANIFEST), trustedPin);
        return captureInput(name);
    }

    private VerifiedInput captureInput(String name) throws IOException {
        require(name != null && INPUTS.contains(name) && hashes.has(name),
                "Unapproved or unprovisioned input");
        VerifiedInput snapshot = VerifiedInput.capture(root.resolve(name), hashes.get(name).textValue());
        if (!name.equals(ASSIGNMENTS)) validateMembership(snapshot, name);
        return snapshot;
    }

    private void validateMembership(VerifiedInput snapshot, String name) throws IOException {
        boolean oof = name.equals(OOF);
        boolean cascade = name.equals("cascade_predictions.csv");
        String id = oof ? "consumer_id" : "CONS_NO";
        String label = oof ? "actual_label" : cascade ? "TRUE_LABEL" : "FLAG";
        var remaining = new HashMap<>(assignments);
        try (var reader = snapshot.reader();
                var csv = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true)
                        .setIgnoreEmptyLines(false).get().parse(reader)) {
            var columns = csv.getHeaderNames();
            require(columns.size() == csv.getHeaderMap().size() && columns.contains(id)
                    && (cascade || columns.contains(label)) && (!oof || columns.contains("fold")),
                    "Invalid development columns");
            for (var row : csv) {
                require(row.isConsistent(), "Invalid development row width");
                Assignment expected = remaining.remove(row.get(id));
                require(expected != null && (!columns.contains(label)
                        || row.get(label).equals(Integer.toString(expected.label())))
                        && (!oof || row.get("fold").equals(Integer.toString(expected.fold()))),
                        "Consumer or label differs from the frozen development split.");
            }
        } catch (java.io.UncheckedIOException ex) {
            throw new IOException("Invalid development CSV", ex);
        }
        require(remaining.isEmpty(), "Incomplete development cohort");
    }

    static String fingerprint(Path path) throws IOException {
        MessageDigest digest = sha256();
        try (InputStream in = Files.newInputStream(path, LinkOption.NOFOLLOW_LINKS)) {
            byte[] buffer = new byte[65536];
            for (int n; (n = in.read(buffer)) != -1;) {
                digest.update(buffer, 0, n);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    public VerifiedInput verifyInput(Path path) throws IOException {
        require(path != null && path.getFileName() != null
                && path.toAbsolutePath().equals(root.resolve(path.getFileName())),
                "Input must be directly inside the development directory");
        return input(path.getFileName().toString());
    }

    static void checkDirectory(Path directory) throws IOException {
        require(Files.isDirectory(directory, LinkOption.NOFOLLOW_LINKS)
                && directory.toRealPath().equals(directory), "Missing or redirected directory");
        for (Path p = directory; p != null; p = p.getParent()) {
            require(Files.isDirectory(p, LinkOption.NOFOLLOW_LINKS), "Linked or invalid directory component");
        }
    }

    private Path generated() throws IOException {
        checkDirectory(root);
        Path dir = root.resolve("generated");
        if (!Files.exists(dir, LinkOption.NOFOLLOW_LINKS)) {
            Files.createDirectory(dir);
        }
        checkDirectory(dir);
        return dir;
    }

    /** All file writers must additionally use CREATE_NEW. */
    public Path output(String name) throws IOException {
        require(name != null && name.matches("[a-zA-Z0-9_-]+[.](csv|txt|json)"),
                "Invalid generated filename");
        Path file = generated().resolve(name);
        require(Files.notExists(file, LinkOption.NOFOLLOW_LINKS), "Output already exists: " + name);
        return file;
    }

    public Path newRun(String name) throws IOException {
        require(name != null && name.matches("[a-zA-Z0-9_-]+"), "Invalid run name");
        return Files.createTempDirectory(generated(), name + "-");
    }

    private static Map<String, Assignment> readAssignments(VerifiedInput snapshot, int population)
            throws IOException {
        Map<String, Assignment> records = new HashMap<>();
        boolean[][] coverage = new boolean[5][2];
        try (Reader reader = snapshot.reader();
                CSVParser csv = CSVFormat.DEFAULT.builder().setHeader()
                        .setSkipHeaderRecord(true).get().parse(reader)) {
            require(csv.getHeaderNames().equals(List.of("CONS_NO", "FLAG", "SPLIT", "CV_FOLD")),
                    "Unexpected assignment header");
            for (CSVRecord row : csv) {
                require(row.isConsistent() && "development".equals(row.get("SPLIT")),
                        "Invalid development assignment");
                String id = row.get("CONS_NO").trim();
                String label = row.get("FLAG");
                String fold = row.get("CV_FOLD");
                require(!id.isBlank() && label.matches("[01]") && fold.matches("[0-4]"),
                        "Invalid assignment metadata");
                Assignment a = new Assignment(Integer.parseInt(label), Integer.parseInt(fold));
                require(records.putIfAbsent(id, a) == null, "Duplicate assignment");
                coverage[a.fold()][a.label()] = true;
            }
        }
        require(records.size() == population, "Incorrect development population");
        for (boolean[] classes : coverage) {
            require(classes[0] && classes[1], "Incomplete class coverage in development fold");
        }
        return Map.copyOf(records);
    }

    static boolean validDigest(String value) {
        return value != null && value.matches("[0-9a-f]{64}");
    }

    static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException(ex);
        }
    }

    private static void require(boolean condition, String message) throws IOException {
        if (!condition) {
            throw new IOException(message);
        }
    }
}
