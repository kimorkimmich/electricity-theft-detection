package com.electricitytheft;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Properties;
import java.util.jar.JarFile;

import org.apache.commons.csv.CSVFormat;
import com.fasterxml.jackson.core.JsonParser;
import com.fasterxml.jackson.databind.ObjectMapper;

/** Observe locally available metadata without logging command lines, paths or arbitrary environment variables. */
final class ExperimentEnvironment {
    private static final String UNKNOWN = "UNAVAILABLE";

    private ExperimentEnvironment() {}

    static Map<String, Object> capture() {
        String commit = git("rev-parse", "--verify", "HEAD");
        String status = git("status", "--porcelain=v1", "--untracked-files=normal");
        var identity = new java.util.TreeMap<String, Object>();
        String source = UNKNOWN, binary = UNKNOWN;
        try {
            Path pom = Path.of("pom.xml");
            var files = tree(Path.of("src/main/java"), ".java");
            files.put("pom.xml", DevelopmentDataAccess.fingerprint(pom));
            source = ExperimentManifest.digest(ExperimentManifest.serialize(files));
        } catch (IOException ignored) {
            // A packaged application may run without the source checkout.
        }
        try {
            var location = ExperimentEnvironment.class.getProtectionDomain().getCodeSource();
            if (location != null) {
                Path path = Path.of(location.getLocation().toURI());
                binary = Files.isDirectory(path)
                        ? ExperimentManifest.digest(ExperimentManifest.serialize(tree(path, ".class")))
                        : DevelopmentDataAccess.fingerprint(path);
            }
        } catch (IOException | java.net.URISyntaxException | IllegalArgumentException ignored) {
            // Unknown class loader or unavailable artifact.
        }
        identity.put("sourceSha256", source);
        identity.put("compiledSha256", binary);
        identity.put("executionClass", status != null && status.isEmpty() && commit != null
                && !UNKNOWN.equals(source) && !UNKNOWN.equals(binary) ? "CLEAN_BUILD_CANDIDATE" : "DEVELOPMENT");
        identity.putAll(Map.of(
                "commit", commit != null && commit.matches("[0-9a-f]{40,64}") ? commit : UNKNOWN,
                "dirty", status == null ? UNKNOWN : !status.isEmpty(),
                "java", System.getProperty("java.runtime.version", UNKNOWN),
                "vendor", System.getProperty("java.vendor", UNKNOWN),
                "os", System.getProperty("os.name", UNKNOWN),
                "osVersion", System.getProperty("os.version", UNKNOWN),
                "arch", System.getProperty("os.arch", UNKNOWN),
                "processors", Runtime.getRuntime().availableProcessors(),
                "native", Map.of("nthread", Integer.toString(NativeFold.THREADS), "effectiveThreads", UNKNOWN,
                        "OMP_NUM_THREADS", threads(), "nativeVersion", UNKNOWN, "bitwiseVerified", false),
                "dependencies", Map.of(
                        "xgboost4j", dependency(ml.dmlc.xgboost4j.java.XGBoost.class, "ml.dmlc", "xgboost4j_2.12"),
                        "commons-csv", dependency(CSVFormat.class, "org.apache.commons", "commons-csv"),
                        "jackson-core", dependency(JsonParser.class, "com.fasterxml.jackson.core", "jackson-core"),
                        "jackson-databind", dependency(ObjectMapper.class, "com.fasterxml.jackson.core", "jackson-databind"))));
        return Map.copyOf(identity);
    }

    private static Map<String, String> tree(Path root, String suffix) throws IOException {
        var hashes = new java.util.TreeMap<String, String>();
        try (var paths = Files.walk(root)) {
            for (Path file : paths.filter(p -> p.toString().endsWith(suffix)).toList()) {
                hashes.put(root.relativize(file).toString().replace('\\', '/'), DevelopmentDataAccess.fingerprint(file));
            }
        }
        if (hashes.isEmpty()) throw new IOException("Empty artifact");
        return hashes;
    }

    private static String threads() {
        String value = System.getenv("OMP_NUM_THREADS");
        return value != null && value.matches("[0-9, ]+") ? value : UNKNOWN;
    }

    private static String git(String... arguments) {
        var command = new java.util.ArrayList<>(java.util.List.of("git", "--no-optional-locks"));
        command.addAll(java.util.List.of(arguments));
        try {
            Process process = new ProcessBuilder(command).redirectError(ProcessBuilder.Redirect.DISCARD).start();
            try (var stream = process.getInputStream()) {
                String output = new String(stream.readAllBytes(), StandardCharsets.UTF_8).strip();
                return process.waitFor() == 0 ? output : null;
            }
        } catch (IOException ex) {
            return null;
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            return null;
        }
    }

    private static Map<String, String> dependency(Class<?> type, String group, String artifact) {
        String version = type.getPackage().getImplementationVersion();
        String digest = UNKNOWN;
        try {
            var source = type.getProtectionDomain().getCodeSource();
            if (source != null) {
                Path file = Path.of(source.getLocation().toURI());
                if (Files.isRegularFile(file)) {
                    digest = DevelopmentDataAccess.fingerprint(file);
                    try (var jar = new JarFile(file.toFile())) {
                        var entry = jar.getEntry("META-INF/maven/" + group + "/" + artifact + "/pom.properties");
                        if (entry != null) {
                            Properties metadata = new Properties();
                            try (var input = jar.getInputStream(entry)) {
                                metadata.load(input);
                            }
                            version = metadata.getProperty("version", version);
                        }
                    }
                }
            }
        } catch (IOException | java.net.URISyntaxException | IllegalArgumentException ignored) {
            // Exploded classes and non-file class loaders may lack JAR metadata.
        }
        return Map.of("version", version == null ? UNKNOWN : version, "sha256", digest);
    }
}
