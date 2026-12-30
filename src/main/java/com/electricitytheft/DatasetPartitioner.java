package com.electricitytheft;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.time.format.ResolverStyle;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

import com.fasterxml.jackson.databind.ObjectMapper;

/** Offline preparation only. Never called by development workflows. */
public final class DatasetPartitioner {
    private DatasetPartitioner() {}

    static final String RAW = "data set.csv";
    static final String SPLIT = "sgcc_split_assignments.csv";
    static final String DEV_RAW = "sgcc_development_raw.csv";
    static final String DEV_HASH = "0df1587a3a33a2eb2eb179734bfb3539ac3c96010c6eecbb11a55a3e49dcee21";
    private static final CSVFormat CSV = CSVFormat.DEFAULT.builder().setIgnoreEmptyLines(false).get();
    private static final List<String> HEADER = List.of("CONS_NO", "FLAG", "SPLIT", "CV_FOLD");

    record Source(int development, int holdout, int excluded, String rawHash, String splitHash,
                  String developmentHash) {}
    static final Source ORIGINAL = new Source(36012, 6355, 5,
            "0984e482a49013bd590784bcba0b6c539327c0663ed73c0891ffb145c68cb586",
            "c2e2251e0d6dac67317df7ed76fb6a11726cf0150a4870b14856f631e440a71b", DEV_HASH);

    private record Member(String label, boolean development) {}

    public static void main(String[] args) throws IOException {
        var variant = PreprocessingVariant.fromArgs(args);
        String pin = prepare(Path.of("dataset"), ORIGINAL, variant);
        System.out.println("Published dataset/isolated. Store development manifest SHA-256 externally: " + pin);
    }

    static String prepare(Path directory, Source source, PreprocessingVariant variant) throws IOException {
        Path root = directory.toAbsolutePath().normalize();
        DevelopmentDataAccess.checkDirectory(root);
        Path destination = root.resolve("isolated");
        check(Files.notExists(destination, LinkOption.NOFOLLOW_LINKS), "Isolation destination exists");
        verifySources(root, source);
        Path work = Files.createTempDirectory(root, ".preparation-");
        Path pending = Files.createDirectory(work.resolve("pending"));
        Path dev = Files.createDirectory(pending.resolve("development"));
        Path hold = Files.createDirectory(pending.resolve("holdout"));
        try {
            var members = splitAssignments(root.resolve(SPLIT), dev, hold, source);
            splitReadings(root.resolve(RAW), dev, hold, members, source.excluded());
            verifySources(root, source);
            String pin = preprocess(dev, source, variant);
            Files.move(dev.resolve("generated"), work.resolve("cleaning-audit"));
            Files.move(pending, destination);
            return pin;
        } catch (UncheckedIOException ex) {
            throw new IOException("Malformed preparation input", ex);
        }
    }

    private static void verifySources(Path root, Source source) throws IOException {
        verify(root.resolve(RAW), source.rawHash());
        verify(root.resolve(SPLIT), source.splitHash());
    }

    private static void verify(Path file, String expected) throws IOException {
        check(Files.isRegularFile(file, LinkOption.NOFOLLOW_LINKS)
                && file.toRealPath().equals(file)
                && DevelopmentDataAccess.fingerprint(file).equals(expected), "Missing or changed " + file);
    }

    private static CSVPrinter output(Path file) throws IOException {
        return new CSVPrinter(Files.newBufferedWriter(file, StandardOpenOption.CREATE_NEW), CSV);
    }

    private static Map<String, Member> splitAssignments(Path file, Path dev, Path hold, Source source)
            throws IOException {
        Map<String, Member> members = new HashMap<>();
        Path assignments = dev.resolve(DevelopmentDataAccess.ASSIGNMENTS);
        int count = 0;
        try (var reader = Files.newBufferedReader(file); var parser = CSV.parse(reader);
                var development = output(assignments);
                var holdout = output(hold.resolve("sgcc_holdout_assignments.csv"))) {
            var rows = parser.iterator();
            check(rows.hasNext() && rows.next().toList().equals(HEADER), "Unexpected split header");
            development.printRecord(HEADER);
            holdout.printRecord(HEADER);
            while (rows.hasNext()) {
                CSVRecord row = rows.next();
                check(row.size() == 4 && validId(row.get(0)) && row.get(1).matches("[01]"),
                        "Invalid assignment");
                boolean active = row.get(2).equals("development");
                check(active ? row.get(3).matches("[0-4]") :
                        row.get(2).equals("test") && row.get(3).isEmpty(), "Invalid split or fold");
                check(members.putIfAbsent(row.get(0), new Member(row.get(1), active)) == null,
                        "Duplicate or overlapping assignment");
                if (active) count++;
                (active ? development : holdout).printRecord(row);
            }
        }
        check(count == source.development() && members.size() - count == source.holdout(),
                "Incorrect partition populations");
        verify(assignments, source.developmentHash());
        return members;
    }

    private static void splitReadings(Path file, Path dev, Path hold, Map<String, Member> remaining,
                                      int expectedExcluded) throws IOException {
        var seen = new HashSet<String>();
        int excluded = 0;
        try (var reader = Files.newBufferedReader(file); var parser = CSV.parse(reader);
                var development = output(dev.resolve(DEV_RAW));
                var holdout = output(hold.resolve("sgcc_holdout_raw.csv"))) {
            var rows = parser.iterator();
            check(rows.hasNext(), "Empty raw file");
            var header = new ArrayList<>(rows.next().toList());
            check(header.size() > 2, "Missing readings");
            header.set(0, header.get(0).replaceFirst("^\uFEFF", ""));
            int id = header.indexOf("CONS_NO");
            int label = header.indexOf("FLAG");
            check(id >= 0 && label >= 0, "Missing metadata");
            var format = DateTimeFormatter.ofPattern("M/d/uuuu", Locale.US)
                    .withResolverStyle(ResolverStyle.STRICT);
            var dates = new HashSet<LocalDate>();
            for (int j = 0; j < header.size(); j++) {
                if (j == id || j == label) continue;
                check(dates.add(LocalDate.parse(header.get(j), format)), "Repeated date");
            }
            development.printRecord(header);
            holdout.printRecord(header);
            while (rows.hasNext()) {
                var row = rows.next();
                check(row.size() == header.size() && validId(row.get(id)) && seen.add(row.get(id))
                        && row.get(label).matches("[01]"), "Invalid or repeated raw consumer");
                Member member = remaining.remove(row.get(id));
                boolean empty = true;
                for (int j = 0; j < row.size(); j++) {
                    if (j == id || j == label || row.get(j).isEmpty()) continue;
                    double value = Double.parseDouble(row.get(j));
                    check(Double.isFinite(value) && value >= 0, "Invalid reading");
                    empty = false;
                }
                if (member == null && empty) {
                    excluded++;
                    continue;
                }
                check(member != null && !empty && member.label().equals(row.get(label)),
                        "Unknown, empty or mislabelled consumer");
                (member.development() ? development : holdout).printRecord(row);
            }
        } catch (java.time.DateTimeException | NumberFormatException ex) {
            throw new IOException("Invalid raw date or reading", ex);
        }
        check(remaining.isEmpty() && excluded == expectedExcluded, "Incomplete raw coverage");
    }

    private static boolean validId(String id) {
        return !id.isBlank() && id.equals(id.strip());
    }

    // Only consumer-local operations belong here. Fit learned transforms inside each training fold.
    private static String preprocess(Path dev, Source source, PreprocessingVariant variant) throws IOException {
        var hashes = new TreeMap<String, String>();
        for (String name : List.of(DevelopmentDataAccess.ASSIGNMENTS, DEV_RAW)) {
            hashes.put(name, DevelopmentDataAccess.fingerprint(dev.resolve(name)));
        }
        var access = provision(dev, source, variant, hashes);
        var cleaned = DataCleaner.clean(access);
        for (Path path : List.of(cleaned.cleaned, cleaned.uncapped)) {
            String name = path.getFileName().toString();
            Files.copy(path, dev.resolve(name));
            hashes.put(name, DevelopmentDataAccess.fingerprint(dev.resolve(name)));
        }
        access = provision(dev, source, variant, hashes);
        Path features = FeatureExtractor.extract(access, variant);
        Files.move(features, dev.resolve(variant.featureName()));
        hashes.put(variant.featureName(), DevelopmentDataAccess.fingerprint(dev.resolve(variant.featureName())));
        access = provision(dev, source, variant, hashes);
        XGBoostDataLoader.loadDevelopment(access);
        return DevelopmentDataAccess.fingerprint(dev.resolve(DevelopmentDataAccess.MANIFEST));
    }

    private static DevelopmentDataAccess provision(Path dev, Source source, PreprocessingVariant variant,
                                                   Map<String, String> hashes) throws IOException {
        var doc = new TreeMap<String, Object>();
        doc.put("partition", "development");
        doc.put("version", 1);
        doc.put("expectedConsumers", source.development());
        doc.put("foldCount", 5);
        doc.put("featureCount", 17);
        doc.put("historicalProvenance", "UNVERIFIED");
        doc.put("featureVariant", variant.name());
        doc.put("sourceRawSha256", source.rawHash());
        doc.put("sourceSplitSha256", source.splitHash());
        doc.put("sha256", hashes);
        Path manifest = dev.resolve(DevelopmentDataAccess.MANIFEST);
        Files.write(manifest, new ObjectMapper().writeValueAsBytes(doc));
        return DevelopmentDataAccess.staging(dev, DevelopmentDataAccess.fingerprint(manifest), source.development());
    }

    private static void check(boolean ok, String message) throws IOException {
        if (!ok) throw new IOException(message);
    }
}
