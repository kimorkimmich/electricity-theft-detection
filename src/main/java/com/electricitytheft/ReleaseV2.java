package com.electricitytheft;

import java.io.IOException;
import java.io.Reader;
import java.nio.file.Path;
import java.time.LocalDate;
import java.time.format.DateTimeFormatter;
import java.util.*;

import org.apache.commons.csv.*;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/** The signed-off R4 inventory stays byte-identical, including its original status field. */
final class ReleaseV2 {
    static final String PIN = "f5bf4c09150f7db096b2f1d813876ab4aec45a1bf3ace2eb3ce92dc38217a06d";
    static final String MANIFEST = "proposed_manifest.json";
    static final String MASK = "observation_mask.csv";
    private static final LocalDate START = LocalDate.of(2014, 1, 1);
    private static final LocalDate GAP = LocalDate.of(2016, 9, 18);
    private static final DateTimeFormatter DATE = DateTimeFormatter.ofPattern("M/d/uuuu", Locale.US);
    static final List<String> DAYS = START.datesUntil(LocalDate.of(2016, 11, 1)).map(DATE::format).toList();

    private ReleaseV2() {}

    static String series(PreprocessingVariant variant) {
        return variant.name().toLowerCase(Locale.ROOT) + ".csv";
    }

    static JsonNode validate(Path root, DevelopmentDataAccess parent) throws IOException {
        JsonNode doc;
        try (var reader = VerifiedInput.capture(root.resolve(MANIFEST), PIN).reader()) {
            doc = new ObjectMapper().readTree(reader);
        }
        var assignments = parent.assignments();
        var hashes = doc.path("sha256");
        var expected = new HashSet<>(Set.of(MASK));
        for (var variant : PreprocessingVariant.values()) {
            expected.add(series(variant));
            expected.add(variant.featureName());
        }
        check(doc.path("version").asInt() == 2 && doc.path("partition").asText().equals("development")
                && doc.path("expectedConsumers").asInt() == assignments.size()
                && doc.path("foldCount").asInt() == 5 && doc.path("featureCount").asInt() == 17
                && doc.path("featureCalculationVersion").asInt() == FeatureExtractor.CALCULATION_VERSION
                && doc.path("featureNames").equals(new ObjectMapper().valueToTree(XGBoostDataLoader.FEATURE_NAMES))
                && doc.path("parent").path("manifestSha256").asText().equals(DevelopmentDataAccess.PHASE_1C_PIN)
                && doc.path("parent").path("assignmentSha256").asText().equals(DatasetPartitioner.ORIGINAL.developmentHash())
                && hashes.size() == expected.size() && expected.stream().allMatch(hashes::has));
        try (var mask = VerifiedInput.capture(root.resolve(MASK), hashes.get(MASK).asText()).reader();
             var raw = parent.input("sgcc_development_raw.csv").reader()) {
            verifyMasks(mask, raw, assignments);
        }
        for (var variant : PreprocessingVariant.values()) {
            for (String file : List.of(series(variant), variant.featureName())) {
                try (var input = VerifiedInput.capture(root.resolve(file), hashes.get(file).asText()).reader()) {
                    verifyMatrix(input, assignments, file.equals(variant.featureName()));
                }
            }
        }
        return doc;
    }

    private static CSVParser csv(Reader input) throws IOException {
        return CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true)
                .setIgnoreEmptyLines(false).get().parse(input);
    }

    static void verifyMatrix(Reader input, Map<String, DevelopmentDataAccess.Assignment> assignments,
                             boolean features) throws IOException {
        var remaining = new HashMap<>(assignments);
        var header = new ArrayList<>(List.of("CONS_NO", "FLAG"));
        header.addAll(features ? List.of(XGBoostDataLoader.FEATURE_NAMES) : DAYS);
        try (var rows = csv(input)) {
            check(rows.getHeaderNames().equals(header));
            for (var row : rows) {
                var expected = remaining.remove(row.get(0));
                check(row.isConsistent() && expected != null && row.get(1).equals("" + expected.label()));
                for (int i = 2; i < row.size(); i++) {
                    double value = Double.parseDouble(row.get(i));
                    check(Double.isFinite(value) && (features ? Math.abs(value) <= Float.MAX_VALUE : value >= 0));
                }
            }
        } catch (NumberFormatException invalid) {
            throw new IOException("Non-numeric release cell", invalid);
        }
        check(remaining.isEmpty());
    }

    static void verifyMasks(Reader mask, Reader raw, Map<String, DevelopmentDataAccess.Assignment> assignments)
            throws IOException {
        var remaining = new HashSet<>(assignments.keySet());
        try (var masks = csv(mask); var source = csv(raw)) {
            check(masks.getHeaderNames().equals(List.of("CONS_NO", "MASK")));
            var positions = new HashMap<LocalDate, Integer>();
            source.getHeaderMap().forEach((name, index) -> {
                if (!Set.of("CONS_NO", "FLAG").contains(name)) positions.put(LocalDate.parse(name, DATE), index);
            });
            check(positions.size() == DAYS.size() - 1 && !positions.containsKey(GAP));
            int[] columns = new int[DAYS.size()];
            for (int i = 0; i < columns.length; i++) {
                LocalDate date = START.plusDays(i);
                columns[i] = positions.getOrDefault(date, -1);
                check(columns[i] >= 0 || date.equals(GAP));
            }
            var it = masks.iterator();
            for (var row : source) {
                check(it.hasNext());
                var m = it.next();
                check(m.isConsistent() && remaining.remove(m.get(0)) && m.get(0).equals(row.get("CONS_NO")));
                String flags = m.get(1);
                check(flags.length() == columns.length);
                for (int i = 0; i < columns.length; i++) {
                    check(flags.charAt(i) == (columns[i] < 0 ? 'G' : code(row.get(columns[i]).trim())));
                }
            }
            check(!it.hasNext() && remaining.isEmpty());
        }
    }

    private static char code(String cell) {
        if (cell.isBlank() || "null".equalsIgnoreCase(cell) || "nan".equalsIgnoreCase(cell)) return 'M';
        try {
            double value = Double.parseDouble(cell);
            return Double.isFinite(value) && value >= 0 ? 'O' : 'I';
        } catch (NumberFormatException invalid) {
            return 'I';
        }
    }

    private static void check(boolean valid) throws IOException {
        if (!valid) throw new IOException("Invalid v2 release schema, membership, value or mask");
    }
}
