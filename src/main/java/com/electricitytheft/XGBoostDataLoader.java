package com.electricitytheft;

import java.io.IOException;
import java.io.Reader;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

public class XGBoostDataLoader {

    public static final String[] FEATURE_NAMES = {
        "MEAN",
        "STD_DEV",
        "MIN",
        "MAX",
        "MEDIAN",
        "CV",
        "PAR",
        "SKEWNESS",
        "P10",
        "P90",
        "ZERO_READING_RATE",
        "TREND",
        "LAG7_AUTOCORR",
        "WEEKEND_WEEKDAY_RATIO",
        "MONTHLY_VARIABILITY",
        "MAX_ROLLING_DROP",
        "LONGEST_LOW_CONSUMPTION_STREAK"
    };

    public static class Consumer {
        public final String consumerId;
        public final int label;
        public final float[] features;
        public final int fold;

        public Consumer(String consumerId, int label,
                        float[] features, int fold) {
            this.consumerId = consumerId;
            this.label = label;
            this.features = features;
            this.fold = fold;
        }
    }

    record Prediction(String consumerId, int fold, int label, double score) {}

    public static List<Consumer> loadDevelopment() throws IOException {
        return loadDevelopment(DevelopmentDataAccess.open());
    }

    static List<Consumer> loadDevelopment(DevelopmentDataAccess access) throws IOException {
        List<String> header = new ArrayList<>(List.of("CONS_NO", "FLAG"));
        header.addAll(List.of(FEATURE_NAMES));
        return readRows(Files.newBufferedReader(access.features()), access.assignments(), header,
                (row, id, assignment) -> {
                    if (parseLabel(row.get("FLAG")) != assignment.label()) {
                        throw new IOException("Development feature label mismatch.");
                    }
                    float[] features = new float[FEATURE_NAMES.length];
                    for (int i = 0; i < features.length; i++) {
                        features[i] = parseFeature(row.get(FEATURE_NAMES[i]));
                    }
                    return new Consumer(id, assignment.label(), features, assignment.fold());
                });
    }

    static List<Prediction> loadPredictions(DevelopmentDataAccess access) throws IOException {
        return readPredictions(access, Files.newBufferedReader(access.predictions()));
    }

    static List<Prediction> readPredictions(DevelopmentDataAccess access, Reader input) throws IOException {
        return readRows(input, access.assignments(),
                List.of("consumer_id", "fold", "actual_label", "theft_score"),
                (row, id, assignment) -> {
                    int fold = Integer.parseInt(row.get("fold").trim());
                    int label = parseLabel(row.get("actual_label"));
                    double score = Double.parseDouble(row.get("theft_score").trim());
                    if (fold != assignment.fold() || label != assignment.label()
                            || !Double.isFinite(score) || score < 0 || score > 1) {
                        throw new IOException("OOF fold, label or score invalid.");
                    }
                    return new Prediction(id, fold, label, score);
                });
    }

    @FunctionalInterface
    private interface RowParser<T> {
        T parse(CSVRecord row, String id, DevelopmentDataAccess.Assignment assignment)
                throws IOException;
    }

    // Consume each authorized assignment exactly once, regardless of CSV order.
    private static <T> List<T> readRows(Reader reader,
            Map<String, DevelopmentDataAccess.Assignment> assignments,
            List<String> header, RowParser<T> rowParser) throws IOException {
        var remaining = new HashMap<>(assignments);
        List<T> rows = new ArrayList<>(remaining.size());
        try (reader;
             CSVParser parser = CSVFormat.DEFAULT.builder().setHeader()
                     .setSkipHeaderRecord(true).setIgnoreEmptyLines(false).get().parse(reader)) {
            if (!parser.getHeaderNames().equals(header)) {
                throw new IOException("Unexpected development CSV header.");
            }
            for (CSVRecord row : parser) {
                if (!row.isConsistent()) {
                    throw new IOException("Malformed development row " + row.getRecordNumber());
                }
                String id = row.get(0).trim();
                var assignment = remaining.remove(id);
                if (assignment == null) {
                    throw new IOException("Unexpected or duplicate development ID at row "
                            + row.getRecordNumber());
                }
                rows.add(rowParser.parse(row, id, assignment));
            }
        } catch (IllegalArgumentException | java.io.UncheckedIOException e) {
            throw new IOException("Invalid development CSV.", e);
        }
        if (rows.isEmpty() || !remaining.isEmpty()) {
            throw new IOException("Incomplete development CSV, missing " + remaining.size());
        }
        return rows;
    }

    private static int parseLabel(String value)
            throws IOException {
        return switch (value.trim()) {
            case "0" -> 0;
            case "1" -> 1;
            default -> throw new IOException(
                    "Invalid FLAG: " + value);
        };
    }

    private static float parseFeature(String value)
            throws IOException {

        String text = value.trim();

        if (text.isEmpty() || text.equalsIgnoreCase("NaN")) {
            return Float.NaN;
        }

        try {
            double number = Double.parseDouble(text);

            if (!Double.isFinite(number)
                    || Math.abs(number) > Float.MAX_VALUE) {
                throw new IOException(
                        "Invalid feature: " + value);
            }

            return (float) number;
        } catch (NumberFormatException e) {
            throw new IOException(
                    "Cannot parse feature: " + value, e);
        }
    }
}
