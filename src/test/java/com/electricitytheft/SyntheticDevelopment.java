package com.electricitytheft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Map;
import java.util.TreeMap;
import com.fasterxml.jackson.databind.ObjectMapper;

final class SyntheticDevelopment {
    final Path root;
    final Map<String, String> hashes = new TreeMap<>();
    String pin;
    String variant = "UNVERIFIED";
    static final String ASSIGN = DevelopmentDataAccess.ASSIGNMENTS;
    static final String FEATURES = DevelopmentDataAccess.FEATURES;
    static final String OOF = DevelopmentDataAccess.OOF;

    SyntheticDevelopment(Path root) throws IOException {
        this.root = Files.createDirectories(root).toRealPath();
        put(ASSIGN, assignments());
    }

    static String assignments() {
        StringBuilder csv = new StringBuilder("CONS_NO,FLAG,SPLIT,CV_FOLD\n");
        for (int i = 0; i < 10; i++) {
            csv.append("C" + i + "," + i % 2 + ",development," + i / 2 + "\n");
        }
        return csv.toString();
    }

    static String features() {
        StringBuilder csv = new StringBuilder("CONS_NO,FLAG,"
                + String.join(",", XGBoostDataLoader.FEATURE_NAMES) + "\n");
        for (int i = 0; i < 10; i++) {
            csv.append("C" + i + "," + i % 2 + ",1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17\n");
        }
        return csv.toString();
    }

    static String predictions() {
        StringBuilder csv = new StringBuilder("consumer_id,fold,actual_label,theft_score\n");
        for (int i = 0; i < 10; i++) {
            csv.append("C" + i + "," + i / 2 + "," + i % 2 + ",0.25\n");
        }
        return csv.toString();
    }

    void put(String name, String content) throws IOException {
        hashes.put(name, hash(Files.writeString(root.resolve(name), content)));
        Map<String, Object> doc = Map.of("partition", "development", "version", 1,
                "expectedConsumers", 10, "foldCount", 5, "featureCount", 17,
                "historicalProvenance", "UNVERIFIED", "sha256", hashes,
                "featureVariant", variant, "oofFeatureSha256", hashes.getOrDefault(FEATURES, ""),
                "oofAssignmentSha256", hashes.get(ASSIGN));
        pin = hash(Files.write(root.resolve(DevelopmentDataAccess.MANIFEST),
                new ObjectMapper().writeValueAsBytes(doc)));
    }

    static String hash(Path file) throws IOException {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
                    .digest(Files.readAllBytes(file)));
        } catch (NoSuchAlgorithmException ex) {
            throw new AssertionError(ex);
        }
    }

    DevelopmentDataAccess open() throws IOException {
        return new DevelopmentDataAccess(root, pin, 10);
    }

    interface Operation {
        void run() throws IOException;
    }

    static void rejects(Operation action) {
        try {
            action.run();
            org.junit.Assert.fail("Expected failure");
        } catch (IOException expected) {
            // Only I/O validation failures qualify.
        }
    }
}
