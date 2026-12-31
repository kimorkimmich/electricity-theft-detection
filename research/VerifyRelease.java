package com.electricitytheft;

import java.io.IOException;

/** Read-only release smoke check. No model or output directory is created. */
public class VerifyRelease {
    public static void main(String[] args) throws Exception {
        var access = DevelopmentDataAccess.open();
        var inputs = access.experimentInputs();
        var variant = PreprocessingVariant.valueOf(inputs.get("variant").toString());
        var consumers = XGBoostDataLoader.loadDevelopment(access);
        if (consumers.size() != 36012 || !inputs.get("manifestSha256").equals(ReleaseV2.PIN)) {
            throw new IOException("Unexpected release");
        }
        try (var readings = access.readings(variant).reader(); var masks = access.observationMask().reader()) {
            if (readings.lines().count() != 36013 || masks.lines().count() != 36013) throw new IOException();
        }
        for (String forbidden : new String[] { "sgcc_development_raw.csv", PreprocessingVariant.CAPPED.legacyFeatureName(),
                "oof_predictions.csv", ReleaseV2.series(variant == PreprocessingVariant.CAPPED
                ? PreprocessingVariant.UNCAPPED : PreprocessingVariant.CAPPED) }) {
            try {
                access.input(forbidden);
                throw new AssertionError("Mixed release");
            } catch (IOException expected) {
                // No cross-version, cross-variant or historical prediction access.
            }
        }
        System.out.println("PASS " + variant + " consumers=" + consumers.size() + " features="
                + consumers.getFirst().features.length + " sha256=" + inputs.get("featureSha256"));
    }
}
