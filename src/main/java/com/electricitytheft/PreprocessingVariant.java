package com.electricitytheft;

import java.util.Locale;

/** A deliberate selection shared by the desktop and command-line workflows. */
public enum PreprocessingVariant {
    CAPPED, UNCAPPED;

    public String inputName() {
        return "sgcc_development_" + name().toLowerCase(Locale.ROOT) + ".csv";
    }

    public String featureName() {
        return "sgcc_development_features_" + name().toLowerCase(Locale.ROOT) + "_v" + FeatureExtractor.CALCULATION_VERSION + ".csv";
    }

    String legacyFeatureName() {
        return "sgcc_development_features_" + name().toLowerCase(Locale.ROOT) + "_v1.csv";
    }

    static PreprocessingVariant fromArgs(String[] args) {
        if (args.length != 1) {
            throw new IllegalArgumentException("Specify exactly one variant: CAPPED or UNCAPPED.");
        }
        return valueOf(args[0]);
    }
}
