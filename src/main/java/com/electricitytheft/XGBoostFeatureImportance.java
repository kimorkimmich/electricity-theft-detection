package com.electricitytheft;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;

import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;

public class XGBoostFeatureImportance {

    private static final int NUM_FOLDS = 5;
    private static final double WEIGHT_MULTIPLIER = 0.1;
    private static final int BOOSTING_ROUNDS = 150;

    private static final String[] FEATURE_NAMES =
            XGBoostDataLoader.FEATURE_NAMES;

    private static final int NUM_FEATURES =
            FEATURE_NAMES.length;

    private record FeatureResult(
            String name,
            double meanGain,
            double sdGain,
            double meanWeight,
            double meanCover
    ) {}

    public static void main(String[] args) throws Exception {

        Locale.setDefault(Locale.US);

        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        ExperimentRun.execute(access, ExperimentRun.Type.IMPORTANCE, plan(access),
                run -> perform(access, run));
    }

    static ExperimentPlan plan(DevelopmentDataAccess access) {
        return ExperimentPlan.training("Normalize gain, weight and cover within each fold; aggregate across folds",
                Map.of("weightMultiplier", WEIGHT_MULTIPLIER),
                ExperimentPlan.folds(ExperimentPlan.classRatios(access), 94, BOOSTING_ROUNDS,
                        ratio -> buildParameters(ratio * WEIGHT_MULTIPLIER)));
    }

    private static void perform(DevelopmentDataAccess access, ExperimentRun run) throws Exception {
        Path outputDir = run.artifacts();
        List<XGBoostDataLoader.Consumer> development =
                XGBoostDataLoader.loadDevelopment(access);

        System.out.println(
                "========================================");
        System.out.println(
                " XGBOOST FEATURE IMPORTANCE");
        System.out.println(
                "========================================");

        System.out.println("Features: " + NUM_FEATURES);
        System.out.println("Development: " + development.size());

        double[][] gain =
                new double[NUM_FOLDS][NUM_FEATURES];

        double[][] weight =
                new double[NUM_FOLDS][NUM_FEATURES];

        double[][] cover =
                new double[NUM_FOLDS][NUM_FEATURES];

        // Train one model for each fold

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            List<XGBoostDataLoader.Consumer> training =
                    new ArrayList<>();

            int positives = 0;
            int negatives = 0;

            for (XGBoostDataLoader.Consumer consumer
                    : development) {

                if (consumer.fold != fold) {

                    training.add(consumer);

                    if (consumer.label == 1) {
                        positives++;
                    } else {
                        negatives++;
                    }
                }
            }

            if (positives == 0 || negatives == 0) {
                throw new IllegalStateException(
                        "Invalid training class distribution");
            }

            double classRatio =
                    (double) negatives / positives;

            double scalePosWeight =
                    classRatio * WEIGHT_MULTIPLIER;

            System.out.printf(
                    "%nFold %d | Training: %d"
                            + " | Fraud weight: %.4f%n",
                    fold + 1,
                    training.size(),
                    scalePosWeight
            );

            DMatrix trainMatrix = createMatrix(training);

            Booster model = null;

            try {

                Map<String, Object> params =
                        buildParameters(scalePosWeight);

                run.checkFit(94, fold, BOOSTING_ROUNDS, params);
                model = XGBoost.train(
                        trainMatrix,
                        params,
                        BOOSTING_ROUNDS,
                        new HashMap<String, DMatrix>(),
                        null,
                        null
                );

                // Extract importance from trained model

                Map<String, Double> gainMap =
                        model.getScore("", "gain");

                Map<String, Double> weightMap =
                        model.getScore("", "weight");

                Map<String, Double> coverMap =
                        model.getScore("", "cover");

                gain[fold] = normalizeImportance(gainMap);

                weight[fold] = normalizeImportance(weightMap);

                cover[fold] = normalizeImportance(coverMap);

                System.out.println(
                        "Feature importance extracted.");

            } finally {

                if (model != null) {
                    model.dispose();
                }

                trainMatrix.dispose();
            }
        }

        // Aggregate results across all five folds

        List<FeatureResult> results = new ArrayList<>();

        for (int feature = 0;
             feature < NUM_FEATURES;
             feature++) {

            double[] featureGain =
                    new double[NUM_FOLDS];

            double[] featureWeight =
                    new double[NUM_FOLDS];

            double[] featureCover =
                    new double[NUM_FOLDS];

            for (int fold = 0; fold < NUM_FOLDS; fold++) {

                featureGain[fold] =
                        gain[fold][feature];

                featureWeight[fold] =
                        weight[fold][feature];

                featureCover[fold] =
                        cover[fold][feature];
            }

            results.add(new FeatureResult(
                    FEATURE_NAMES[feature],
                    mean(featureGain),
                    standardDeviation(featureGain),
                    mean(featureWeight),
                    mean(featureCover)
            ));
        }

        // Rank features by mean normalized gain

        results.sort(
                Comparator.comparingDouble(
                        FeatureResult::meanGain)
                        .reversed()
        );

        printResults(results);

        writeSummary(outputDir, results);

        writePerFoldResults(outputDir, gain, weight, cover);

        System.out.println(
                "\nResults saved to: "
                        + outputDir.toAbsolutePath());
    }

    // --------------------------------------------------
    // TRIAL 94 HYPERPARAMETERS
    // --------------------------------------------------

    private static Map<String, Object> buildParameters(
            double scalePosWeight) {

        Map<String, Object> params = new HashMap<>();

        params.put("objective", "binary:logistic");
        params.put("booster", "gbtree");
        params.put("tree_method", "hist");

        params.put("max_depth", 9);
        params.put("eta", 0.03);
        params.put("min_child_weight", 10);

        params.put("subsample", 1.0);
        params.put("colsample_bytree", 0.6);

        params.put("gamma", 0.0);
        params.put("lambda", 10.0);
        params.put("alpha", 0.1);

        params.put("scale_pos_weight", scalePosWeight);

        params.put("eval_metric", "aucpr");
        params.put("seed", 42);
        params.put("verbosity", 0);

        return params;
    }

    // --------------------------------------------------
    // CREATE DMATRIX
    // --------------------------------------------------

    private static DMatrix createMatrix(
            List<XGBoostDataLoader.Consumer> consumers)
            throws Exception {

        int rows = consumers.size();

        float[] data =
                new float[rows * NUM_FEATURES];

        float[] labels =
                new float[rows];

        for (int i = 0; i < rows; i++) {

            XGBoostDataLoader.Consumer consumer =
                    consumers.get(i);

            System.arraycopy(
                    consumer.features,
                    0,
                    data,
                    i * NUM_FEATURES,
                    NUM_FEATURES
            );

            labels[i] = consumer.label;
        }

        DMatrix matrix = new DMatrix(
                data,
                rows,
                NUM_FEATURES,
                Float.NaN
        );

        matrix.setLabel(labels);

        return matrix;
    }

    // --------------------------------------------------
    // NORMALIZE FEATURE IMPORTANCE
    // --------------------------------------------------

    private static double[] normalizeImportance(
            Map<String, Double> importanceMap) {

        double[] values =
                new double[NUM_FEATURES];

        double total = 0;

        for (int i = 0; i < NUM_FEATURES; i++) {

            String featureKey = "f" + i;

            double value = importanceMap.getOrDefault(
                    featureKey, 0.0);

            values[i] = value;

            total += value;
        }

        if (total > 0) {

            for (int i = 0; i < NUM_FEATURES; i++) {

                values[i] =
                        values[i] / total * 100.0;
            }
        }

        return values;
    }

    // --------------------------------------------------
    // MEAN
    // --------------------------------------------------

    private static double mean(double[] values) {

        double sum = 0;

        for (double value : values) {
            sum += value;
        }

        return sum / values.length;
    }

    // --------------------------------------------------
    // SAMPLE STANDARD DEVIATION
    // --------------------------------------------------

    private static double standardDeviation(
            double[] values) {

        if (values.length < 2) {
            return 0;
        }

        double average = mean(values);

        double sum = 0;

        for (double value : values) {

            double difference = value - average;

            sum += difference * difference;
        }

        return Math.sqrt(sum / (values.length - 1));
    }

    // --------------------------------------------------
    // PRINT FEATURE RANKING
    // --------------------------------------------------

    private static void printResults(
            List<FeatureResult> results) {

        System.out.println(
                "\n========================================");

        System.out.println(
                " FEATURE IMPORTANCE RANKING");

        System.out.println(
                "========================================");

        System.out.printf(
                "%-5s %-35s %10s %10s %10s %10s%n",
                "Rank",
                "Feature",
                "Gain %",
                "Gain SD",
                "Weight %",
                "Cover %"
        );

        double cumulativeGain = 0;

        for (int i = 0; i < results.size(); i++) {

            FeatureResult result = results.get(i);

            cumulativeGain += result.meanGain();

            System.out.printf(
                    "%-5d %-35s %10.4f %10.4f "
                            + "%10.4f %10.4f%n",

                    i + 1,
                    result.name(),
                    result.meanGain(),
                    result.sdGain(),
                    result.meanWeight(),
                    result.meanCover()
            );
        }

        System.out.printf(
                "%nTotal normalized gain: %.4f%%%n",
                cumulativeGain);

        System.out.println(
                "\nTOP 5 FEATURES");

        for (int i = 0;
             i < Math.min(5, results.size());
             i++) {

            FeatureResult result = results.get(i);

            System.out.printf(
                    "%d. %s | Gain: %.4f%%%n",
                    i + 1,
                    result.name(),
                    result.meanGain());
        }
    }

    // --------------------------------------------------
    // WRITE SUMMARY CSV
    // --------------------------------------------------

    private static void writeSummary(
            Path outputDir,
            List<FeatureResult> results)
            throws Exception {

        Path output = outputDir.resolve(
                "feature_importance_summary.csv");

        try (BufferedWriter writer =
                     Files.newBufferedWriter(output,
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "rank,feature,mean_gain_percent,"
                            + "sd_gain,mean_weight_percent,"
                            + "mean_cover_percent,"
                            + "cumulative_gain_percent");

            writer.newLine();

            double cumulativeGain = 0;

            for (int i = 0; i < results.size(); i++) {

                FeatureResult result = results.get(i);

                cumulativeGain += result.meanGain();

                writer.write(String.format(
                        Locale.US,

                        "%d,%s,%.8f,%.8f,%.8f,%.8f,%.8f",

                        i + 1,
                        result.name(),
                        result.meanGain(),
                        result.sdGain(),
                        result.meanWeight(),
                        result.meanCover(),
                        cumulativeGain
                ));

                writer.newLine();
            }
        }
    }

    // --------------------------------------------------
    // WRITE PER-FOLD IMPORTANCE
    // --------------------------------------------------

    private static void writePerFoldResults(
            Path outputDir,
            double[][] gain,
            double[][] weight,
            double[][] cover)
            throws Exception {

        Path output = outputDir.resolve(
                "feature_importance_per_fold.csv");

        try (BufferedWriter writer =
                     Files.newBufferedWriter(output,
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "fold,feature,gain_percent,"
                            + "weight_percent,cover_percent");

            writer.newLine();

            for (int fold = 0; fold < NUM_FOLDS; fold++) {

                for (int feature = 0;
                     feature < NUM_FEATURES;
                     feature++) {

                    writer.write(String.format(
                            Locale.US,

                            "%d,%s,%.8f,%.8f,%.8f",

                            fold + 1,
                            FEATURE_NAMES[feature],
                            gain[fold][feature],
                            weight[fold][feature],
                            cover[fold][feature]
                    ));

                    writer.newLine();
                }
            }
        }
    }
}
