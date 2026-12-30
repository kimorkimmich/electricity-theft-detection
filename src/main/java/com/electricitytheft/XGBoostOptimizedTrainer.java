package com.electricitytheft;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;

public class XGBoostOptimizedTrainer {

    private static final int NUM_FOLDS = 5;
    private static final int BOOSTING_ROUNDS = 150;
    private static final int SEED = 42;

    private static final double WEIGHT_MULTIPLIER = 0.1;

    private static final int NUM_FEATURES =
            XGBoostDataLoader.FEATURE_NAMES.length;

    private static final double[] RECALL_TARGETS =
            {0.80, 0.85, 0.90, 0.95, 0.98};

    private static final double[] TOP_PERCENTAGES =
            {0.10, 0.15, 0.20, 0.25, 0.30};

    private record Prediction(
            String consumerId,
            int fold,
            int actual,
            double score
    ) {}

    private record Metrics(
            int tn,
            int fp,
            int fn,
            int tp,
            double accuracy,
            double precision,
            double recall,
            double f1,
            double f2,
            double fpr,
            double shortlistRate,
            double workloadReduction
    ) {}

    private record ThresholdResult(
            double threshold,
            Metrics metrics
    ) {}

    private record TopKResult(
            int fold,
            double percentage,
            int total,
            int k,
            int positives,
            int captured,
            double precision,
            double recall,
            double lift,
            double workloadReduction
    ) {}

    private record FoldResult(
            int fold,
            double ap,
            double rocAuc,
            double trainingSeconds,
            double inferenceSeconds
    ) {}

    public static void main(String[] args) throws Exception {

        Locale.setDefault(Locale.US);

        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        ExperimentRun.execute(access, ExperimentRun.Type.OPTIMIZED, plan(access),
                run -> perform(access, run));
    }

    static ExperimentPlan plan(DevelopmentDataAccess access) {
        return ExperimentPlan.training("Pooled distinct-score sweep, max F1/F2 and recall constraints;"
                + " per-fold round K by descending score, ID tie break",
                Map.of("recallTargets", RECALL_TARGETS, "topFractions", TOP_PERCENTAGES,
                        "weightMultiplier", WEIGHT_MULTIPLIER),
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
                " OPTIMIZED XGBOOST - TRIAL 94");
        System.out.println(
                "========================================");

        System.out.println("Features: " + NUM_FEATURES);
        System.out.println("Development: " + development.size());
        System.out.println("Boosting rounds: " + BOOSTING_ROUNDS);

        List<Prediction> pooledPredictions =
                new ArrayList<>();

        List<FoldResult> foldResults =
                new ArrayList<>();

        List<TopKResult> topKResults =
                new ArrayList<>();

        // ----------------------------------------------
        // FIVE-FOLD CROSS-VALIDATION
        // ----------------------------------------------

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            List<XGBoostDataLoader.Consumer> training =
                    new ArrayList<>();

            List<XGBoostDataLoader.Consumer> validation =
                    new ArrayList<>();

            int positives = 0;
            int negatives = 0;

            for (XGBoostDataLoader.Consumer consumer
                    : development) {

                if (consumer.fold == fold) {

                    validation.add(consumer);

                } else {

                    training.add(consumer);

                    if (consumer.label == 1) {
                        positives++;
                    } else {
                        negatives++;
                    }
                }
            }

            if (positives == 0 || negatives == 0
                    || validation.isEmpty()) {

                throw new IllegalStateException(
                        "Invalid fold: " + fold);
            }

            double scalePosWeight =
                    ((double) negatives / positives)
                            * WEIGHT_MULTIPLIER;

            System.out.println(
                    "\n----------------------------------------");

            System.out.println("FOLD " + (fold + 1));

            System.out.println(
                    "Training: " + training.size());

            System.out.println(
                    "Validation: " + validation.size());

            System.out.printf(
                    "Fraud weight: %.6f%n",
                    scalePosWeight);

            DMatrix trainMatrix = null;
            DMatrix validationMatrix = null;
            Booster model = null;

            try {

                trainMatrix = createMatrix(training);

                validationMatrix = createMatrix(validation);

                Map<String, Object> params =
                        buildParameters(scalePosWeight);

                run.checkFit(94, fold, BOOSTING_ROUNDS, params);
                long trainStart = System.nanoTime();

                model = XGBoost.train(
                        trainMatrix,
                        params,
                        BOOSTING_ROUNDS,
                        new HashMap<String, DMatrix>(),
                        null,
                        null
                );

                double trainingSeconds =
                        (System.nanoTime() - trainStart) / 1e9;

                long inferenceStart = System.nanoTime();

                float[][] scores =
                        model.predict(validationMatrix);

                double inferenceSeconds =
                        (System.nanoTime() - inferenceStart) / 1e9;

                List<Prediction> foldPredictions =
                        new ArrayList<>();

                for (int i = 0; i < validation.size(); i++) {

                    XGBoostDataLoader.Consumer consumer =
                            validation.get(i);

                    double score = scores[i][0];

                    if (!Double.isFinite(score)
                            || score < 0 || score > 1) {

                        throw new IllegalStateException(
                                "Invalid prediction for "
                                        + consumer.consumerId);
                    }

                    Prediction prediction = new Prediction(
                            consumer.consumerId,
                            fold,
                            consumer.label,
                            score
                    );

                    foldPredictions.add(prediction);
                    pooledPredictions.add(prediction);
                }

                sortPredictions(foldPredictions);

                double ap =
                        averagePrecision(foldPredictions);

                double rocAuc =
                        rocAuc(foldPredictions);

                foldResults.add(new FoldResult(
                        fold,
                        ap,
                        rocAuc,
                        trainingSeconds,
                        inferenceSeconds
                ));

                System.out.printf(
                        "Average Precision: %.6f%n", ap);

                System.out.printf(
                        "ROC-AUC: %.6f%n", rocAuc);

                System.out.printf(
                        "Training time: %.4f seconds%n",
                        trainingSeconds);

                System.out.printf(
                        "Inference time: %.4f seconds%n",
                        inferenceSeconds);

                for (double percentage : TOP_PERCENTAGES) {

                    TopKResult result = evaluateTopK(
                            foldPredictions,
                            fold,
                            percentage
                    );

                    topKResults.add(result);

                    System.out.printf(
                            "Top %.0f%% | Precision: %.2f%%"
                                    + " | Recall: %.2f%%"
                                    + " | Lift: %.4f%n",

                            percentage * 100,
                            result.precision() * 100,
                            result.recall() * 100,
                            result.lift()
                    );
                }

            } finally {

                if (model != null) {
                    model.dispose();
                }

                if (trainMatrix != null) {
                    trainMatrix.dispose();
                }

                if (validationMatrix != null) {
                    validationMatrix.dispose();
                }
            }
        }

        if (pooledPredictions.size() != development.size()) {

            throw new IllegalStateException(
                    "Incomplete out-of-fold predictions.");
        }

        // ----------------------------------------------
        // POOLED OUT-OF-FOLD EVALUATION
        // ----------------------------------------------

        sortPredictions(pooledPredictions);

        double pooledAP =
                averagePrecision(pooledPredictions);

        double pooledROC =
                rocAuc(pooledPredictions);

        double[] apValues = foldResults.stream()
                .mapToDouble(FoldResult::ap)
                .toArray();

        double[] rocValues = foldResults.stream()
                .mapToDouble(FoldResult::rocAuc)
                .toArray();

        System.out.println(
                "\n========================================");

        System.out.println(" CROSS-VALIDATION SUMMARY");

        System.out.println(
                "========================================");

        System.out.printf(
                "Mean AP: %.6f +/- %.6f%n",
                mean(apValues),
                standardDeviation(apValues));

        System.out.printf(
                "Mean ROC-AUC: %.6f +/- %.6f%n",
                mean(rocValues),
                standardDeviation(rocValues));

        System.out.printf(
                "Pooled AP: %.6f%n", pooledAP);

        System.out.printf(
                "Pooled ROC-AUC: %.6f%n", pooledROC);

        // ----------------------------------------------
        // THRESHOLD OPTIMIZATION
        // ----------------------------------------------

        List<ThresholdResult> sweep =
                thresholdSweep(pooledPredictions);

        ThresholdResult bestF1 = sweep.stream()
                .max(Comparator
                        .comparingDouble(
                                (ThresholdResult r) ->
                                        r.metrics().f1())
                        .thenComparingDouble(
                                r -> r.metrics().recall()))
                .orElseThrow();

        ThresholdResult bestF2 = sweep.stream()
                .max(Comparator
                        .comparingDouble(
                                (ThresholdResult r) ->
                                        r.metrics().f2())
                        .thenComparingDouble(
                                r -> r.metrics().recall()))
                .orElseThrow();

        Map<String, ThresholdResult> candidates =
                new LinkedHashMap<>();

        candidates.put("MAX_F1", bestF1);
        candidates.put("MAX_F2", bestF2);

        for (double target : RECALL_TARGETS) {

            ThresholdResult selected =
                    selectRecallThreshold(sweep, target);

            candidates.put(
                "THRESHOLD_AT_RECALL_" + Math.round(target * 100),
                selected
            );
        }

        System.out.println(
                "\n========================================");

        System.out.println(" OPTIMIZED THRESHOLDS");

        System.out.println(
                "========================================");

        System.out.println(
                "Thresholds evaluated: " + sweep.size());

        for (Map.Entry<String, ThresholdResult> entry
                : candidates.entrySet()) {

            printThreshold(
                    entry.getKey(),
                    entry.getValue()
            );
        }

        printTopKSummary(topKResults);

        // ----------------------------------------------
        // EXPORT RESULTS
        // ----------------------------------------------

        writePredictions(outputDir, pooledPredictions);

        writeThresholdSweep(outputDir, sweep);

        writeThresholdCandidates(outputDir, candidates);

        writeTopKResults(outputDir, topKResults);

        writeTopKSummary(outputDir, topKResults);

        writeFoldSummary(outputDir, foldResults);

        System.out.println(
                "\nResults saved to: "
                        + outputDir.toAbsolutePath());
    }

    // ==================================================
    // TRIAL 94 HYPERPARAMETERS
    // ==================================================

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
        params.put("seed", SEED);
        params.put("verbosity", 0);

        return params;
    }

    // ==================================================
    // CREATE DMATRIX
    // ==================================================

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

    // ==================================================
    // SORT PREDICTIONS
    // ==================================================

    private static void sortPredictions(
            List<Prediction> predictions) {

        predictions.sort(
                Comparator.comparingDouble(
                        Prediction::score)
                        .reversed()
                        .thenComparing(Prediction::consumerId)
        );
    }

    private static int countPositives(
            List<Prediction> predictions) {

        int positives = 0;

        for (Prediction prediction : predictions) {

            if (prediction.actual() == 1) {
                positives++;
            }
        }

        return positives;
    }

    // ==================================================
    // AVERAGE PRECISION
    // ==================================================

    private static double averagePrecision(
            List<Prediction> sorted) {

        int positives = countPositives(sorted);

        if (positives == 0) {
            return 0;
        }

        int tp = 0;
        int fp = 0;

        double ap = 0;
        double previousRecall = 0;

        int i = 0;

        while (i < sorted.size()) {

            double score = sorted.get(i).score();

            while (i < sorted.size()
                    && Double.compare(
                            sorted.get(i).score(), score) == 0) {

                if (sorted.get(i).actual() == 1) {
                    tp++;
                } else {
                    fp++;
                }

                i++;
            }

            double recall =
                    (double) tp / positives;

            double precision =
                    (double) tp / (tp + fp);

            ap += (recall - previousRecall) * precision;

            previousRecall = recall;
        }

        return ap;
    }

    // ==================================================
    // ROC-AUC USING TRAPEZOIDAL INTEGRATION
    // ==================================================

    private static double rocAuc(
            List<Prediction> sorted) {

        int positives = countPositives(sorted);

        int negatives = sorted.size() - positives;

        if (positives == 0 || negatives == 0) {

            throw new IllegalArgumentException(
                    "ROC-AUC requires both classes.");
        }

        int tp = 0;
        int fp = 0;

        double previousTPR = 0;
        double previousFPR = 0;

        double auc = 0;

        int i = 0;

        while (i < sorted.size()) {

            double score = sorted.get(i).score();

            while (i < sorted.size()
                    && Double.compare(
                            sorted.get(i).score(), score) == 0) {

                if (sorted.get(i).actual() == 1) {
                    tp++;
                } else {
                    fp++;
                }

                i++;
            }

            double tpr =
                    (double) tp / positives;

            double fpr =
                    (double) fp / negatives;

            auc += (fpr - previousFPR)
                    * (tpr + previousTPR) / 2.0;

            previousTPR = tpr;
            previousFPR = fpr;
        }

        return auc;
    }

    // ==================================================
    // CLASSIFICATION METRICS
    // ==================================================

    private static Metrics calculateMetrics(
            int tn,
            int fp,
            int fn,
            int tp) {

        int total = tn + fp + fn + tp;

        double accuracy =
                divide(tn + tp, total);

        double precision =
                divide(tp, tp + fp);

        double recall =
                divide(tp, tp + fn);

        double f1 =
                divide(
                        2.0 * precision * recall,
                        precision + recall
                );

        double f2 =
                divide(
                        5.0 * precision * recall,
                        4.0 * precision + recall
                );

        double fpr =
                divide(fp, fp + tn);

        double shortlistRate =
                divide(tp + fp, total);

        double workloadReduction =
                1.0 - shortlistRate;

        return new Metrics(
                tn, fp, fn, tp,
                accuracy,
                precision,
                recall,
                f1,
                f2,
                fpr,
                shortlistRate,
                workloadReduction
        );
    }

    private static double divide(
            double numerator,
            double denominator) {

        return denominator == 0
                ? 0
                : numerator / denominator;
    }

    // ==================================================
    // EXACT THRESHOLD SWEEP
    // ==================================================

    private static List<ThresholdResult> thresholdSweep(
            List<Prediction> sorted) {

        List<ThresholdResult> results =
                new ArrayList<>();

        int positives = countPositives(sorted);

        int negatives = sorted.size() - positives;

        int tp = 0;
        int fp = 0;

        // Initial point: no customers forwarded

        results.add(new ThresholdResult(
                Math.nextUp(sorted.get(0).score()),
                calculateMetrics(
                        negatives, 0, positives, 0)
        ));

        int i = 0;

        while (i < sorted.size()) {

            double threshold = sorted.get(i).score();

            // Include every customer tied at this score

            while (i < sorted.size()
                    && Double.compare(
                            sorted.get(i).score(),
                            threshold) == 0) {

                if (sorted.get(i).actual() == 1) {
                    tp++;
                } else {
                    fp++;
                }

                i++;
            }

            int fn = positives - tp;

            int tn = negatives - fp;

            Metrics metrics =
                    calculateMetrics(tn, fp, fn, tp);

            results.add(new ThresholdResult(
                    threshold,
                    metrics
            ));
        }

        return results;
    }

    // ==================================================
    // SELECT THRESHOLD AT TARGET RECALL
    // ==================================================

    private static ThresholdResult selectRecallThreshold(
            List<ThresholdResult> results,
            double targetRecall) {

        return results.stream()

                .filter(result ->
                        result.metrics().recall()
                                >= targetRecall)

                .min(Comparator

                        .comparingInt(
                                (ThresholdResult result) ->
                                        result.metrics().tp()
                                                + result.metrics().fp())

                        .thenComparingDouble(
                                result -> result.metrics().fpr())

                        .thenComparing(
                                Comparator.comparingDouble(
                                        ThresholdResult::threshold)
                                        .reversed())
                )

                .orElseThrow();
    }

    // ==================================================
    // TOP-K EVALUATION
    // ==================================================

    private static TopKResult evaluateTopK(
            List<Prediction> sorted,
            int fold,
            double percentage) {

        int total = sorted.size();

        int positives = countPositives(sorted);

        int k = Math.max(
                1,
                (int) Math.round(total * percentage)
        );

        k = Math.min(k, total);

        int captured = 0;

        for (int i = 0; i < k; i++) {

            if (sorted.get(i).actual() == 1) {
                captured++;
            }
        }

        double precision =
                divide(captured, k);

        double recall =
                divide(captured, positives);

        double prevalence =
                divide(positives, total);

        double lift =
                divide(precision, prevalence);

        double reduction =
                1.0 - divide(k, total);

        return new TopKResult(
                fold,
                percentage,
                total,
                k,
                positives,
                captured,
                precision,
                recall,
                lift,
                reduction
        );
    }

    // ==================================================
    // STATISTICAL FUNCTIONS
    // ==================================================

    private static double mean(double[] values) {

        return Arrays.stream(values)
                .average()
                .orElse(0);
    }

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

        return Math.sqrt(
                sum / (values.length - 1));
    }

    // ==================================================
    // PRINT THRESHOLD RESULTS
    // ==================================================

    private static void printThreshold(
            String name,
            ThresholdResult result) {

        Metrics m = result.metrics();

        System.out.println(
                "\n----------------------------------------");

        System.out.println(name);

        System.out.printf(
                "Threshold: %.10f%n",
                result.threshold());

        System.out.printf(
                "Accuracy: %.4f%n", m.accuracy());

        System.out.printf(
                "Precision: %.4f%n", m.precision());

        System.out.printf(
                "Recall: %.4f%n", m.recall());

        System.out.printf(
                "F1: %.4f%n", m.f1());

        System.out.printf(
                "F2: %.4f%n", m.f2());

        System.out.printf(
                "False positive rate: %.4f%n", m.fpr());

        System.out.printf(
                "Shortlist rate: %.2f%%%n",
                m.shortlistRate() * 100);

        System.out.printf(
                "Workload reduction: %.2f%%%n",
                m.workloadReduction() * 100);

        System.out.println(
                "Forwarded to LSTM: " + (m.tp() + m.fp()));

        System.out.println(
                "Fraud captured: " + m.tp());

        System.out.println(
                "Fraud missed: " + m.fn());

        System.out.println("\nConfusion matrix:");

        System.out.printf(
                "TN = %d | FP = %d%n",
                m.tn(), m.fp());

        System.out.printf(
                "FN = %d | TP = %d%n",
                m.fn(), m.tp());
    }

    // ==================================================
    // PRINT TOP-K SUMMARY
    // ==================================================

    private static void printTopKSummary(
            List<TopKResult> results) {

        System.out.println(
                "\n========================================");

        System.out.println(" TOP-K SUMMARY");

        System.out.println(
                "========================================");

        for (double percentage : TOP_PERCENTAGES) {

            List<TopKResult> group = results.stream()
                    .filter(r ->
                            r.percentage() == percentage)
                    .toList();

            double[] precision = group.stream()
                    .mapToDouble(TopKResult::precision)
                    .toArray();

            double[] recall = group.stream()
                    .mapToDouble(TopKResult::recall)
                    .toArray();

            double[] lift = group.stream()
                    .mapToDouble(TopKResult::lift)
                    .toArray();

            System.out.printf(
                    "%nTop %.0f%%%n", percentage * 100);

            System.out.printf(
                    "Precision: %.4f +/- %.4f%n",
                    mean(precision),
                    standardDeviation(precision));

            System.out.printf(
                    "Recall: %.4f +/- %.4f%n",
                    mean(recall),
                    standardDeviation(recall));

            System.out.printf(
                    "Lift: %.4f +/- %.4f%n",
                    mean(lift),
                    standardDeviation(lift));
        }
    }

    // ==================================================
    // CSV UTILITIES
    // ==================================================

    private static String escapeCsv(String value) {

        return "\"" + value.replace("\"", "\"\"") + "\"";
    }

    private static String thresholdHeader() {

        return "threshold,tn,fp,fn,tp,"
                + "accuracy,precision,recall,f1,f2,fpr,"
                + "shortlist_rate,workload_reduction";
    }

    private static String thresholdRow(
            ThresholdResult result) {

        Metrics m = result.metrics();

        return String.format(
                Locale.US,

                "%s,%d,%d,%d,%d,"
                        + "%.8f,%.8f,%.8f,%.8f,%.8f,"
                        + "%.8f,%.8f,%.8f",

                Double.toString(result.threshold()),
                m.tn(),
                m.fp(),
                m.fn(),
                m.tp(),
                m.accuracy(),
                m.precision(),
                m.recall(),
                m.f1(),
                m.f2(),
                m.fpr(),
                m.shortlistRate(),
                m.workloadReduction()
        );
    }

    // ==================================================
    // EXPORT OUT-OF-FOLD PREDICTIONS
    // ==================================================

    private static void writePredictions(
            Path outputDir,
            List<Prediction> predictions)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "oof_predictions.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "consumer_id,fold,actual_label,theft_score");

            writer.newLine();

            for (Prediction prediction : predictions) {

                writer.write(
                        escapeCsv(prediction.consumerId())
                                + "," + prediction.fold()
                                + "," + prediction.actual()
                                + "," + prediction.score()
                );

                writer.newLine();
            }
        }
    }

    // ==================================================
    // EXPORT THRESHOLD SWEEP
    // ==================================================

    private static void writeThresholdSweep(
            Path outputDir,
            List<ThresholdResult> results)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "threshold_sweep.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(thresholdHeader());

            writer.newLine();

            for (ThresholdResult result : results) {

                writer.write(thresholdRow(result));

                writer.newLine();
            }
        }
    }

    // ==================================================
    // EXPORT SELECTED THRESHOLD CANDIDATES
    // ==================================================

    private static void writeThresholdCandidates(
            Path outputDir,
            Map<String, ThresholdResult> candidates)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "threshold_candidates.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "criterion," + thresholdHeader());

            writer.newLine();

            for (Map.Entry<String, ThresholdResult> entry
                    : candidates.entrySet()) {

                writer.write(
                        entry.getKey()
                                + ","
                                + thresholdRow(entry.getValue()));

                writer.newLine();
            }
        }
    }

    // ==================================================
    // EXPORT TOP-K PER FOLD
    // ==================================================

    private static void writeTopKResults(
            Path outputDir,
            List<TopKResult> results)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "topk_per_fold.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "fold,percentage,total,k,positives,"
                            + "captured,missed,precision,"
                            + "recall,lift,workload_reduction");

            writer.newLine();

            for (TopKResult r : results) {

                writer.write(String.format(
                        Locale.US,

                        "%d,%.4f,%d,%d,%d,%d,%d,"
                                + "%.8f,%.8f,%.8f,%.8f",

                        r.fold(),
                        r.percentage(),
                        r.total(),
                        r.k(),
                        r.positives(),
                        r.captured(),
                        r.positives() - r.captured(),
                        r.precision(),
                        r.recall(),
                        r.lift(),
                        r.workloadReduction()
                ));

                writer.newLine();
            }
        }
    }

    // ==================================================
    // EXPORT TOP-K SUMMARY
    // ==================================================

    private static void writeTopKSummary(
            Path outputDir,
            List<TopKResult> results)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "topk_summary.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "percentage,mean_precision,sd_precision,"
                            + "mean_recall,sd_recall,"
                            + "mean_lift,sd_lift,"
                            + "mean_workload_reduction");

            writer.newLine();

            for (double percentage : TOP_PERCENTAGES) {

                List<TopKResult> group = results.stream()
                        .filter(r ->
                                r.percentage() == percentage)
                        .toList();

                double[] precision = group.stream()
                        .mapToDouble(TopKResult::precision)
                        .toArray();

                double[] recall = group.stream()
                        .mapToDouble(TopKResult::recall)
                        .toArray();

                double[] lift = group.stream()
                        .mapToDouble(TopKResult::lift)
                        .toArray();

                double[] reduction = group.stream()
                        .mapToDouble(
                                TopKResult::workloadReduction)
                        .toArray();

                writer.write(String.format(
                        Locale.US,

                        "%.4f,%.8f,%.8f,%.8f,"
                                + "%.8f,%.8f,%.8f,%.8f",

                        percentage,
                        mean(precision),
                        standardDeviation(precision),
                        mean(recall),
                        standardDeviation(recall),
                        mean(lift),
                        standardDeviation(lift),
                        mean(reduction)
                ));

                writer.newLine();
            }
        }
    }

    // ==================================================
    // EXPORT FOLD SUMMARY
    // ==================================================

    private static void writeFoldSummary(
            Path outputDir,
            List<FoldResult> results)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "fold_summary.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "fold,average_precision,roc_auc,"
                            + "training_seconds,inference_seconds");

            writer.newLine();

            for (FoldResult r : results) {

                writer.write(String.format(
                        Locale.US,

                        "%d,%.8f,%.8f,%.8f,%.8f",

                        r.fold(),
                        r.ap(),
                        r.rocAuc(),
                        r.trainingSeconds(),
                        r.inferenceSeconds()
                ));

                writer.newLine();
            }
        }
    }
}
