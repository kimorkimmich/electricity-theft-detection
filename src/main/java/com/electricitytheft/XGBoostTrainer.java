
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
import java.util.List;
import java.util.Locale;
import java.util.Map;

import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;

public class XGBoostTrainer {

    private static final int NUM_FOLDS = 5;
    private static final int BOOSTING_ROUNDS = 150;

    private static final double[] RECALL_TARGETS = {
            0.90, 0.95, 0.98
    };

    private static final double[] TOP_PERCENTAGES = {
            0.10, 0.15, 0.20, 0.25, 0.30
    };

    private static final int NUM_FEATURES =
            XGBoostDataLoader.FEATURE_NAMES.length;


    // ==========================================
    // RECORDS
    // ==========================================

    private record ValidationPrediction(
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
            int totalCustomers,
            int totalFraud,
            int k,
            int captured,
            int missed,
            double precision,
            double recall,
            double lift,
            double workloadReduction
    ) {}


    // ==========================================
    // MAIN METHOD
    // ==========================================

    private static Map<String, Object> buildParameters(double scalePosWeight) {
        Map<String, Object> params =
                new HashMap<>();

        params.put("objective", "binary:logistic");
        params.put("booster", "gbtree");
        params.put("tree_method", "hist");

        params.put("max_depth", 5);
        params.put("eta", 0.05);
        params.put("min_child_weight", 1);

        params.put("subsample", 0.8);
        params.put("colsample_bytree", 0.8);

        params.put("gamma", 0.0);
        params.put("lambda", 1.0);
        params.put("alpha", 0.0);

        params.put(
                "scale_pos_weight",
                scalePosWeight
        );

        params.put("eval_metric", "aucpr");

        params.put("seed", 42);
        params.put("verbosity", 0);

        return params;
    }

    public static void main(String[] args) throws Exception {

        System.out.println("======================================");
        System.out.println("XGBOOST ELECTRICITY THEFT DETECTION");
        System.out.println("======================================");

        System.out.println("Features: " + NUM_FEATURES);
        System.out.println("Cross-validation folds: " + NUM_FOLDS);
        System.out.println("Boosting rounds: " + BOOSTING_ROUNDS);
        System.out.println("Threshold selection: DATA DRIVEN");

        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        ExperimentRun.execute(access, ExperimentRun.Type.BASELINE, plan(access),
                run -> perform(access, run));
    }

    static ExperimentPlan plan(DevelopmentDataAccess access) {
        return ExperimentPlan.training("Pooled distinct-score sweep, max F1/F2 and recall constraints;"
                + " per-fold round K by descending score",
                Map.of("recallTargets", RECALL_TARGETS, "topFractions", TOP_PERCENTAGES,
                        "weightMultiplier", 1.0),
                ExperimentPlan.folds(ExperimentPlan.classRatios(access), 1, BOOSTING_ROUNDS,
                        XGBoostTrainer::buildParameters));
    }

    private static void perform(DevelopmentDataAccess access, ExperimentRun run) throws Exception {
        Path outputDir = run.artifacts();
        List<XGBoostDataLoader.Consumer> development =
                XGBoostDataLoader.loadDevelopment(access);
        System.out.println("Development consumers: " + development.size());

        List<ValidationPrediction> allPredictions =
                new ArrayList<>();

        List<TopKResult> allTopKResults =
                new ArrayList<>();

        List<Double> averagePrecisions =
                new ArrayList<>();

        List<Double> trainingTimes =
                new ArrayList<>();

        List<Double> inferenceTimes =
                new ArrayList<>();


        // ==========================================
        // FIVE-FOLD CROSS-VALIDATION
        // ==========================================

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            System.out.println("\n======================================");
            System.out.println(
                    "FOLD " + (fold + 1) + "/" + NUM_FOLDS
            );
            System.out.println("======================================");

            List<XGBoostDataLoader.Consumer> training =
                    new ArrayList<>();

            List<XGBoostDataLoader.Consumer> validation =
                    new ArrayList<>();

            for (XGBoostDataLoader.Consumer c : development) {

                if (c.fold == fold) {

                    validation.add(c);

                } else {

                    training.add(c);
                }
            }

            if (training.isEmpty() || validation.isEmpty()) {

                throw new IllegalStateException(
                        "Empty training or validation fold: " + fold
                );
            }


            // ==========================================
            // FOLD-SPECIFIC CLASS WEIGHT
            // ==========================================

            int positiveCount = 0;
            int negativeCount = 0;

            for (XGBoostDataLoader.Consumer c : training) {

                if (c.label == 1) {

                    positiveCount++;

                } else {

                    negativeCount++;
                }
            }

            if (positiveCount == 0 || negativeCount == 0) {

                throw new IllegalStateException(
                        "Both classes are required in training."
                );
            }

            double scalePosWeight =
                    (double) negativeCount / positiveCount;

            System.out.println(
                    "Training samples: " + training.size()
            );

            System.out.println(
                    "Validation samples: " + validation.size()
            );

            System.out.println(
                    "Training fraud cases: " + positiveCount
            );

            System.out.println(
                    "Training genuine cases: " + negativeCount
            );

            System.out.printf(
                    Locale.ROOT,
                    "scale_pos_weight: %.4f%n",
                    scalePosWeight
            );

            DMatrix trainMatrix = null;
            DMatrix validationMatrix = null;
            Booster model = null;

            try {

                trainMatrix = createMatrix(training);

                validationMatrix = createMatrix(validation);


                // ==========================================
                // XGBOOST HYPERPARAMETERS
                // ==========================================

                Map<String, Object> params = buildParameters(scalePosWeight);

                Map<String, DMatrix> watches =
                        new HashMap<>();


                // ==========================================
                // TRAIN MODEL
                // ==========================================

                run.checkFit(1, fold, BOOSTING_ROUNDS, params);
                long trainStart = System.nanoTime();

                model = XGBoost.train(
                        trainMatrix,
                        params,
                        BOOSTING_ROUNDS,
                        watches,
                        null,
                        null
                );

                double trainSeconds =
                        (System.nanoTime() - trainStart) / 1e9;

                trainingTimes.add(trainSeconds);


                // ==========================================
                // VALIDATION PREDICTIONS
                // ==========================================

                long inferenceStart = System.nanoTime();

                float[][] predictions =
                        model.predict(validationMatrix);

                double inferenceSeconds =
                        (System.nanoTime() - inferenceStart) / 1e9;

                inferenceTimes.add(inferenceSeconds);

                double[] scores =
                        new double[validation.size()];

                int[] labels =
                        new int[validation.size()];

                int validationFraud = 0;

                for (int i = 0; i < validation.size(); i++) {

                    scores[i] = predictions[i][0];

                    labels[i] = validation.get(i).label;

                    if (!Double.isFinite(scores[i])) {
                        throw new IllegalStateException(
                                "Non-finite prediction score."
                        );
                    }

                    if (labels[i] == 1) {
                        validationFraud++;
                    }

                    allPredictions.add(
                            new ValidationPrediction(
                                    validation.get(i).consumerId,
                                    fold,
                                    labels[i],
                                    scores[i]
                            )
                    );
                }

                if (validationFraud == 0 ||
                        validationFraud == validation.size()) {

                    throw new IllegalStateException(
                            "Both classes are required in validation."
                    );
                }

                System.out.println(
                        "Validation fraud cases: " + validationFraud
                );


                // ==========================================
                // AVERAGE PRECISION
                // ==========================================

                double ap =
                        averagePrecision(scores, labels);

                averagePrecisions.add(ap);

                System.out.printf(
                        Locale.ROOT,
                        "%nAverage Precision: %.6f%n",
                        ap
                );


                // ==========================================
                // TOP-K EVALUATION
                // ==========================================

                System.out.println("\nTOP-K EVALUATION");

                System.out.printf(
                        "%-10s %-8s %-10s %-10s %-10s %-10s%n",
                        "Top %",
                        "K",
                        "Precision",
                        "Recall",
                        "Lift",
                        "Reduction"
                );

                for (double percentage : TOP_PERCENTAGES) {

                    TopKResult result =
                            evaluateTopK(
                                    fold,
                                    scores,
                                    labels,
                                    percentage
                            );

                    allTopKResults.add(result);

                    System.out.printf(
                            Locale.ROOT,
                            "%-10.0f %-8d %-10.4f %-10.4f "
                                    + "%-10.4f %-9.2f%%%n",

                            percentage * 100,
                            result.k(),
                            result.precision(),
                            result.recall(),
                            result.lift(),
                            result.workloadReduction() * 100
                    );
                }


                // ==========================================
                // EXECUTION TIME
                // ==========================================

                System.out.printf(
                        Locale.ROOT,
                        "%nTraining time: %.3f seconds%n",
                        trainSeconds
                );

                System.out.printf(
                        Locale.ROOT,
                        "Inference time: %.3f seconds%n",
                        inferenceSeconds
                );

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


        // ==========================================
        // POOLED OUT-OF-FOLD PREDICTIONS
        // ==========================================

        double[] allScores =
                new double[allPredictions.size()];

        int[] allLabels =
                new int[allPredictions.size()];

        for (int i = 0; i < allPredictions.size(); i++) {

            ValidationPrediction p =
                    allPredictions.get(i);

            allScores[i] = p.score();

            allLabels[i] = p.actual();
        }

        if (allPredictions.size() != development.size()) {

            throw new IllegalStateException(
                    "OOF prediction count does not match "
                            + "development dataset size."
            );
        }


        // ==========================================
        // CROSS-VALIDATION SUMMARY
        // ==========================================

        System.out.println("\n======================================");
        System.out.println("CROSS-VALIDATION SUMMARY");
        System.out.println("======================================");

        System.out.printf(
                Locale.ROOT,
                "Mean Average Precision: %.6f%n",
                mean(averagePrecisions)
        );

        System.out.printf(
                Locale.ROOT,
                "AP Standard Deviation: %.6f%n",
                standardDeviation(averagePrecisions)
        );

        System.out.printf(
                Locale.ROOT,
                "Pooled OOF Average Precision: %.6f%n",
                averagePrecision(allScores, allLabels)
        );

        System.out.printf(
                Locale.ROOT,
                "Mean training time: %.3f seconds%n",
                mean(trainingTimes)
        );

        System.out.printf(
                Locale.ROOT,
                "Mean inference time: %.3f seconds%n",
                mean(inferenceTimes)
        );


        // ==========================================
        // AUTOMATIC THRESHOLD OPTIMIZATION
        // ==========================================

        List<ThresholdResult> sweep =
                thresholdSweep(allScores, allLabels);

        System.out.println("\n======================================");
        System.out.println("THRESHOLD OPTIMIZATION");
        System.out.println("======================================");

        System.out.println(
                "Thresholds evaluated: " + sweep.size()
        );

        ThresholdResult bestF1 =
                selectBestF1(sweep);

        ThresholdResult bestF2 =
                selectBestF2(sweep);

        List<ThresholdResult> candidates =
                new ArrayList<>();

        List<String> candidateNames =
                new ArrayList<>();


        // Maximum F1

        candidates.add(bestF1);
        candidateNames.add("Maximum_F1");

        System.out.println("\nMAXIMUM F1 THRESHOLD");

        printThresholdResult(bestF1);


        // Maximum F2

        candidates.add(bestF2);
        candidateNames.add("Maximum_F2");

        System.out.println("\nMAXIMUM F2 THRESHOLD");

        printThresholdResult(bestF2);


        // Recall-constrained thresholds

        for (double target : RECALL_TARGETS) {

            ThresholdResult result =
                    selectThreshold(sweep, target);

            System.out.printf(
                    Locale.ROOT,
                    "%nMINIMUM FPR WITH RECALL >= %.0f%%%n",
                    target * 100
            );

            if (result == null) {

                System.out.println(
                        "No qualifying threshold found."
                );

                continue;
            }

            candidates.add(result);

            candidateNames.add(
                    "Recall_" + Math.round(target * 100)
            );

            printThresholdResult(result);
        }


        // ==========================================
        // TOP-K SUMMARY
        // ==========================================

        printTopKSummary(allTopKResults);


        // ==========================================
        // SAVE RESULTS
        // ==========================================

        saveThresholdSweep(outputDir, sweep);

        saveThresholdCandidates(
            outputDir,
                candidates,
                candidateNames
        );

        saveOOFPredictions(outputDir, allPredictions);

        saveTopKResults(outputDir, allTopKResults);

        saveTopKSummary(outputDir, allTopKResults);

        saveFoldSummary(
            outputDir,
                averagePrecisions,
                trainingTimes,
                inferenceTimes
        );


        // ==========================================
        // FINAL SUMMARY
        // ==========================================

        System.out.println("\n======================================");
        System.out.println("FINAL SUMMARY");
        System.out.println("======================================");

        System.out.println(
                "No fixed classification threshold was used."
        );

        System.out.println(
                "Threshold candidates were selected "
                        + "using development OOF predictions."
        );

        System.out.println(
                "Compare recall, precision, FPR and workload "
                        + "before selecting the final threshold."
        );

        System.out.println(
                "Results saved to: "
                        + outputDir.toAbsolutePath()
        );
    }


    // ==========================================
    // CREATE DMATRIX
    // ==========================================

    private static DMatrix createMatrix(
            List<XGBoostDataLoader.Consumer> consumers
    ) throws Exception {

        int rows = consumers.size();

        float[] data =
                new float[rows * NUM_FEATURES];

        float[] labels =
                new float[rows];

        for (int i = 0; i < rows; i++) {

            XGBoostDataLoader.Consumer c =
                    consumers.get(i);

            if (c.features.length != NUM_FEATURES) {

                throw new IllegalArgumentException(
                        "Incorrect feature count for consumer " + i
                );
            }

            System.arraycopy(
                    c.features,
                    0,
                    data,
                    i * NUM_FEATURES,
                    NUM_FEATURES
            );

            labels[i] = c.label;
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


    // ==========================================
    // CALCULATE CLASSIFICATION METRICS
    // ==========================================

    private static Metrics calculateMetrics(
            int tn,
            int fp,
            int fn,
            int tp
    ) {

        int total = tn + fp + fn + tp;

        double accuracy =
                divide(tp + tn, total);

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
                tn,
                fp,
                fn,
                tp,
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


    // ==========================================
    // EVALUATE A SPECIFIC THRESHOLD
    // ==========================================

    private static Metrics evaluate(
            double[] scores,
            int[] labels,
            double threshold
    ) {

        int tn = 0;
        int fp = 0;
        int fn = 0;
        int tp = 0;

        for (int i = 0; i < scores.length; i++) {

            boolean predicted =
                    scores[i] >= threshold;

            if (predicted && labels[i] == 1) {

                tp++;

            } else if (predicted) {

                fp++;

            } else if (labels[i] == 1) {

                fn++;

            } else {

                tn++;
            }
        }

        return calculateMetrics(tn, fp, fn, tp);
    }


    // ==========================================
    // SORT SCORES IN DESCENDING ORDER
    // ==========================================

    private static Integer[] rankScores(
            double[] scores
    ) {

        Integer[] order =
                new Integer[scores.length];

        for (int i = 0; i < scores.length; i++) {

            order[i] = i;
        }

        Arrays.sort(
                order,
                Comparator.comparingDouble(
                        (Integer i) -> scores[i]
                )
                .reversed()
                .thenComparingInt(i -> i)
        );

        return order;
    }


    // ==========================================
    // EFFICIENT THRESHOLD SWEEP
    // ==========================================

    private static List<ThresholdResult> thresholdSweep(
            double[] scores,
            int[] labels
    ) {

        Integer[] order =
                rankScores(scores);

        int positives = 0;

        for (int label : labels) {

            if (label == 1) {
                positives++;
            }
        }

        int tp = 0;
        int fp = 0;

        int fn = positives;
        int tn = labels.length - positives;

        List<ThresholdResult> results =
                new ArrayList<>();

        // Initial operating point:
        // no customer is shortlisted.

        results.add(
                new ThresholdResult(
                        Math.nextUp(scores[order[0]]),
                        calculateMetrics(tn, fp, fn, tp)
                )
        );

        int i = 0;

        while (i < order.length) {

            double threshold =
                    scores[order[i]];

            // Process identical scores together.

            while (i < order.length &&
                    Double.compare(
                            scores[order[i]],
                            threshold
                    ) == 0) {

                int index = order[i];

                if (labels[index] == 1) {

                    tp++;
                    fn--;

                } else {

                    fp++;
                    tn--;
                }

                i++;
            }

            Metrics metrics =
                    calculateMetrics(tn, fp, fn, tp);

            results.add(
                    new ThresholdResult(
                            threshold,
                            metrics
                    )
            );
        }

        return results;
    }


    // ==========================================
    // SELECT RECALL-CONSTRAINED THRESHOLD
    // ==========================================

    private static ThresholdResult selectThreshold(
            List<ThresholdResult> results,
            double minimumRecall
    ) {

        ThresholdResult best = null;

        for (ThresholdResult candidate : results) {

            Metrics m =
                    candidate.metrics();

            if (m.recall() < minimumRecall) {

                continue;
            }

            if (best == null) {

                best = candidate;

                continue;
            }

            Metrics currentBest =
                    best.metrics();

            // Primary objective: minimize FPR.
            // Tie-breaker: maximize recall.

            if (m.fpr() < currentBest.fpr() ||

                    (m.fpr() == currentBest.fpr() &&
                     m.recall() > currentBest.recall())) {

                best = candidate;
            }
        }

        return best;
    }


    // ==========================================
    // MAXIMUM F1 THRESHOLD
    // ==========================================

    private static ThresholdResult selectBestF1(
            List<ThresholdResult> results
    ) {

        return results.stream()

                .max(
                        Comparator.comparingDouble(
                                (ThresholdResult r) ->
                                        r.metrics().f1()
                        )
                        .thenComparingDouble(
                                r -> r.metrics().recall()
                        )
                )

                .orElseThrow();
    }


    // ==========================================
    // MAXIMUM F2 THRESHOLD
    // ==========================================

    private static ThresholdResult selectBestF2(
            List<ThresholdResult> results
    ) {

        return results.stream()

                .max(
                        Comparator.comparingDouble(
                                (ThresholdResult r) ->
                                        r.metrics().f2()
                        )
                        .thenComparingDouble(
                                r -> r.metrics().recall()
                        )
                )

                .orElseThrow();
    }


    // ==========================================
    // TOP-K EVALUATION
    // ==========================================

    private static TopKResult evaluateTopK(
            int fold,
            double[] scores,
            int[] labels,
            double percentage
    ) {

        Integer[] order =
                rankScores(scores);

        int totalCustomers =
                scores.length;

        int totalFraud = 0;

        for (int label : labels) {

            if (label == 1) {

                totalFraud++;
            }
        }

        int k = Math.max(
                1,
                (int) Math.round(
                        totalCustomers * percentage
                )
        );

        k = Math.min(k, totalCustomers);

        int captured = 0;

        for (int i = 0; i < k; i++) {

            int index = order[i];

            if (labels[index] == 1) {

                captured++;
            }
        }

        int missed =
                totalFraud - captured;

        double precision =
                divide(captured, k);

        double recall =
                divide(captured, totalFraud);

        double prevalence =
                divide(totalFraud, totalCustomers);

        double lift =
                divide(precision, prevalence);

        double workloadReduction =
                1.0 - divide(k, totalCustomers);

        return new TopKResult(
                fold,
                percentage,
                totalCustomers,
                totalFraud,
                k,
                captured,
                missed,
                precision,
                recall,
                lift,
                workloadReduction
        );
    }


    // ==========================================
    // TIE-AWARE AVERAGE PRECISION
    // ==========================================

    private static double averagePrecision(
            double[] scores,
            int[] labels
    ) {

        Integer[] order =
                rankScores(scores);

        int positives = 0;

        for (int label : labels) {

            if (label == 1) {

                positives++;
            }
        }

        if (positives == 0) {

            return 0.0;
        }

        int tp = 0;
        int fp = 0;

        double previousRecall = 0.0;

        double ap = 0.0;

        int i = 0;

        while (i < order.length) {

            double threshold =
                    scores[order[i]];

            while (i < order.length &&
                    Double.compare(
                            scores[order[i]],
                            threshold
                    ) == 0) {

                int index = order[i];

                if (labels[index] == 1) {

                    tp++;

                } else {

                    fp++;
                }

                i++;
            }

            double precision =
                    divide(tp, tp + fp);

            double recall =
                    divide(tp, positives);

            ap +=
                    (recall - previousRecall)
                            * precision;

            previousRecall = recall;
        }

        return ap;
    }


    // ==========================================
    // PRINT THRESHOLD RESULTS
    // ==========================================

    private static void printThresholdResult(
            ThresholdResult result
    ) {

        Metrics m =
                result.metrics();

        System.out.printf(
                Locale.ROOT,
                "Threshold: %.10f%n",
                result.threshold()
        );

        System.out.printf(
                Locale.ROOT,
                "Accuracy: %.4f%n",
                m.accuracy()
        );

        System.out.printf(
                Locale.ROOT,
                "Precision: %.4f%n",
                m.precision()
        );

        System.out.printf(
                Locale.ROOT,
                "Recall: %.4f%n",
                m.recall()
        );

        System.out.printf(
                Locale.ROOT,
                "F1-score: %.4f%n",
                m.f1()
        );

        System.out.printf(
                Locale.ROOT,
                "F2-score: %.4f%n",
                m.f2()
        );

        System.out.printf(
                Locale.ROOT,
                "False Positive Rate: %.4f%n",
                m.fpr()
        );

        System.out.printf(
                Locale.ROOT,
                "Shortlist rate: %.2f%%%n",
                m.shortlistRate() * 100
        );

        System.out.printf(
                Locale.ROOT,
                "LSTM workload reduction: %.2f%%%n",
                m.workloadReduction() * 100
        );

        System.out.println(
                "Customers shortlisted: "
                        + (m.tp() + m.fp())
        );

        System.out.println(
                "Theft cases captured: " + m.tp()
        );

        System.out.println(
                "Theft cases missed: " + m.fn()
        );

        System.out.println("Confusion matrix:");

        System.out.println(
                "TN = " + m.tn()
                        + " | FP = " + m.fp()
        );

        System.out.println(
                "FN = " + m.fn()
                        + " | TP = " + m.tp()
        );
    }


    // ==========================================
    // PRINT TOP-K SUMMARY
    // ==========================================

    private static void printTopKSummary(
            List<TopKResult> results
    ) {

        System.out.println("\n======================================");
        System.out.println("MEAN TOP-K PERFORMANCE");
        System.out.println("======================================");

        for (double percentage : TOP_PERCENTAGES) {

            List<TopKResult> group =
                    results.stream()

                            .filter(
                                    r -> Double.compare(
                                            r.percentage(),
                                            percentage
                                    ) == 0
                            )

                            .toList();

            List<Double> precisions =
                    group.stream()
                            .map(TopKResult::precision)
                            .toList();

            List<Double> recalls =
                    group.stream()
                            .map(TopKResult::recall)
                            .toList();

            List<Double> lifts =
                    group.stream()
                            .map(TopKResult::lift)
                            .toList();

            List<Double> reductions =
                    group.stream()
                            .map(TopKResult::workloadReduction)
                            .toList();

            System.out.printf(
                    Locale.ROOT,
                    "%nTOP %.0f%%%n",
                    percentage * 100
            );

            System.out.printf(
                    Locale.ROOT,
                    "Precision@K: %.4f +/- %.4f%n",
                    mean(precisions),
                    standardDeviation(precisions)
            );

            System.out.printf(
                    Locale.ROOT,
                    "Recall@K: %.4f +/- %.4f%n",
                    mean(recalls),
                    standardDeviation(recalls)
            );

            System.out.printf(
                    Locale.ROOT,
                    "Lift@K: %.4f +/- %.4f%n",
                    mean(lifts),
                    standardDeviation(lifts)
            );

            System.out.printf(
                    Locale.ROOT,
                    "Workload reduction: %.2f%%%n",
                    mean(reductions) * 100
            );
        }
    }


    // ==========================================
    // SAVE COMPLETE THRESHOLD SWEEP
    // ==========================================

    private static void saveThresholdSweep(
            Path outputDir,
            List<ThresholdResult> results
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "threshold_sweep.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "threshold,tn,fp,fn,tp,"
                            + "accuracy,precision,recall,"
                            + "f1,f2,fpr,shortlist_rate,"
                            + "workload_reduction\n"
            );

            for (ThresholdResult result : results) {

                Metrics m =
                        result.metrics();

                writer.write(
                        String.format(
                                Locale.ROOT,

                                "%.17g,%d,%d,%d,%d,"
                                        + "%.8f,%.8f,%.8f,"
                                        + "%.8f,%.8f,%.8f,"
                                        + "%.8f,%.8f%n",

                                result.threshold(),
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
                        )
                );
            }
        }
    }


    // ==========================================
    // SAVE OPTIMIZED THRESHOLD CANDIDATES
    // ==========================================

    private static void saveThresholdCandidates(
            Path outputDir,
            List<ThresholdResult> candidates,
            List<String> names
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "threshold_candidates.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "method,threshold,accuracy,precision,"
                            + "recall,f1,f2,fpr,shortlist_rate,"
                            + "workload_reduction,"
                            + "tn,fp,fn,tp\n"
            );

            for (int i = 0; i < candidates.size(); i++) {

                ThresholdResult result =
                        candidates.get(i);

                Metrics m =
                        result.metrics();

                writer.write(
                        String.format(
                                Locale.ROOT,

                                "%s,%.17g,%.8f,%.8f,"
                                        + "%.8f,%.8f,%.8f,"
                                        + "%.8f,%.8f,%.8f,"
                                        + "%d,%d,%d,%d%n",

                                names.get(i),
                                result.threshold(),
                                m.accuracy(),
                                m.precision(),
                                m.recall(),
                                m.f1(),
                                m.f2(),
                                m.fpr(),
                                m.shortlistRate(),
                                m.workloadReduction(),
                                m.tn(),
                                m.fp(),
                                m.fn(),
                                m.tp()
                        )
                );
            }
        }
    }


    // ==========================================
    // SAVE OUT-OF-FOLD PREDICTIONS
    // ==========================================

    private static void saveOOFPredictions(
            Path outputDir,
            List<ValidationPrediction> predictions
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "oof_predictions.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "consumer_id,fold,actual_label,theft_score\n"
            );

            for (ValidationPrediction p : predictions) {

                writer.write(
                        String.format(
                                Locale.ROOT,
                                "\"%s\",%d,%d,%.17g%n",
                                p.consumerId().replace("\"", "\"\""),

                                p.fold(),
                                p.actual(),
                                p.score()
                        )
                );
            }
        }
    }


    // ==========================================
    // SAVE TOP-K RESULTS PER FOLD
    // ==========================================

    private static void saveTopKResults(
            Path outputDir,
            List<TopKResult> results
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "topk_per_fold.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "fold,top_percentage,total_customers,"
                            + "total_fraud,k,captured,missed,"
                            + "precision_at_k,recall_at_k,"
                            + "lift_at_k,workload_reduction\n"
            );

            for (TopKResult r : results) {

                writer.write(
                        String.format(
                                Locale.ROOT,

                                "%d,%.2f,%d,%d,%d,%d,%d,"
                                        + "%.8f,%.8f,%.8f,%.8f%n",

                                r.fold(),
                                r.percentage() * 100,
                                r.totalCustomers(),
                                r.totalFraud(),
                                r.k(),
                                r.captured(),
                                r.missed(),
                                r.precision(),
                                r.recall(),
                                r.lift(),
                                r.workloadReduction()
                        )
                );
            }
        }
    }


    // ==========================================
    // SAVE TOP-K CROSS-VALIDATION SUMMARY
    // ==========================================

    private static void saveTopKSummary(
            Path outputDir,
            List<TopKResult> results
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "topk_summary.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "top_percentage,"
                            + "mean_precision,std_precision,"
                            + "mean_recall,std_recall,"
                            + "mean_lift,std_lift,"
                            + "mean_workload_reduction,"
                            + "std_workload_reduction\n"
            );

            for (double percentage : TOP_PERCENTAGES) {

                List<TopKResult> group =
                        results.stream()

                                .filter(
                                        r -> Double.compare(
                                                r.percentage(),
                                                percentage
                                        ) == 0
                                )

                                .toList();

                List<Double> precisions =
                        group.stream()
                                .map(TopKResult::precision)
                                .toList();

                List<Double> recalls =
                        group.stream()
                                .map(TopKResult::recall)
                                .toList();

                List<Double> lifts =
                        group.stream()
                                .map(TopKResult::lift)
                                .toList();

                List<Double> reductions =
                        group.stream()
                                .map(TopKResult::workloadReduction)
                                .toList();

                writer.write(
                        String.format(
                                Locale.ROOT,

                                "%.2f,%.8f,%.8f,%.8f,%.8f,"
                                        + "%.8f,%.8f,%.8f,%.8f%n",

                                percentage * 100,

                                mean(precisions),
                                standardDeviation(precisions),

                                mean(recalls),
                                standardDeviation(recalls),

                                mean(lifts),
                                standardDeviation(lifts),

                                mean(reductions),
                                standardDeviation(reductions)
                        )
                );
            }
        }
    }


    // ==========================================
    // SAVE FOLD SUMMARY
    // ==========================================

    private static void saveFoldSummary(
            Path outputDir,
            List<Double> averagePrecisions,
            List<Double> trainingTimes,
            List<Double> inferenceTimes
    ) throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "fold_summary.csv"
                             ),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW
                     )) {

            writer.write(
                    "fold,average_precision,"
                            + "training_seconds,inference_seconds\n"
            );

            for (int i = 0; i < averagePrecisions.size(); i++) {

                writer.write(
                        String.format(
                                Locale.ROOT,
                                "%d,%.8f,%.8f,%.8f%n",

                                i,
                                averagePrecisions.get(i),
                                trainingTimes.get(i),
                                inferenceTimes.get(i)
                        )
                );
            }
        }
    }


    // ==========================================
    // SAFE DIVISION
    // ==========================================

    private static double divide(
            double numerator,
            double denominator
    ) {

        return denominator == 0.0

                ? 0.0

                : numerator / denominator;
    }


    // ==========================================
    // MEAN
    // ==========================================

    private static double mean(
            List<Double> values
    ) {

        return values.stream()

                .mapToDouble(Double::doubleValue)

                .average()

                .orElse(0.0);
    }


    // ==========================================
    // SAMPLE STANDARD DEVIATION
    // ==========================================

    private static double standardDeviation(
            List<Double> values
    ) {

        if (values.size() <= 1) {

            return 0.0;
        }

        double average =
                mean(values);

        double sum = 0.0;

        for (double value : values) {

            double difference =
                    value - average;

            sum += difference * difference;
        }

        return Math.sqrt(
                sum / (values.size() - 1)
        );
    }
}
