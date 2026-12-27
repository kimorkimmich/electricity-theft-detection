package com.electricitytheft;

import java.io.BufferedWriter;
import java.io.Reader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.Set;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVRecord;

public class XGBoostShortlistEvaluator {

    private static final int NUM_FOLDS = 5;

    private static final Path INPUT = Path.of(
            "results",
            "optimized_xgboost",
            "oof_predictions.csv"
    );

    private static final Path OUTPUT_DIR = Path.of(
            "results",
            "combined_shortlist"
    );

    private static final double[] THRESHOLDS = {
            0.0600994974,
            0.0508563370,
            0.0424037203,
            0.0317916460,
            0.0221374296
    };

    private static final int[] RECALL_TARGETS = {
            80, 85, 90, 95, 98
    };

    private static final int[] TOP_PERCENTAGES = {
            10, 15, 20, 25, 30, 40,
            50, 60, 70, 80, 90, 100
    };

    private record Prediction(
            String consumerId,
            int fold,
            int label,
            double score
    ) {}

    private record Result(
            int recallTarget,
            double threshold,
            int topPercentage,
            int total,
            int totalFraud,
            int thresholdPassed,
            int thresholdFraud,
            int forwarded,
            int tp,
            int fp,
            int tn,
            int fn,
            double precision,
            double recall,
            double conditionalRecall,
            double lift,
            double fpr,
            double workloadReduction
    ) {}

    public static void main(String[] args) throws Exception {

        Locale.setDefault(Locale.US);

        Files.createDirectories(OUTPUT_DIR);

        List<Prediction> predictions = loadPredictions();

        int totalFraud = countFraud(predictions);

        System.out.println(
                "========================================");
        System.out.println(
                " THRESHOLD + TOP-K EVALUATION");
        System.out.println(
                "========================================");

        System.out.println(
                "Development consumers: " + predictions.size());

        System.out.println(
                "Fraudulent consumers: " + totalFraud);

        System.out.println(
                "Genuine consumers: "
                        + (predictions.size() - totalFraud));

        System.out.println(
                "Combinations: "
                        + THRESHOLDS.length
                        * TOP_PERCENTAGES.length);

        List<Result> results = new ArrayList<>();

        for (int i = 0; i < THRESHOLDS.length; i++) {

            double threshold = THRESHOLDS[i];

            int recallTarget = RECALL_TARGETS[i];

            System.out.println(
                    "\n========================================");

            System.out.printf(
                    "THRESHOLD: %.10f | INITIAL R%d%n",
                    threshold,
                    recallTarget
            );

            System.out.println(
                    "========================================");

            for (int percentage : TOP_PERCENTAGES) {

                Result result = evaluate(
                        predictions,
                        recallTarget,
                        threshold,
                        percentage
                );

                results.add(result);

                printResult(result);
            }
        }

        writeResults(results);

        printBestConfigurations(results);

        System.out.println(
                "\nResults saved to: "
                        + OUTPUT_DIR.toAbsolutePath());
    }

    // ==================================================
    // LOAD EXISTING OUT-OF-FOLD PREDICTIONS
    // ==================================================

    private static List<Prediction> loadPredictions()
            throws Exception {

        List<Prediction> predictions = new ArrayList<>();

        Set<String> consumerIds = new HashSet<>();

        try (Reader reader = Files.newBufferedReader(INPUT);

             CSVParser parser = CSVFormat.DEFAULT.builder()
                     .setHeader()
                     .setSkipHeaderRecord(true)
                     .get()
                     .parse(reader)) {

            for (CSVRecord record : parser) {

                String consumerId =
                        record.get("consumer_id").trim();

                int fold = Integer.parseInt(
                        record.get("fold"));

                int label = Integer.parseInt(
                        record.get("actual_label"));

                double score = Double.parseDouble(
                        record.get("theft_score"));

                if (consumerId.isEmpty()) {

                    throw new IllegalStateException(
                            "Empty consumer ID");
                }

                if (!consumerIds.add(consumerId)) {

                    throw new IllegalStateException(
                            "Duplicate consumer: " + consumerId);
                }

                if (fold < 0 || fold >= NUM_FOLDS) {

                    throw new IllegalStateException(
                            "Invalid fold: " + fold);
                }

                if (label != 0 && label != 1) {

                    throw new IllegalStateException(
                            "Invalid label: " + label);
                }

                if (!Double.isFinite(score)
                        || score < 0 || score > 1) {

                    throw new IllegalStateException(
                            "Invalid score: " + score);
                }

                predictions.add(new Prediction(
                        consumerId,
                        fold,
                        label,
                        score
                ));
            }
        }

        if (predictions.isEmpty()) {

            throw new IllegalStateException(
                    "No predictions loaded");
        }

        return predictions;
    }

    // ==================================================
    // COMBINED THRESHOLD + TOP-K EVALUATION
    // ==================================================

    private static Result evaluate(
            List<Prediction> predictions,
            int recallTarget,
            double threshold,
            int percentage) {

        int total = predictions.size();

        int totalFraud = countFraud(predictions);

        int totalGenuine = total - totalFraud;

        int thresholdPassed = 0;
        int thresholdFraud = 0;

        int forwarded = 0;

        int tp = 0;
        int fp = 0;

        // Apply threshold and Top-K separately
        // within each validation fold.

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            List<Prediction> suspicious =
                    new ArrayList<>();

            // STEP 1: Threshold filtering

            for (Prediction prediction : predictions) {

                if (prediction.fold() != fold) {
                    continue;
                }

                if (prediction.score() >= threshold) {

                    suspicious.add(prediction);
                }
            }

            thresholdPassed += suspicious.size();

            thresholdFraud += countFraud(suspicious);

            // STEP 2: Rank suspicious consumers

            suspicious.sort(
                    Comparator.comparingDouble(
                            Prediction::score)
                            .reversed()
                            .thenComparing(
                                    Prediction::consumerId)
            );

            // STEP 3: Calculate Top-K
            // K is a percentage of threshold survivors.

            int k = (int) Math.ceil(
                    suspicious.size()
                            * percentage / 100.0
            );

            k = Math.min(k, suspicious.size());

            // STEP 4: Select consumers for LSTM

            for (int i = 0; i < k; i++) {

                Prediction selected = suspicious.get(i);

                forwarded++;

                if (selected.label() == 1) {
                    tp++;
                } else {
                    fp++;
                }
            }
        }

        int fn = totalFraud - tp;

        int tn = totalGenuine - fp;

        // STEP 5: Calculate screening metrics

        double precision = divide(tp, tp + fp);

        double recall = divide(tp, totalFraud);

        double conditionalRecall =
                divide(tp, thresholdFraud);

        double prevalence = divide(totalFraud, total);

        double lift = divide(precision, prevalence);

        double fpr = divide(fp, totalGenuine);

        double workloadReduction =
                1.0 - divide(forwarded, total);

        return new Result(
                recallTarget,
                threshold,
                percentage,
                total,
                totalFraud,
                thresholdPassed,
                thresholdFraud,
                forwarded,
                tp,
                fp,
                tn,
                fn,
                precision,
                recall,
                conditionalRecall,
                lift,
                fpr,
                workloadReduction
        );
    }

    // ==================================================
    // COUNT FRAUD
    // ==================================================

    private static int countFraud(
            List<Prediction> predictions) {

        int count = 0;

        for (Prediction prediction : predictions) {

            if (prediction.label() == 1) {
                count++;
            }
        }

        return count;
    }

    private static double divide(
            double numerator,
            double denominator) {

        return denominator == 0
                ? 0
                : numerator / denominator;
    }

    // ==================================================
    // PRINT RESULTS
    // ==================================================

    private static void printResult(Result r) {

        System.out.println(
                "\n----------------------------------------");

        System.out.println(
                "TOP " + r.topPercentage()
                        + "% OF THRESHOLD SHORTLIST");

        System.out.println(
                "Passed threshold: " + r.thresholdPassed());

        System.out.println(
                "Fraud passed threshold: "
                        + r.thresholdFraud());

        System.out.println(
                "Forwarded to LSTM: " + r.forwarded());

        System.out.println(
                "Fraud captured: " + r.tp());

        System.out.println(
                "Fraud missed: " + r.fn());

        System.out.printf(
                "Precision: %.4f%n",
                r.precision());
git restore --staged src/main/java/com/electricitytheft/App.java
        System.out.printf(
                "Overall recall: %.4f%n",
                r.recall());

        System.out.printf(
                "Conditional Top-K recall: %.4f%n",
                r.conditionalRecall());

        System.out.printf(
                "Lift: %.4f%n",
                r.lift());

        System.out.printf(
                "False positive rate: %.4f%n",
                r.fpr());

        System.out.printf(
                "Workload reduction: %.2f%%%n",
                r.workloadReduction() * 100);

        System.out.printf(
                "TN = %d | FP = %d%n",
                r.tn(),
                r.fp());

        System.out.printf(
                "FN = %d | TP = %d%n",
                r.fn(),
                r.tp());
    }

    // ==================================================
    // FIND BEST COMBINATIONS
    // ==================================================

    private static void printBestConfigurations(
            List<Result> results) {

        double[] finalRecallTargets = {
                0.70, 0.75, 0.80,
                0.85, 0.90, 0.95
        };

        System.out.println(
                "\n========================================");

        System.out.println(
                " BEST COMBINED CONFIGURATIONS");

        System.out.println(
                "========================================");

        for (double target : finalRecallTargets) {

            Optional<Result> best = results.stream()

                    .filter(r -> r.recall() >= target)

                    .min(Comparator
                            .comparingInt(Result::forwarded)

                            .thenComparing(
                                    Comparator.comparingDouble(
                                            Result::recall)
                                            .reversed())
                    );

            System.out.printf(
                    "%nTARGET OVERALL SCREENING RECALL: %.0f%%%n",
                    target * 100);

            if (best.isEmpty()) {

                System.out.println(
                        "No configuration satisfies target.");

                continue;
            }

            Result r = best.get();

            System.out.printf(
                    "Threshold: %.10f%n",
                    r.threshold());

            System.out.println(
                    "Initial recall target: R"
                            + r.recallTarget());

            System.out.println(
                    "Top-K: " + r.topPercentage() + "%");

            System.out.printf(
                    "Achieved recall: %.2f%%%n",
                    r.recall() * 100);

            System.out.printf(
                    "Precision: %.2f%%%n",
                    r.precision() * 100);

            System.out.println(
                    "Forwarded: " + r.forwarded());

            System.out.printf(
                    "Workload reduction: %.2f%%%n",
                    r.workloadReduction() * 100);
        }
    }

    // ==================================================
    // EXPORT ALL COMBINATIONS
    // ==================================================

    private static void writeResults(
            List<Result> results) throws Exception {

        Path output = OUTPUT_DIR.resolve(
                "threshold_topk_results.csv");

        try (BufferedWriter writer =
                     Files.newBufferedWriter(output)) {

            writer.write(
                    "initial_recall_target,threshold,"
                            + "top_percentage,total,total_fraud,"
                            + "threshold_passed,threshold_fraud,"
                            + "forwarded,tp,fp,tn,fn,"
                            + "precision,overall_recall,"
                            + "conditional_recall,lift,fpr,"
                            + "workload_reduction");

            writer.newLine();

            for (Result r : results) {

                writer.write(String.format(
                        Locale.US,

                        "%d,%s,%d,%d,%d,%d,%d,%d,"
                                + "%d,%d,%d,%d,"
                                + "%.8f,%.8f,%.8f,"
                                + "%.8f,%.8f,%.8f",

                        r.recallTarget(),
                        Double.toString(r.threshold()),
                        r.topPercentage(),
                        r.total(),
                        r.totalFraud(),
                        r.thresholdPassed(),
                        r.thresholdFraud(),
                        r.forwarded(),
                        r.tp(),
                        r.fp(),
                        r.tn(),
                        r.fn(),
                        r.precision(),
                        r.recall(),
                        r.conditionalRecall(),
                        r.lift(),
                        r.fpr(),
                        r.workloadReduction()
                ));

                writer.newLine();
            }
        }
    }
}