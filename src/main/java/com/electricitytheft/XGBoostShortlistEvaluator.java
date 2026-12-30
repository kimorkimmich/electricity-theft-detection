package com.electricitytheft;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.Locale;
import java.util.Optional;

import com.electricitytheft.XGBoostDataLoader.Prediction;

public class XGBoostShortlistEvaluator {

    private static final int NUM_FOLDS = 5;

    private static final double[] FINAL_RECALL_TARGETS = {0.70, 0.75, 0.80, 0.85, 0.90, 0.95};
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

    record Result(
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
            double workloadReduction, InclusiveTopK.Screening selection
    ) {}

    public static void main(String[] args) throws Exception {

        Locale.setDefault(Locale.US);

        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        ExperimentRun.execute(access, ExperimentRun.Type.SHORTLIST, plan(access),
                run -> perform(run));
    }

    static ExperimentPlan plan(DevelopmentDataAccess access) {
        return ExperimentPlan.screening("Fixed UNVERIFIED historical thresholds with nominal recall labels only; per-fold ceil K of survivors, score descending, include every cutoff tie",
                Map.of("thresholds", THRESHOLDS, "historicalNominalRecallPercent", RECALL_TARGETS,
                        "topPercent", TOP_PERCENTAGES, "finalRecallTargets", FINAL_RECALL_TARGETS));
    }

    private static void perform(ExperimentRun run) throws Exception {
        Path outputDir = run.artifacts();
        List<Prediction> predictions = run.predictions();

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
                    "THRESHOLD: %.17g | HISTORICAL NOMINAL R%d%n",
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

        writeResults(outputDir, results);

        printBestConfigurations(results);

        System.out.println(
                "\nResults saved to: "
                        + outputDir.toAbsolutePath());
    }

    // ==================================================
    // COMBINED THRESHOLD + TOP-K EVALUATION
    // ==================================================

    static Result evaluate(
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

        List<InclusiveTopK> cutoffs = new ArrayList<>();
        // Apply threshold and Top-K separately
        // within each validation fold.

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            int foldSize = 0;
            List<Prediction> suspicious =
                    new ArrayList<>();

            // STEP 1: Threshold filtering

            for (Prediction prediction : predictions) {

                if (prediction.fold() != fold) {
                    continue;
                }

                foldSize++;
                if (prediction.score() >= threshold) {

                    suspicious.add(prediction);
                }
            }

            thresholdPassed += suspicious.size();

            thresholdFraud += countFraud(suspicious);

            // STEP 2: Rank suspicious consumers

            suspicious.sort(Comparator.comparingDouble(Prediction::score).reversed());
            var cutoff = InclusiveTopK.survivors(suspicious, suspicious.size(), percentage, foldSize);
            cutoffs.add(cutoff);
            int k = cutoff.realizedK();

            // STEP 3: Select consumers for LSTM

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
                workloadReduction, new InclusiveTopK.Screening(cutoffs)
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

        System.out.println(
                "\n========================================");

        System.out.println(
                " BEST COMBINED CONFIGURATIONS");

        System.out.println(
                "========================================");

        for (double target : FINAL_RECALL_TARGETS) {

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
                    "Threshold: %.17g%n",
                    r.threshold());

            System.out.println(
                    "Historical nominal recall: R"
                            + r.recallTarget());

            System.out.println(
                    "Top-K: " + r.topPercentage() + "% of threshold survivors per fold");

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
            Path outputDir,
            List<Result> results) throws Exception {

        Path output = outputDir.resolve(
                "threshold_topk_results.csv");

        try (BufferedWriter writer =
                     Files.newBufferedWriter(output,
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(
                    "historical_nominal_recall_percent,threshold,"
                            + "top_percent_of_survivors,total,total_fraud,"
                            + "threshold_passed,threshold_fraud,"
                            + "forwarded,tp,fp,tn,fn,"
                            + "precision,overall_recall,"
                            + "conditional_recall,lift,fpr,"
                            + "workload_reduction," + InclusiveTopK.SCREEN_COLUMNS);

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
                writer.write("," + r.selection().csv());
                writer.newLine();
            }
        }
    }
}
