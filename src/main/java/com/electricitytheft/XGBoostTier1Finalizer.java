package com.electricitytheft;

import java.io.IOException;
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

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVPrinter;

import com.electricitytheft.XGBoostDataLoader.Prediction;

public final class XGBoostTier1Finalizer {
    private static final int FOLDS = 5;
    private static final int[] INITIAL_RECALL = {80,85,90,95,98};
    private static final int[] TOP_PERCENT = {10,15,20,25,30,40,50,60,70,80,90,100};
    private record Selected(Prediction prediction, int foldRank) {}
    private record Config(int initialRecall, double threshold, int percentage,
                          int thresholdPassed, int thresholdFraud, int forwarded, int tp,
                          double recall, double precision, double lift, double reduction,
                          InclusiveTopK.Screening selection, boolean withinBudget) {}
    private static final Comparator<Prediction> ORDER = PredictionMetrics.ORDER;

    public static void main(String[] args) throws Exception {
        // Arguments are fractions: 0.90 = final screening recall; 1.0 = no budget cap.
        double target = args.length > 0 ? Double.parseDouble(args[0]) : 0.90;
        double budget = args.length > 1 ? Double.parseDouble(args[1]) : 1.0;
        if (!(target > 0 && target <= 1 && budget > 0 && budget <= 1))
            throw new IllegalArgumentException("Usage: XGBoostTier1Finalizer [recall 0..1] [budget 0..1]");
        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        ExperimentRun.execute(access, ExperimentRun.Type.FINALIZATION, plan(access, target, budget),
                run -> perform(run, target, budget, INITIAL_RECALL, TOP_PERCENT));
    }

    static ExperimentPlan plan(DevelopmentDataAccess access, double target, double budget) {
        return ExperimentPlan.screening("Pooled recall threshold; per-fold ceil K of survivors, score descending, include every cutoff tie;"
                + " minimize forwarded under recall and budget constraints",
                Map.of("target", target, "budget", budget, "initialRecallPercent", INITIAL_RECALL,
                        "topPercent", TOP_PERCENT));
    }

    static void perform(ExperimentRun run, double target, double budget, int[] initialRecall, int[] percentages)
            throws Exception {
        Path outputDir = run.artifacts();
        List<Prediction> all = run.predictions();
        all = all.stream().sorted(ORDER).toList();
        int positives = (int) all.stream().filter(p -> p.label() == 1).count();
        if (positives == 0 || positives == all.size()) throw new IllegalStateException("Both labels required");
        List<List<Prediction>> folds = new ArrayList<>();
        for (int f = 0; f < FOLDS; f++) folds.add(new ArrayList<>());
        for (Prediction p : all) folds.get(p.fold()).add(p);
        if (folds.stream().anyMatch(List::isEmpty)) throw new IllegalStateException("Empty validation fold");
        List<Config> configs = new ArrayList<>();
        int maxK = InclusiveTopK.capacity(budget, all.size());
        for (int initial : initialRecall) {
            double threshold = thresholdAtRecall(all, positives, initial / 100.0);
            int passed = 0, passedFraud = 0;
            for (Prediction p : all) if (p.score() >= threshold) {passed++; passedFraud += p.label();}
            for (int percent : percentages) {
                var selection = cutoffs(folds, threshold, percent);
                var selected = select(folds, selection);
                int tp = selected.stream().mapToInt(s -> s.prediction.label()).sum();
                int k = selection.realizedK();
                double precision = k == 0 ? 0 : (double) tp / k;
                configs.add(new Config(initial, threshold, percent, passed, passedFraud, k, tp,
                        (double) tp / positives, precision, precision / ((double) positives / all.size()),
                        1.0 - (double) k / all.size(), selection, k <= maxK));
            }
        }
        try (CSVPrinter csv = output(outputDir, "all_configurations.csv")) {
            header(csv); for (Config c : configs) print(csv,c,all.size(),positives);
        }
        Optional<Config> best = configs.stream().filter(c -> c.recall >= target && c.withinBudget)
                .min(Comparator.comparingInt(Config::forwarded)
                        .thenComparing(Comparator.comparingDouble(Config::recall).reversed())
                        .thenComparing(Comparator.comparingDouble(Config::threshold).reversed())
                        .thenComparing(Comparator.comparingInt(Config::percentage).reversed()));
        if (best.isEmpty()) {
            run.selection(ExperimentRun.Selection.INFEASIBLE);
            if (configs.stream().anyMatch(c -> !c.withinBudget && c.selection.requestedK() <= maxK)) {
                System.out.println("INFEASIBLE: complete cutoff ties exceed the strict budget.");
            }
            System.out.printf(Locale.US,"No configuration meets recall %.2f%% and budget %.2f%%.%n",target*100,budget*100);
            System.out.println("Inspect " + outputDir.resolve("all_configurations.csv")
                    + ". No final shortlist was exported.");
            return;
        }
        Config c = best.get();
        List<Selected> selected = select(folds, c.selection);
        try (CSVPrinter csv = output(outputDir, "selected_configuration.csv")) {
            header(csv); print(csv,c,all.size(),positives);
        }
        try (CSVPrinter csv = output(outputDir, "tier2_development_consumers.csv")) {
            csv.printRecord("CONS_NO","FLAG","CV_FOLD","TIER1_SCORE","FOLD_RANK");
            for (Selected s : selected) {
                Prediction p=s.prediction;
                csv.printRecord(p.consumerId(),p.label(),p.fold(),p.score(),s.foldRank);
            }
        }
        run.selection(ExperimentRun.Selection.SELECTED);
        System.out.printf(Locale.US,"Threshold %.17g (initial R%d); Top-K %d%% of survivors per fold%n",
                c.threshold,c.initialRecall,c.percentage);
        System.out.printf(Locale.US,"Forwarded %d/%d | Fraud captured %d/%d | Recall %.2f%% | Precision %.2f%% | Lift %.3f | Reduction %.2f%%%n",
                c.forwarded,all.size(),c.tp,positives,c.recall*100,c.precision*100,c.lift,c.reduction*100);
        System.out.println("Development-only candidate policy and consumer IDs exported to " + outputDir.toAbsolutePath());
        System.out.println("These are tuning-set results, not independent holdout performance.");
    }
    private static double thresholdAtRecall(List<Prediction> sorted,int positives,double target) {
        int required=(int)Math.ceil(positives*target), captured=0;
        for (Prediction p:sorted) if (p.label()==1 && ++captured>=required) return p.score();
        throw new IllegalStateException("Recall target unreachable");
    }
    private static InclusiveTopK.Screening cutoffs(List<List<Prediction>> folds, double threshold, int percent) {
        List<InclusiveTopK> cuts = new ArrayList<>();
        for (var fold : folds) {
            int passed = 0;
            while (passed < fold.size() && fold.get(passed).score() >= threshold) passed++;
            cuts.add(InclusiveTopK.survivors(fold, passed, percent, fold.size()));
        }
        return new InclusiveTopK.Screening(cuts);
    }

    private static List<Selected> select(List<List<Prediction>> folds, InclusiveTopK.Screening selection) {
        List<Selected> result = new ArrayList<>();
        for (int f = 0; f < folds.size(); f++) {
            var fold = folds.get(f);
            int rank = 1;
            for (int i = 0; i < selection.folds().get(f).realizedK(); i++) {
                if (i > 0 && fold.get(i).score() < fold.get(i - 1).score()) rank = i + 1;
                result.add(new Selected(fold.get(i), rank));
            }
        }
        return result;
    }
    private static CSVPrinter output(Path outputDir, String name) throws IOException {
        return new CSVPrinter(Files.newBufferedWriter(outputDir.resolve(name),StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW),CSVFormat.DEFAULT);
    }
    private static void header(CSVPrinter csv) throws IOException {
        csv.printRecord("requested_initial_recall_percent","threshold","top_percent_of_survivors","total","total_fraud",
                "threshold_passed","threshold_fraud","forwarded","tp","fp","tn","fn","overall_recall","precision",
                "conditional_recall","lift","fpr","workload_reduction","requested_k","realized_k",
                "additional_tied_consumers","cutoff_score_fold_0","cutoff_score_fold_1","cutoff_score_fold_2",
                "cutoff_score_fold_3","cutoff_score_fold_4","budget_status");
    }
    private static void print(CSVPrinter csv,Config c,int total,int positives) throws IOException {
        int fp=c.forwarded-c.tp, tn=total-positives-fp, fn=positives-c.tp;
        csv.printRecord(c.initialRecall,c.threshold,c.percentage,total,positives,c.thresholdPassed,c.thresholdFraud,
                c.forwarded,c.tp,fp,tn,fn,c.recall,c.precision,c.thresholdFraud==0?0:(double)c.tp/c.thresholdFraud,
                c.lift,(double)fp/(total-positives),c.reduction,c.selection.requestedK(),c.selection.realizedK(),
                c.selection.additionalTiedConsumers(),c.selection.folds().get(0).cutoffText(),
                c.selection.folds().get(1).cutoffText(),c.selection.folds().get(2).cutoffText(),
                c.selection.folds().get(3).cutoffText(),c.selection.folds().get(4).cutoffText(),
                c.withinBudget ? "FEASIBLE" : "INFEASIBLE");
    }
}
