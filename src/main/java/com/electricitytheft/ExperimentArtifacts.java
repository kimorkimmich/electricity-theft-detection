package com.electricitytheft;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.*;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVRecord;

import com.electricitytheft.XGBoostDataLoader.Prediction;
import static com.electricitytheft.ExperimentManifest.*;
import static com.electricitytheft.ExperimentRun.Type.*;

/** Validate the exact hashed bytes before publication, independently of the CSV writers. */
final class ExperimentArtifacts {
    private ExperimentArtifacts() {}

    private static final String COUNTS = "tn,fp,fn,tp";
    private static final String METRICS = "accuracy,precision,recall,f1,f2,fpr,shortlist_rate,workload_reduction";
    private static final String SWEEP = "threshold," + COUNTS + "," + METRICS;
    private static final String TOP = "top_percent_of_all_consumers,";
    private static final String TRIAL = "trial,max_depth,eta,rounds,min_child_weight,subsample,colsample_bytree,"
            + "gamma,lambda,alpha,weight_multiplier,mean_ap,sd_ap,pooled_ap,recall_at_20,recall_at_30,"
            + "reduction_at_r90,reduction_at_r95,training_seconds";
    private static final String SCREEN = "threshold,top_percent_of_survivors,total,total_fraud,threshold_passed,"
            + "threshold_fraud,forwarded,tp,fp,tn,fn,";
    private static final String POLICY = "requested_initial_recall_percent," + SCREEN
            + "overall_recall,precision,conditional_recall,lift,fpr,workload_reduction,"
            + InclusiveTopK.SCREEN_COLUMNS + ",budget_status";

    private static String header(String name, boolean base) throws IOException {
        return switch (name) {
            case "fold_summary.csv" -> "fold,average_precision," + (base ? "" : "roc_auc,")
                    + "training_seconds,inference_seconds";
            case "threshold_sweep.csv" -> SWEEP;
            case "threshold_candidates.csv" -> base ? "method,threshold," + METRICS + "," + COUNTS : "criterion," + SWEEP;
            case "topk_per_fold.csv" -> "fold," + TOP + (base
                    ? "total_customers,total_fraud," + InclusiveTopK.FOLD_COLUMNS
                            + ",captured,missed,precision_at_k,recall_at_k,lift_at_k,workload_reduction"
                    : "total," + InclusiveTopK.FOLD_COLUMNS + ",positives,captured,missed,precision,recall,lift,workload_reduction");
            case "topk_summary.csv" -> TOP + (base
                    ? "mean_precision,std_precision,mean_recall,std_recall,mean_lift,std_lift,mean_workload_reduction,std_workload_reduction"
                    : "mean_precision,sd_precision,mean_recall,sd_recall,mean_lift,sd_lift,mean_workload_reduction");
            case "all_trials.csv", "best_configuration.csv" -> TRIAL;
            case "ranked_trials.csv" -> "rank," + TRIAL;
            case "feature_importance_per_fold.csv" -> "fold,feature,gain_percent,weight_percent,cover_percent";
            case "feature_importance_summary.csv" ->
                    "rank,feature,mean_gain_percent,sd_gain,mean_weight_percent,mean_cover_percent,cumulative_gain_percent";
            case "threshold_topk_results.csv" -> "historical_nominal_recall_percent," + SCREEN
                    + "precision,overall_recall,conditional_recall,lift,fpr,workload_reduction," + InclusiveTopK.SCREEN_COLUMNS;
            case "all_configurations.csv", "selected_configuration.csv" -> POLICY;
            case "tier2_development_consumers.csv" -> "CONS_NO,FLAG,CV_FOLD,TIER1_SCORE,FOLD_RANK";
            default -> throw new IOException("Unknown artifact");
        };
    }

    private static List<CSVRecord> read(Path dir, String name, String hash, boolean base) throws IOException {
        String csv = new String(snapshot(file(dir, name), hash), StandardCharsets.UTF_8);
        try (var parser = CSVFormat.DEFAULT.builder().setHeader().setSkipHeaderRecord(true)
                .setIgnoreEmptyLines(false).get().parse(new java.io.StringReader(csv))) {
            var columns = parser.getHeaderNames();
            check(columns.equals(List.of(header(name, base).split(","))), "Incorrect header for " + name);
            var rows = parser.getRecords();
            check(!rows.isEmpty(), "No records in " + name);
            for (var row : rows) {
                check(row.isConsistent(), "Invalid width in " + name);
                for (String key : columns) {
                    String value = row.get(key);
                    check(!value.isBlank(), "Blank artifact field");
                    if (key.startsWith("cutoff_score_fold_") && value.equals("NA")) continue;
                    switch (key) {
                        case "CONS_NO", "criterion", "method" -> { }
                        case "budget_status" -> check(Set.of("FEASIBLE", "INFEASIBLE").contains(value), "Invalid budget status");
                        case "feature" -> check(List.of(XGBoostDataLoader.FEATURE_NAMES).contains(value), "Unknown feature");
                        case "fold", "CV_FOLD" -> check(value.matches("[0-4]"), "Invalid fold");
                        default -> check(Double.isFinite(Double.parseDouble(value)), "Nonfinite artifact field");
                    }
                }
            }
            return rows;
        } catch (IllegalArgumentException | java.io.UncheckedIOException ex) {
            throw new IOException("Malformed " + name, ex);
        }
    }

    static void validate(Path dir, ExperimentRun.Type type, Map<String, String> hashes, List<Prediction> scores,
                         List<NativeFold.Evidence> evidence, ExperimentPlan plan, ExperimentRun.Selection outcome)
            throws IOException {
        var tables = new HashMap<String, List<CSVRecord>>();
        for (var item : hashes.entrySet()) {
            if (!item.getKey().equals(DevelopmentDataAccess.OOF)) {
                tables.put(item.getKey(), read(dir, item.getKey(), item.getValue(), type == BASELINE));
            }
        }
        try {
            switch (type) {
                case BASELINE, OPTIMIZED -> model(tables, scores, evidence, type == BASELINE);
                case FINALIZATION, SHORTLIST -> screening(tables, scores, plan, outcome, type == FINALIZATION);
                case IMPORTANCE -> {
                    for (var rows : tables.values()) {
                        boolean perFold = rows.getFirst().isMapped("fold");
                        var seen = new HashSet<String>();
                        for (var row : rows) {
                            check(seen.add((perFold ? row.get("fold") : "") + row.get("feature")), "Duplicate feature");
                        }
                        check(seen.size() == (perFold ? 85 : 17), "Missing feature importance");
                    }
                }
                case TUNING -> {
                    var trials = tables.get("all_trials.csv");
                    var ranked = tables.get("ranked_trials.csv");
                    var best = tables.get("best_configuration.csv");
                    check(trials.size() == 100 && ranked.size() == 100 && best.size() == 1, "Missing trial");
                    var seen = new HashSet<Integer>();
                    for (int i = 0; i < 100; i++) {
                        var trial = trials.get(i);
                        equal(trial, "trial", i + 1);
                        equal(trial, "mean_ap", evidence.subList(5 * i, 5 * i + 5).stream()
                                .mapToDouble(NativeFold.Evidence::averagePrecision).average().orElseThrow());
                        var rank = ranked.get(i);
                        equal(rank, "rank", i + 1);
                        int id = Integer.parseInt(rank.get("trial"));
                        check(id >= 1 && id <= 100 && seen.add(id)
                                && rank.toList().subList(1, rank.size()).equals(trials.get(id - 1).toList()),
                                "Invalid ranked trial");
                    }
                    check(best.getFirst().toList().equals(ranked.getFirst().toList().subList(1, ranked.getFirst().size())),
                            "Best trial mismatch");
                }
            }
        } catch (IllegalArgumentException ex) {
            throw new IOException("Invalid artifact values", ex);
        }
    }

    private static void equal(CSVRecord row, String field, double expected) throws IOException {
        check(Math.abs(Double.parseDouble(row.get(field)) - expected) <= 5.1e-9, "Incorrect " + field);
    }

    private static double ratio(double a, int b) { return b == 0 ? 0 : a / b; }

    private static void confusion(CSVRecord row, int n, int p, int k, int tp) throws IOException {
        int fp = k - tp, tn = n - p - fp;
        equal(row, "tp", tp);
        equal(row, "fp", fp);
        equal(row, "tn", tn);
        equal(row, "fn", p - tp);
        equal(row, "precision", ratio(tp, k));
        equal(row, "fpr", ratio(fp, n - p));
        equal(row, "workload_reduction", 1 - ratio(k, n));
        if (row.isMapped("accuracy")) {
            equal(row, "accuracy", ratio(tp + tn, n));
            equal(row, "recall", ratio(tp, p));
            equal(row, "f1", ratio(2 * tp, p + k));
            equal(row, "f2", ratio(5 * tp, 4 * p + k));
            equal(row, "shortlist_rate", ratio(k, n));
        } else {
            equal(row, "overall_recall", ratio(tp, p));
            equal(row, "lift", ratio(tp, k) / ratio(p, n));
        }
    }

    private static int positives(List<Prediction> rows) {
        return rows.stream().mapToInt(Prediction::label).sum();
    }

    private static List<List<Prediction>> folds(List<Prediction> rows) {
        var groups = new ArrayList<List<Prediction>>();
        for (int i = 0; i < 5; i++) groups.add(new ArrayList<>());
        for (var row : rows) groups.get(row.fold()).add(row);
        for (var group : groups) group.sort(PredictionMetrics.ORDER);
        return groups;
    }

    private static void model(Map<String, List<CSVRecord>> tables, List<Prediction> scores,
                              List<NativeFold.Evidence> fits, boolean base) throws IOException {
        var seen = new HashSet<String>();
        for (var row : tables.get("fold_summary.csv")) {
            check(seen.add(row.get("fold")), "Duplicate fold");
            var fit = fits.get(Integer.parseInt(row.get("fold")));
            equal(row, "average_precision", fit.averagePrecision());
            if (!base) equal(row, "roc_auc", fit.rocAuc());
        }
        check(seen.size() == 5, "Missing folds");
        var ordered = scores.stream().sorted(PredictionMetrics.ORDER).toList();
        int n = scores.size(), p = positives(scores), k = 0, tp = 0;
        var counts = new HashMap<Double, int[]>();
        counts.put(Math.nextUp(ordered.getFirst().score()), new int[]{0, 0});
        for (var pred : ordered) {
            tp += pred.label();
            counts.put(pred.score(), new int[]{++k, tp});
        }
        for (String table : List.of("threshold_sweep.csv", "threshold_candidates.csv")) {
            boolean sweep = table.equals("threshold_sweep.csv");
            seen.clear();
            for (var row : tables.get(table)) {
                double threshold = Double.parseDouble(row.get("threshold"));
                int[] pair = counts.get(threshold);
                check(pair != null && seen.add(sweep ? Double.toString(threshold) : row.get(0)), "Invalid threshold row");
                if (!sweep) {
                    String criterion = row.get(0);
                    boolean max = base ? Set.of("Maximum_F1", "Maximum_F2").contains(criterion)
                            : Set.of("MAX_F1", "MAX_F2").contains(criterion);
                    if (!max) {
                        String prefix = base ? "Recall_" : "THRESHOLD_AT_RECALL_";
                        check(criterion.startsWith(prefix), "Unknown threshold criterion");
                        int requested = Integer.parseInt(criterion.substring(prefix.length()));
                        check((base ? List.of(90, 95, 98) : List.of(80, 85, 90, 95, 98)).contains(requested)
                                && ratio(pair[1], p) >= requested / 100.0, "Unmet requested recall");
                    }
                }
                confusion(row, n, p, pair[0], pair[1]);
            }
            check(seen.size() == (sweep ? counts.size() : base ? 5 : 7), "Incomplete thresholds");
        }
        var groups = folds(scores);
        Map<Integer, List<double[]>> summaries = new HashMap<>();
        seen.clear();
        for (var row : tables.get("topk_per_fold.csv")) {
            var group = groups.get(Integer.parseInt(row.get("fold")));
            double requested = Double.parseDouble(row.get(1));
            int percent = (int) requested;
            check(requested == percent, "Fractional Top-K percent");
            check(List.of(10, 15, 20, 25, 30).contains(percent) && seen.add(row.get("fold") + "/" + percent),
                    "Unexpected Top-K");
            int target = Math.max(1, (int) Math.round(group.size() * (percent / 100.0)));
            double cutoff = group.get(target - 1).score();
            check(Double.parseDouble(row.get("cutoff_score")) == cutoff, "Wrong cutoff");
            k = (int) group.stream().filter(pred -> pred.score() >= cutoff).count();
            equal(row, "requested_k", target);
            equal(row, "realized_k", k);
            equal(row, "additional_tied_consumers", k - target);
            tp = positives(group.subList(0, k));
            p = positives(group);
            equal(row, base ? "total_customers" : "total", group.size());
            equal(row, base ? "total_fraud" : "positives", p);
            equal(row, "captured", tp);
            equal(row, "missed", p - tp);
            equal(row, base ? "precision_at_k" : "precision", ratio(tp, k));
            equal(row, base ? "recall_at_k" : "recall", ratio(tp, p));
            equal(row, base ? "lift_at_k" : "lift", ratio(tp, k) / ratio(p, group.size()));
            equal(row, "workload_reduction", 1 - ratio(k, group.size()));
            summaries.computeIfAbsent(percent, ignored -> new ArrayList<>()).add(new double[]{
                    ratio(tp, k), ratio(tp, p), ratio(tp, k) / ratio(p, group.size()), 1 - ratio(k, group.size())});
        }
        check(seen.size() == 25 && tables.get("topk_summary.csv").size() == 5, "Incomplete Top-K");
        for (var row : tables.get("topk_summary.csv")) {
            double requested = Double.parseDouble(row.get(0));
            var values = summaries.remove((int) requested);
            check(requested == (int) requested && values != null, "Invalid Top-K summary percentage");
            int column = 0;
            for (String key : List.of("precision", "recall", "lift", "workload_reduction")) {
                int index = column++;
                double mean = values.stream().mapToDouble(v -> v[index]).average().orElseThrow();
                equal(row, "mean_" + key, mean);
                if (base || index < 3) {
                    double ss = values.stream().mapToDouble(v -> Math.pow(v[index] - mean, 2)).sum();
                    equal(row, (base ? "std_" : "sd_") + key, Math.sqrt(ss / (values.size() - 1)));
                }
            }
        }
    }

    private static void screening(Map<String, List<CSVRecord>> tables, List<Prediction> scores, ExperimentPlan plan,
                                  ExperimentRun.Selection outcome, boolean finalization) throws IOException {
        var groups = folds(scores);
        var configs = tables.get(finalization ? "all_configurations.csv" : "threshold_topk_results.csv");
        var settings = plan.settings();
        int[] requested = (int[]) settings.get(finalization ? "initialRecallPercent" : "historicalNominalRecallPercent");
        int[] percents = (int[]) settings.get("topPercent");
        check(configs.size() == requested.length * percents.length, "Incomplete screening grid");
        int p = positives(scores);
        var selected = tables.get("selected_configuration.csv");
        boolean matched = false, feasible = false;
        for (int i = 0; i < configs.size(); i++) {
            var row = configs.get(i);
            int index = i / percents.length, percent = percents[i % percents.length];
            equal(row, finalization ? "requested_initial_recall_percent" : "historical_nominal_recall_percent",
                    requested[index]);
            equal(row, "top_percent_of_survivors", percent);
            double threshold = Double.parseDouble(row.get("threshold"));
            if (!finalization) {
                check(threshold == ((double[]) settings.get("thresholds"))[index], "Changed fixed threshold");
            }
            boolean chosen = selected != null && selected.size() == 1 && selected.getFirst().toList().equals(row.toList());
            int passed = 0, hits = 0, k = 0, tp = 0, above = 0;
            int requestedK = 0;
            for (int fold = 0; fold < groups.size(); fold++) {
                var group = groups.get(fold);
                int size = 0;
                for (var pred : group) {
                    if (pred.score() < threshold) break;
                    if (pred.score() > threshold) above += pred.label();
                    hits += pred.label();
                    size++;
                }
                passed += size;
                int target = (int) Math.ceil(size * percent / 100.0);
                requestedK += target;
                String reported = row.get("cutoff_score_fold_" + fold);
                if (target == 0) {
                    check(reported.equals("NA"), "Empty cohort has no cutoff");
                    continue;
                }
                double cutoff = group.get(target - 1).score();
                check(Double.parseDouble(reported) == cutoff, "Incorrect survivor cutoff");
                int rank = 1;
                for (int j = 0; j < size && group.get(j).score() >= cutoff; j++) {
                    if (j > 0 && group.get(j).score() < group.get(j - 1).score()) rank = j + 1;
                    var pred = group.get(j);
                    if (chosen) {
                        var cohort = tables.get("tier2_development_consumers.csv");
                        check(k < cohort.size(), "Short cohort");
                        var member = cohort.get(k);
                        check(member.get("CONS_NO").equals(pred.consumerId())
                                && Double.parseDouble(member.get("TIER1_SCORE")) == pred.score(), "Cohort mismatch");
                        equal(member, "FLAG", pred.label());
                        equal(member, "CV_FOLD", pred.fold());
                        equal(member, "FOLD_RANK", rank);
                    }
                    k++;
                    tp += pred.label();
                }
            }
            equal(row, "total", scores.size());
            equal(row, "total_fraud", p);
            equal(row, "threshold_passed", passed);
            equal(row, "threshold_fraud", hits);
            equal(row, "forwarded", k);
            equal(row, "requested_k", requestedK);
            equal(row, "realized_k", k);
            equal(row, "additional_tied_consumers", k - requestedK);
            equal(row, "conditional_recall", ratio(tp, hits));
            confusion(row, scores.size(), p, k, tp);
            if (finalization) {
                int required = (int) Math.ceil(p * (requested[index] / 100.0));
                check(above < required && hits >= required, "Threshold misses requested rank");
                boolean fits = k <= InclusiveTopK.capacity((double) settings.get("budget"), scores.size());
                check(row.get("budget_status").equals(fits ? "FEASIBLE" : "INFEASIBLE"), "Incorrect budget status");
                boolean eligible = ratio(tp, p) >= (double) settings.get("target") && fits;
                feasible |= eligible;
                if (chosen) {
                    check(eligible && k == tables.get("tier2_development_consumers.csv").size(), "Invalid selection");
                    matched = true;
                }
            }
        }
        if (finalization) {
            check(outcome != null && (outcome == ExperimentRun.Selection.SELECTED) == feasible
                    && matched == feasible && (selected != null) == feasible, "Inconsistent selection outcome");
        }
    }
}
