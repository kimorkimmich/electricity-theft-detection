package com.electricitytheft;

import java.math.BigDecimal;
import java.util.List;
import java.util.function.IntToDoubleFunction;

import com.electricitytheft.XGBoostDataLoader.Prediction;

/** K is a workload target. Only the descending eligible score sequence determines membership. */
record InclusiveTopK(int requestedK, int realizedK, Double cutoffScore, int additionalTiedConsumers,
                     double workloadReduction) {
    static final String FOLD_COLUMNS = "requested_k,realized_k,cutoff_score,additional_tied_consumers";
    static final String SCREEN_COLUMNS = "requested_k,realized_k,additional_tied_consumers,"
            + "cutoff_score_fold_0,cutoff_score_fold_1,cutoff_score_fold_2,cutoff_score_fold_3,cutoff_score_fold_4";

    static InclusiveTopK all(int count, double fraction, IntToDoubleFunction score) {
        int target = count == 0 ? 0 : Math.max(1, (int) Math.round(count * fraction));
        return sorted(count, count, target, score);
    }

    static InclusiveTopK survivors(List<Prediction> descending, int eligible, int percent, int total) {
        int target = (int) Math.ceil(eligible * percent / 100.0);
        return sorted(total, eligible, target, i -> descending.get(i).score());
    }

    private static InclusiveTopK sorted(int total, int eligible, int target, IntToDoubleFunction score) {
        if (target < 0 || target > eligible || eligible > total) throw new IllegalArgumentException("Invalid K");
        Double cutoff = target == 0 ? null : score.applyAsDouble(target - 1);
        int count = target;
        while (cutoff != null && count < eligible && score.applyAsDouble(count) >= cutoff) count++;
        return new InclusiveTopK(target, count, cutoff, count - target, total == 0 ? 0 : 1.0 - (double) count / total);
    }

    static int capacity(double budget, int total) {
        return BigDecimal.valueOf(budget).multiply(BigDecimal.valueOf(total)).intValue();
    }

    String cutoffText() {
        return cutoffScore == null ? "NA" : cutoffScore.toString();
    }

    String csv() {
        return requestedK + "," + realizedK + "," + cutoffText() + "," + additionalTiedConsumers;
    }

    record Screening(List<InclusiveTopK> folds) {
        Screening {
            folds = List.copyOf(folds);
            if (folds.size() != 5) throw new IllegalArgumentException("Expected five folds");
        }

        int requestedK() { return folds.stream().mapToInt(InclusiveTopK::requestedK).sum(); }
        int realizedK() { return folds.stream().mapToInt(InclusiveTopK::realizedK).sum(); }
        int additionalTiedConsumers() { return realizedK() - requestedK(); }

        String csv() {
            return requestedK() + "," + realizedK() + "," + additionalTiedConsumers() + ","
                    + String.join(",", folds.stream().map(InclusiveTopK::cutoffText).toList());
        }
    }
}
