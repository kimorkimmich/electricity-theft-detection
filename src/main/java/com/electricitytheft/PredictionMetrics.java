package com.electricitytheft;

import java.util.Comparator;
import java.util.List;
import com.electricitytheft.XGBoostDataLoader.Prediction;

/** Independent score-group check. ROC counts concordant positive-negative pairs with half credit for ties. */
record PredictionMetrics(double ap, double roc) {
    static final Comparator<Prediction> ORDER = Comparator.comparingDouble(Prediction::score)
            .reversed().thenComparing(Prediction::consumerId);

    static PredictionMetrics calculate(List<Prediction> rows) {
        var sorted = rows.stream().sorted(ORDER).toList();
        int positives = rows.stream().mapToInt(Prediction::label).sum();
        int negatives = rows.size() - positives;
        if (positives == 0 || negatives == 0) throw new IllegalArgumentException("Both classes required");
        int tp = 0;
        double mass = 0, pairs = 0;
        for (int i = 0; i < sorted.size();) {
            int start = i, hits = 0;
            double score = sorted.get(i).score();
            while (i < sorted.size() && sorted.get(i).score() == score) hits += sorted.get(i++).label();
            int tiedNegatives = i - start - hits;
            pairs += (tp + hits * 0.5) * tiedNegatives;
            tp += hits;
            mass += hits * ((double) tp / i);
        }
        return new PredictionMetrics(mass / positives, pairs / ((double) positives * negatives));
    }
}
