package com.electricitytheft;

import java.util.*;
import com.electricitytheft.XGBoostDataLoader.Prediction;

/** Fold orchestration only. No native training, input loading or experiment certification. */
final class NestedEvaluation {
    record Member(String id, int fold, int label) {}
    record Score(String id, double value) {}
    record Policy(double threshold, int survivorPercent, Integer strictFoldCapacity) {
        Policy {
            check(threshold >= 0 && threshold <= 1 && survivorPercent >= 0 && survivorPercent <= 100
                    && (strictFoldCapacity == null || strictFoldCapacity >= 0));
        }
    }
    record Lock(int outerFold, String candidate, double innerMeanAp, Policy policy) {}
    record Assessment(Lock lock, List<Prediction> predictions, InclusiveTopK counts,
                      boolean feasible, Set<String> forwarded) {}

    interface Scorer {
        List<Score> fitAndScore(String candidate, List<Member> training, List<String> validationIds);
    }

    private NestedEvaluation() {}

    static Assessment assess(List<Member> population, int outer, List<String> candidates,
                             Policy fixedPolicy, Scorer scorer) {
        check(outer >= 0 && outer < 5 && fixedPolicy != null);
        var ids = new HashSet<String>();
        for (var m : population) {
            check(!m.id().isBlank() && ids.add(m.id()) && m.fold() >= 0 && m.fold() < 5
                    && (m.label() == 0 || m.label() == 1));
        }
        var inside = population.stream().filter(m -> m.fold() != outer).toList();
        var outside = population.stream().filter(m -> m.fold() == outer).toList();
        check(!outside.isEmpty() && !candidates.isEmpty() && Set.copyOf(candidates).size() == candidates.size());
        var selection = select(inside, outer, candidates, scorer);
        Lock locked = new Lock(outer, selection.winner(), selection.means().get(selection.winner()), fixedPolicy);
        var predictions = score(locked.candidate(), inside, outside, scorer);
        var policy = locked.policy();
        int survivors = (int) predictions.stream().filter(p -> p.score() >= policy.threshold()).count();
        var counts = InclusiveTopK.survivors(predictions, survivors, policy.survivorPercent(), predictions.size());
        boolean feasible = policy.strictFoldCapacity() == null || counts.realizedK() <= policy.strictFoldCapacity();
        var forwarded = new HashSet<String>();
        if (feasible && counts.cutoffScore() != null) {
            for (var p : predictions) if (p.score() >= counts.cutoffScore()) forwarded.add(p.consumerId());
        }
        return new Assessment(locked, predictions, counts, feasible, Set.copyOf(forwarded));
    }

    record Selection(String winner, Map<String, Double> means, List<List<Prediction>> winningFolds) {}

    static Selection select(List<Member> inside, int outer, List<String> candidates, Scorer scorer) {
        check(outer >= 0 && outer < 5 && inside.stream().noneMatch(m -> m.fold() == outer));
        var means = new LinkedHashMap<String, Double>();
        List<List<Prediction>> winner = List.of();
        String best = null;
        double highest = -1;
        for (String candidate : List.copyOf(candidates)) {
            check(!candidate.isBlank() && !means.containsKey(candidate));
            double sum = 0;
            var folds = new ArrayList<List<Prediction>>();
            for (int fold = 0; fold < 5; fold++) {
                if (fold == outer) continue;
                int inner = fold;
                var train = inside.stream().filter(m -> m.fold() != inner).toList();
                var validation = inside.stream().filter(m -> m.fold() == inner).toList();
                check(!validation.isEmpty());
                var predictions = score(candidate, train, validation, scorer);
                folds.add(predictions);
                sum += PredictionMetrics.calculate(predictions).ap();
            }
            means.put(candidate, sum / 4);
            if (sum / 4 > highest) {
                best = candidate;
                highest = sum / 4;
                winner = List.copyOf(folds);
            }
        }
        check(best != null);
        return new Selection(best, Map.copyOf(means), winner);
    }

    static List<Prediction> score(String candidate, List<Member> train, List<Member> validation,
                                          Scorer scorer) {
        var values = new HashMap<String, Double>();
        var scores = scorer.fitAndScore(candidate, train, validation.stream().map(Member::id).toList());
        check(scores.size() == validation.size());
        for (Score s : scores) {
            check(s.value() >= 0 && s.value() <= 1 && values.put(s.id(), s.value()) == null);
        }
        var rows = new ArrayList<Prediction>();
        for (Member m : validation) {
            Double value = values.remove(m.id());
            check(value != null);
            rows.add(new Prediction(m.id(), m.fold(), m.label(), value));
        }
        return rows.stream().sorted(PredictionMetrics.ORDER).toList();
    }

    private static void check(boolean valid) {
        if (!valid) throw new IllegalArgumentException("Invalid nested evaluation scope, configuration or score");
    }
}
