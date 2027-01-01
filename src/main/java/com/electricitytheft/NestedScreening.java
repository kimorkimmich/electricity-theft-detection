package com.electricitytheft;

import java.util.*;
import com.electricitytheft.XGBoostDataLoader.Prediction;

/** Search on inner OOF scores only. Every rank operation is local to its validation fold. */
final class NestedScreening {
    static final List<Integer> TARGETS = List.of(80, 85, 90, 95, 98);
    enum Family { THRESHOLD_SURVIVORS, THRESHOLD_POPULATION, DIRECT_POPULATION, THRESHOLD_ONLY }
    record Rule(Family family, double threshold, int percent) {
        Rule {
            if (!(threshold >= 0 && threshold <= 1) || percent < 0 || percent > 100
                    || (family == Family.DIRECT_POPULATION && threshold != 0)
                    || (family == Family.THRESHOLD_ONLY && percent != 100)) {
                throw new IllegalArgumentException("Invalid screening rule");
            }
        }
    }
    record Metrics(int population, int positives, int survivors, int thresholdHits, int requestedK,
                   int realizedK, int additionalTies, int hits, int permanentMisses, double recall,
                   Double conditionalRecall, Double precision, Double lift, double reduction) {}
    record Batch(int fold, Metrics metrics, Double cutoff, String status) {}
    record Point(Rule rule, Metrics pooled, double worstRecall) {}
    record Choice(Family family, int targetPercent, String status, Point selected, List<Batch> inner) {}
    record Search(List<Choice> locks, Map<String, List<Point>> frontiers, int tested, int overCapacity) {}
    record Outcome(Family family, int targetPercent, String status, Batch assessed, Boolean targetMet) {}


    private static Metrics metrics(int n, int p, int survivors, int eligibleHits,
                                   int requested, int realized, int extra, int hits) {
        Double precision = realized == 0 ? null : (double) hits / realized;
        return new Metrics(n, p, survivors, eligibleHits, requested, realized, extra, hits, p - hits,
                (double) hits / p, eligibleHits == 0 ? null : (double) hits / eligibleHits,
                precision, precision == null ? null : precision * n / p, 1.0 - (double) realized / n);
    }

    static Metrics pool(List<Batch> batches) {
        int n = 0, p = 0, s = 0, u = 0, k = 0, r = 0, extra = 0, hits = 0;
        for (Batch b : batches) {
            var m = b.metrics();
            n += m.population();
            p += m.positives();
            s += m.survivors();
            u += m.thresholdHits();
            k += m.requestedK();
            r += m.realizedK();
            extra += m.additionalTies();
            hits += m.hits();
        }
        return metrics(n, p, s, u, k, r, extra, hits);
    }

    // Prefix counts make each trial independent of N except for cutoff lookup.
    static final class Ranking {
        final List<Prediction> rows;
        final int[] hits;
        final int fold;

        Ranking(List<Prediction> predictions) {
            rows = predictions.stream().sorted(PredictionMetrics.ORDER).toList();
            fold = rows.getFirst().fold();
            hits = new int[rows.size() + 1];
            for (int i = 0; i < rows.size(); i++) {
                var row = rows.get(i);
                if (row.fold() != fold || !(row.score() >= 0 && row.score() <= 1)) {
                    throw new IllegalArgumentException("Expected one finite scored fold");
                }
                hits[i + 1] = hits[i] + row.label();
            }
            if (hits[rows.size()] == 0) throw new IllegalArgumentException("Recall needs positive support");
        }

        int atLeast(double threshold) {
            int lo = 0, hi = rows.size();
            while (lo < hi) {
                int mid = (lo + hi) >>> 1;
                if (rows.get(mid).score() >= threshold) lo = mid + 1;
                else hi = mid;
            }
            return lo;
        }

        Batch apply(Rule rule, Integer capacity) {
            int n = rows.size(), eligible = atLeast(rule.threshold());
            int requested = switch (rule.family()) {
                case THRESHOLD_ONLY -> eligible;
                case THRESHOLD_SURVIVORS -> (int) Math.ceil(eligible * rule.percent() / 100.0);
                default -> rule.percent() == 0 ? 0 : Math.max(1, (int) Math.round(n * (rule.percent() / 100.0)));
            };
            int k = Math.min(eligible, requested);
            Double cutoff = k == 0 ? null : rows.get(k - 1).score();
            int realized = cutoff == null ? 0 : atLeast(cutoff);
            var m = metrics(n, hits[n], eligible, hits[eligible], requested, realized, realized - k, hits[realized]);
            return new Batch(fold, m, cutoff, capacity != null && realized > capacity ? "INFEASIBLE" : "SELECTED");
        }
    }

    private static final class Frontier {
        final TreeMap<Integer, Point> byCount = new TreeMap<>();

        void add(Point point) {
            int count = point.pooled().realizedK();
            var old = byCount.get(count);
            if (old == null || point.pooled().hits() > old.pooled().hits()
                    || point.pooled().hits() == old.pooled().hits() && point.worstRecall() > old.worstRecall()) {
                byCount.put(count, point);
            }
        }

        List<Point> efficient() {
            var result = new ArrayList<Point>();
            int best = -1;
            for (Point p : byCount.values()) {
                if (p.pooled().hits() > best) {
                    result.add(p);
                    best = p.pooled().hits();
                }
            }
            return List.copyOf(result);
        }
    }

    private final List<Ranking> folds;
    private final Integer capacity;
    private final Map<Family, Frontier> families = new EnumMap<>(Family.class);
    private int tested, conflicts;

    private NestedScreening(List<List<Prediction>> inner, Integer capacity) {
        this.capacity = capacity;
        folds = inner.stream().map(Ranking::new).toList();
        if (folds.size() != 4 || folds.stream().map(r -> r.fold).distinct().count() != 4
                || capacity != null && capacity < 0) throw new IllegalArgumentException("Invalid inner scopes");
        for (Family f : Family.values()) families.put(f, new Frontier());
    }

    private List<Batch> evaluate(Rule rule) {
        return folds.stream().map(f -> f.apply(rule, capacity)).toList();
    }

    private void consider(Rule rule) {
        tested++;
        var results = evaluate(rule);
        if (results.stream().anyMatch(b -> b.status().equals("INFEASIBLE"))) {
            conflicts++;
            return;
        }
        double worst = results.stream().mapToDouble(b -> b.metrics().recall()).min().orElseThrow();
        families.get(rule.family()).add(new Point(rule, pool(results), worst));
    }

    static Search search(List<List<Prediction>> inner, Integer capacity) {
        var optimizer = new NestedScreening(inner, capacity);
        var scores = inner.stream().flatMap(List::stream).mapToDouble(Prediction::score).sorted().toArray();
        var knots = new TreeSet<Double>(Comparator.reverseOrder());
        knots.add(0.0);
        for (int i = 0; i <= 100; i++) knots.add(scores[i * (scores.length - 1) / 100]);
        for (int i = scores.length - 1; i >= 0; i--) {
            if (i == scores.length - 1 || scores[i] != scores[i + 1]) {
                optimizer.consider(new Rule(Family.THRESHOLD_ONLY, scores[i], 100));
            }
        }
        if (scores[0] > 0) optimizer.consider(new Rule(Family.THRESHOLD_ONLY, 0, 100));
        for (int p = 1; p <= 100; p++) {
            optimizer.consider(new Rule(Family.DIRECT_POPULATION, 0, p));
            for (double t : knots) {
                optimizer.consider(new Rule(Family.THRESHOLD_SURVIVORS, t, p));
                optimizer.consider(new Rule(Family.THRESHOLD_POPULATION, t, p));
            }
        }
        var fronts = new TreeMap<String, List<Point>>();
        var combined = new Frontier();
        var choices = new ArrayList<Choice>();
        for (Family family : Family.values()) {
            var points = optimizer.families.get(family).efficient();
            fronts.put(family.name(), points);
            points.forEach(combined::add);
            for (int target : TARGETS) {
                var best = points.stream().filter(p -> 100L * p.pooled().hits() >= (long) target * p.pooled().positives())
                        .findFirst().orElse(null);
                choices.add(new Choice(family, target, best == null ? "INFEASIBLE" : "SELECTED",
                        best, best == null ? List.of() : optimizer.evaluate(best.rule())));
            }
        }
        fronts.put("ALL", combined.efficient());
        return new Search(List.copyOf(choices), Map.copyOf(fronts), optimizer.tested, optimizer.conflicts);
    }

    static List<Outcome> assess(Search search, List<Prediction> outer, Integer capacity) {
        var rank = new Ranking(outer);
        return search.locks().stream().map(c -> {
            if (c.selected() == null) return new Outcome(c.family(), c.targetPercent(), "INFEASIBLE", null, null);
            var batch = rank.apply(c.selected().rule(), capacity);
            var m = batch.metrics();
            return new Outcome(c.family(), c.targetPercent(), batch.status(), batch,
                    100L * m.hits() >= (long) c.targetPercent() * m.positives());
        }).toList();
    }
}
