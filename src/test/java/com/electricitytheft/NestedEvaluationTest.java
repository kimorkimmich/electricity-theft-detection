package com.electricitytheft;

import java.util.*;
import org.junit.Test;
import static org.junit.Assert.*;
import static com.electricitytheft.NestedEvaluation.*;

public class NestedEvaluationTest {
    private static final Policy POLICY = new Policy(.4, 50, null);
    private static final List<String> CANDIDATES = List.of("reverse", "ordered");
    private static final List<Member> DATA = java.util.stream.IntStream.range(0, 20)
            .mapToObj(i -> new Member("S" + i, i / 4, i % 2)).toList();

    private static List<Score> predict(String candidate, List<Member> training, List<String> ids) {
        var result = new ArrayList<Score>();
        for (String id : ids) {
            int i = Integer.parseInt(id.substring(1));
            double value = switch (i % 4) {
                case 0 -> .1;
                case 1 -> .9;
                default -> .5;
            };
            result.add(new Score(id, candidate.equals("ordered") ? value : 1 - value));
        }
        Collections.reverse(result);
        return result;
    }

    @Test public void excludesOuterFoldAndRefitsOnlyLockedWinner() {
        var seen = new HashSet<String>();
        for (int fold = 0; fold < 5; fold++) {
            int outer = fold;
            var calls = new ArrayList<String>();
            var result = assess(DATA, outer, CANDIDATES, POLICY, (candidate, train, ids) -> {
                calls.add(candidate);
                assertEquals(4, ids.size());
                assertEquals(calls.size() == 9 ? 16 : 12, train.size());
                for (var member : train) {
                    assertNotEquals(outer, member.fold());
                    assertFalse(ids.contains(member.id()));
                }
                for (var m : DATA) if (ids.contains(m.id())) assertEquals(calls.size() == 9, m.fold() == outer);
                return predict(candidate, train, ids);
            });
            assertEquals(9, calls.size());
            assertEquals("ordered", calls.get(8));
            assertEquals("ordered", result.lock().candidate());
            assertEquals(5.0 / 6, result.lock().innerMeanAp(), 1e-14);
            assertEquals(2, result.counts().requestedK());
            assertEquals(3, result.counts().realizedK());
            assertEquals(.25, result.counts().workloadReduction(), 0);
            assertEquals(3, result.forwarded().size());
            for (var p : result.predictions()) {
                assertTrue(seen.add(p.consumerId()));
                assertEquals(outer, p.fold());
            }
        }
        assertEquals(20, seen.size());
    }

    @Test public void outerLabelMutationAndRowOrderCannotChangeLockOrEligibility() {
        var original = assess(DATA, 2, CANDIDATES, POLICY, NestedEvaluationTest::predict);
        var changed = DATA.reversed().stream().map(m -> m.fold() == 2
                ? new Member(m.id(), m.fold(), 1 - m.label()) : m).toList();
        var result = assess(changed, 2, CANDIDATES, POLICY, NestedEvaluationTest::predict);
        assertEquals(original.lock(), result.lock());
        assertEquals(original.forwarded(), result.forwarded());
        assertEquals(Set.of("S9", "S10", "S11"), result.forwarded());
    }

    @Test public void capacityCannotExcludeCutoffTies() {
        var result = assess(DATA, 0, CANDIDATES, new Policy(.4, 50, 2), NestedEvaluationTest::predict);
        assertFalse(result.feasible());
        assertTrue(result.forwarded().isEmpty());
        assertEquals(3, result.counts().realizedK());
        assertEquals(4, result.predictions().size());
    }

    @Test public void explicitZeroAndEmptyEligibilityHaveNoCutoff() {
        for (var policy : List.of(new Policy(.4, 0, null), new Policy(1, 50, null))) {
            var result = assess(DATA, 0, CANDIDATES, policy, NestedEvaluationTest::predict);
            assertNull(result.counts().cutoffScore());
            assertTrue(result.forwarded().isEmpty());
        }
    }

    @Test public void rejectsMisalignedOrInvalidScoresAtEitherBoundary() {
        for (int call : List.of(1, 9)) {
            for (String defect : List.of("short", "duplicate", "unknown", "nan", "range")) {
                int[] index = {0};
                try {
                    assess(DATA, 0, CANDIDATES, POLICY, (candidate, train, ids) -> {
                        var scores = predict(candidate, train, ids);
                        if (++index[0] == call) {
                            switch (defect) {
                                case "short" -> scores.removeFirst();
                                case "duplicate" -> scores.set(0, scores.get(1));
                                case "unknown" -> scores.set(0, new Score("alien", .5));
                                case "nan" -> scores.set(0, new Score(scores.getFirst().id(), Double.NaN));
                                case "range" -> scores.set(0, new Score(scores.getFirst().id(), 1.1));
                            }
                        }
                        return scores;
                    });
                    fail(defect);
                } catch (IllegalArgumentException expected) {
                    assertEquals(call, index[0]);
                }
            }
        }
    }
}
