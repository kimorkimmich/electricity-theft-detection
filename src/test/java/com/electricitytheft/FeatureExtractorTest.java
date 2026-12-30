package com.electricitytheft;

import java.nio.file.Files;
import java.time.LocalDate;
import java.util.Arrays;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;
import static org.junit.Assert.*;

public class FeatureExtractorTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();

    private static double[] daily(double... v) {
        LocalDate[] dates = new LocalDate[v.length];
        int[] lag = new int[v.length];
        for (int i = 0; i < v.length; i++) {
            dates[i] = LocalDate.of(2024, 1, 1).plusDays(i);
            lag[i] = Math.max(-1, i - 7);
        }
        return FeatureExtractor.calculateFeatures(v, dates, lag, new int[v.length + 1]);
    }

    @Test
    public void independentLeapYearStepHasAllSeventeenExpectedValues() {
        // Jan 1 through Feb 29. Each half has eight weekend days. Of the 53 weekly
        // pairs, 23 are high-high, 7 high-low and 23 low-low. Only January uses energy.
        double[] values = new double[60];
        Arrays.fill(values, 0, 30, 4);
        assertArrayEquals(new double[]{2, 2, 0, 4, 2, 1, 2, 0, 0, 4, 0.5,
                -1800.0 / 17995, 23.0 / 30, 1, 1, 1, 30}, daily(values), 1e-12);
    }

    @Test
    public void constantDecimalAndZeroHaveNoArtificialVariation() {
        double[] v = new double[70];
        for (double value : new double[]{0, 0.1, 7}) {
            Arrays.fill(v, value);
            double[] f = daily(v);
            for (int i : new int[]{1, 5, 7, 11, 12, 14, 15, 16}) assertEquals(0, f[i], 0);
            assertEquals(value == 0 ? 1 : 0, f[10], 0);
        }
    }

    @Test
    public void preservesSmallAndAdjacentRepresentableDifferences() {
        double[] f = daily(0, 0, 0, 4e-30);
        assertEquals(Math.sqrt(3) * 1e-30, f[1], 1e-44);
        assertEquals(2 / Math.sqrt(3), f[7], 1e-14);
        double a = 0.1, b = Math.nextUp(a);
        var adjacent = daily(a, b, a, b, a, b, a, b, a, b);
        assertTrue(adjacent[1] > 0);
        assertEquals(0, adjacent[7], 0);
        assertEquals(-1, adjacent[12], 1e-14);
    }

    @Test
    public void constantLagSubsetsAreDegenerateEvenWhenHistoryVaries() {
        assertEquals(0, daily(0.1, 0.1, 0.1, 4, 5, 6, 7, 1, 2, 3)[12], 0);
        assertEquals(0, daily(1, 2, 3, 4, 5, 6, 7, 0.1, 0.1, 0.1)[12], 0);
    }

    @Test
    public void calendarDistanceUsesDatesInSourceOrderAndPreservesZeros() throws Exception {
        var fixture = new SyntheticDevelopment(tmp.newFolder().toPath());
        StringBuilder raw = new StringBuilder("CONS_NO,FLAG,1/5/2024,1/2/2024,1/1/2024,1/6/2024,12/31/2023\n");
        for (int i = 0; i < 10; i++) raw.append("C" + i + "," + i % 2 + ",8,,0,,\n");
        fixture.put("sgcc_development_raw.csv", raw.toString());
        var result = DataCleaner.clean(fixture.open());
        for (var file : java.util.List.of(result.cleaned, result.uncapped)) {
            var cells = Files.readAllLines(file).get(1).split(",");
            assertArrayEquals(new double[]{8, 2, 0, 8, 0},
                    Arrays.stream(cells).skip(2).mapToDouble(Double::parseDouble).toArray(), 0);
        }
    }

    @Test
    public void legacyInputsRemainReadableWithoutRelabellingOrMixingVersions() throws Exception {
        var fixture = new SyntheticDevelopment(tmp.newFolder().toPath());
        var variant = PreprocessingVariant.CAPPED;
        fixture.variant = "CAPPED";
        fixture.put(variant.legacyFeatureName(), SyntheticDevelopment.features());
        var access = fixture.open();
        assertEquals(10, XGBoostDataLoader.loadDevelopment(access).size());
        assertEquals(variant.legacyFeatureName(), access.experimentInputs().get("features"));
        fixture.put(variant.featureName(), SyntheticDevelopment.features());
        SyntheticDevelopment.rejects(fixture::open);
    }

    @Test
    public void rejectsNonfiniteOrUnrepresentableModelInputs() throws Exception {
        for (double x : new double[]{Double.NaN, Double.POSITIVE_INFINITY, Double.MAX_VALUE}) {
            try {
                daily(0, x);
                fail();
            } catch (IllegalArgumentException expected) {
                assertFalse(expected.getMessage().isBlank());
            }
        }
        var fixture = new SyntheticDevelopment(tmp.newFolder().toPath());
        for (String value : new String[]{"", "NaN", "Infinity", "1e100"}) {
            fixture.put(SyntheticDevelopment.FEATURES, SyntheticDevelopment.features().replace(",17\n", "," + value + "\n"));
            SyntheticDevelopment.rejects(() -> XGBoostDataLoader.loadDevelopment(fixture.open()));
        }
    }
}
