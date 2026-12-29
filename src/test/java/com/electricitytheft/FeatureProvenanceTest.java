package com.electricitytheft;

import static org.junit.Assert.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class FeatureProvenanceTest {
    @Rule public final TemporaryFolder temporary = new TemporaryFolder();

    @Test
    public void shouldRejectEmptyConsumerAndPermitCorrectedCleaningRun() throws Exception {
        var fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        String raw = "sgcc_development_raw.csv";
        fixture.put(raw, readings(4).replace("C0,0,2,4", "C0,0,,"));
        SyntheticDevelopment.rejects(() -> DataCleaner.clean(fixture.open()));
        fixture.put(raw, readings(4));
        var result = DataCleaner.clean(fixture.open());
        assertEquals(10, result.retainedRows);
        assertTrue(Files.isRegularFile(result.cleaned));
        assertTrue(Files.isRegularFile(result.uncapped));
    }

    @Test
    public void shouldNotPublishIncompleteFeaturesOrBlockRetry() throws Exception {
        var fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        var variant = PreprocessingVariant.CAPPED;
        fixture.put(variant.inputName(), readings(4).replace("C0,0,2,4\n", ""));
        SyntheticDevelopment.rejects(() -> FeatureExtractor.extract(fixture.open(), variant));
        assertFalse(Files.exists(fixture.root.resolve("generated").resolve(variant.featureName())));
        fixture.put(variant.inputName(), readings(4));
        assertTrue(Files.exists(FeatureExtractor.extract(fixture.open(), variant)));
    }

    @Test
    public void shouldPreserveConstantAndZeroSeriesForBothEntryPoints() throws Exception {
        for (var variant : PreprocessingVariant.values()) {
            var desktop = new SyntheticDevelopment(temporary.newFolder().toPath());
            var cli = new SyntheticDevelopment(temporary.newFolder().toPath());
            String csv = readings(2).replace("C0,0,2,2", "C0,0,0,0");
            desktop.put(variant.inputName(), csv);
            cli.put(variant.inputName(), csv);
            var a = FeatureExtractor.extract(desktop.open(), variant);
            var b = FeatureExtractor.extract(cli.open(),
                    PreprocessingVariant.fromArgs(new String[]{variant.name()}));
            assertEquals(-1L, Files.mismatch(a, b));
            assertEquals(0.0, Double.parseDouble(Files.readAllLines(a).get(1).split(",")[2]), 0);
            assertEquals(2.0, Double.parseDouble(Files.readAllLines(a).get(2).split(",")[2]), 0);
        }
    }

    @Test
    public void shouldCapOnlyTheExtremeVariant() throws Exception {
        var fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        StringBuilder raw = new StringBuilder("CONS_NO,FLAG");
        for (int d = 1; d <= 10; d++) raw.append(",1/").append(d).append("/2020");
        for (int i = 0; i < 10; i++) {
            raw.append("\nC").append(i).append(',').append(i % 2)
                    .append(",1".repeat(9)).append(",101");
        }
        fixture.put("sgcc_development_raw.csv", raw.toString());
        var output = DataCleaner.clean(fixture.open());
        assertEquals(10, output.outliersCapped);
        assertEquals(71, Double.parseDouble(Files.readAllLines(output.cleaned).get(1).split(",")[11]), 1e-8);
        assertEquals(101, Double.parseDouble(Files.readAllLines(output.uncapped).get(1).split(",")[11]), 0);
    }

    @Test
    public void shouldBindExplicitVariantToStagedFeatureFilename() throws Exception {
        for (var variant : PreprocessingVariant.values()) {
            var fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
            fixture.variant = variant.name();
            fixture.put(variant.featureName(), SyntheticDevelopment.features());
            assertEquals(10, XGBoostDataLoader.loadDevelopment(fixture.open()).size());
            fixture.put(SyntheticDevelopment.FEATURES, SyntheticDevelopment.features());
            SyntheticDevelopment.rejects(fixture::open);
        }
    }

    private static String readings(int secondDay) {
        StringBuilder csv = new StringBuilder("CONS_NO,FLAG,1/1/2020,1/2/2020\n");
        for (int i = 0; i < 10; i++) {
            csv.append("C").append(i).append(',').append(i % 2)
                    .append(",2,").append(secondDay).append('\n');
        }
        return csv.toString();
    }

    @Test
    public void shouldKeepVariantsSeparateAndPreserveExistingOutputs() throws Exception {
        SyntheticDevelopment fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        fixture.put("sgcc_development_capped.csv", readings(4));
        fixture.put("sgcc_development_uncapped.csv", readings(20));
        DevelopmentDataAccess access = fixture.open();
        Path capped = FeatureExtractor.extract(access, PreprocessingVariant.CAPPED);
        Path uncapped = FeatureExtractor.extract(access, PreprocessingVariant.UNCAPPED);
        assertEquals("sgcc_development_features_capped_v1.csv", capped.getFileName().toString());
        assertEquals("sgcc_development_features_uncapped_v1.csv", uncapped.getFileName().toString());
        List<String> original = Files.readAllLines(capped);
        assertEquals(11, original.size());
        assertEquals(17, XGBoostDataLoader.FEATURE_NAMES.length);
        assertEquals("CONS_NO,FLAG," + String.join(",", XGBoostDataLoader.FEATURE_NAMES), original.get(0));
        assertEquals(3.0, Double.parseDouble(original.get(1).split(",")[2]), 0.0);
        assertEquals(11.0, Double.parseDouble(Files.readAllLines(uncapped).get(1).split(",")[2]), 0.0);
        try {
            FeatureExtractor.extract(access, PreprocessingVariant.CAPPED);
            fail("An existing feature file must never be replaced");
        } catch (IOException expected) {
            assertEquals(original, Files.readAllLines(capped));
        }
    }

    @Test(expected = IllegalArgumentException.class)
    public void shouldRequireExplicitVariant() {
        PreprocessingVariant.fromArgs(new String[0]);
    }

    @Test(expected = IllegalArgumentException.class)
    public void shouldRejectHistoricalOutputOverride() {
        PreprocessingVariant.fromArgs(new String[]{"CAPPED", "sgcc_features.csv"});
    }

    @Test
    public void shouldRejectWrongConsumerEvenInSignedInput() throws Exception {
        SyntheticDevelopment fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        fixture.put("sgcc_development_capped.csv", readings(4).replace("C0,", "unknown,"));
        DevelopmentDataAccess access = fixture.open();
        try {
            FeatureExtractor.extract(access, PreprocessingVariant.CAPPED);
            fail("Foreign consumer accepted");
        } catch (IOException expected) {
            assertTrue(expected.getMessage().contains("frozen development split"));
        }
    }
}
