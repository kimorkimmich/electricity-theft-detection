package com.electricitytheft;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.nio.file.Files;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class XGBoostDataLoaderTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private SyntheticDevelopment f;

    @Before
    public void provision() throws Exception {
        f = new SyntheticDevelopment(tmp.newFolder("development").toPath());
        f.put(FEATURES, features());
        f.put(OOF, predictions());
    }

    @Test
    public void shouldLoadOnlyDevelopment() throws Exception {
        var rows = XGBoostDataLoader.loadDevelopment(f.open());
        assertEquals(10, rows.size());
        assertEquals(17, rows.get(0).features.length);
        for (int i = 0; i < 17; i++) assertEquals(i + 1, rows.get(0).features[i], 0.0f);
    }

    @Test
    public void shouldRejectDuplicate() throws Exception {
        f.put(FEATURES, features().replace("C1,", "C0,"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectUnknown() throws Exception {
        f.put(FEATURES, features().replace("C0,", "X0,"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectMissing() throws Exception {
        f.put(FEATURES, features().replaceFirst("C0,[^\\n]+\\n", ""));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectAdditional() throws Exception {
        f.put(FEATURES, features().concat("X9,1" + ",1".repeat(17) + "\n"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectLabelMismatch() throws Exception {
        f.put(FEATURES, features().replace("C0,0,", "C0,1,"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectMissingColumn() throws Exception {
        f.put(FEATURES, features().replace("MEAN,", ""));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectExtraColumn() throws Exception {
        f.put(FEATURES, features().replace("MEAN,", "EXTRA,MEAN,"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectWrongOrder() throws Exception {
        f.put(FEATURES, features().replace("MEAN,STD_DEV", "STD_DEV,MEAN"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }

    @Test
    public void shouldRejectInfinity() throws Exception {
        f.put(FEATURES, features().replace(",17", ",Infinity"));
        rejects(() -> XGBoostDataLoader.loadDevelopment(f.open()));
    }
}
