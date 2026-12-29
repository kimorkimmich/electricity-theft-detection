package com.electricitytheft;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.nio.file.Files;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class PredictionIntegrityTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private SyntheticDevelopment f;

    @Test
    public void shouldRejectRepinnedManifestWithStaleOofLineage() throws Exception {
        for (String field : new String[]{"oofFeatureSha256", "oofAssignmentSha256"}) {
            f.put(OOF, predictions());
            var path = f.root.resolve(DevelopmentDataAccess.MANIFEST);
            var mapper = new com.fasterxml.jackson.databind.ObjectMapper();
            var doc = (com.fasterxml.jackson.databind.node.ObjectNode) mapper.readTree(Files.readAllBytes(path));
            doc.put(field, "0".repeat(64));
            f.pin = hash(Files.write(path, mapper.writeValueAsBytes(doc)));
            rejects(f::open);
        }
    }

    @Before
    public void provision() throws Exception {
        f = new SyntheticDevelopment(tmp.newFolder("development").toPath());
        f.put(FEATURES, features());
        f.put(OOF, predictions());
    }

    @Test
    public void shouldReconcileCompleteCohort() throws Exception {
        assertEquals(10, XGBoostDataLoader.loadPredictions(f.open()).size());
    }

    @Test
    public void shouldRejectWrongPredictionFingerprint() throws Exception {
        Files.writeString(f.root.resolve(OOF), predictions().replace("0.25", "0.90"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectDuplicate() throws Exception {
        f.put(OOF, predictions().replace("C1,", "C0,"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectUnknown() throws Exception {
        f.put(OOF, predictions().replace("C0,", "X0,"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectMissing() throws Exception {
        f.put(OOF, predictions().replace("C0,0,0,0.25\n", ""));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectWrongLabel() throws Exception {
        f.put(OOF, predictions().replace("C0,0,0,", "C0,0,1,"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectWrongFold() throws Exception {
        f.put(OOF, predictions().replace("C0,0,0,", "C0,1,0,"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectInvalidScore() throws Exception {
        f.put(OOF, predictions().replace("0.25", "1.1"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }

    @Test
    public void shouldRejectNonFinite() throws Exception {
        f.put(OOF, predictions().replace("0.25", "NaN"));
        rejects(() -> XGBoostDataLoader.loadPredictions(f.open()));
    }
}
