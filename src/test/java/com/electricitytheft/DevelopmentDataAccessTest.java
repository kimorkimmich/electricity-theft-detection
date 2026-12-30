package com.electricitytheft;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.nio.file.Files;
import java.io.IOException;
import java.nio.file.Path;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class DevelopmentDataAccessTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private SyntheticDevelopment f;

    @Before
    public void provision() throws Exception {
        f = new SyntheticDevelopment(tmp.newFolder("development").toPath());
        f.put(FEATURES, features());
        f.put(OOF, predictions());
    }

    @Test
    public void shouldAcceptVerifiedDevelopmentPath() throws Exception {
        try (var reader = f.open().verifyInput(f.root.resolve(FEATURES)).reader()) {
            assertEquals(features().lines().toList(), reader.lines().toList());
        }
    }

    @Test
    public void shouldRejectLegacyInputs() throws Exception {
        for (String name : new String[]{"sgcc_features.csv", "sgcc_split_assignments.csv", "data set.csv"}) {
            rejects(() -> f.open().input(name));
        }
    }

    @Test
    public void shouldRejectTraversal() throws Exception {
        rejects(() -> f.open().verifyInput(f.root.resolve("elsewhere/../" + FEATURES)));
        rejects(() -> f.open().output("../replacement.csv"));
    }

    @Test
    public void shouldFailWithoutPin() throws Exception {
        rejects(() -> new DevelopmentDataAccess(f.root, null, 10));
    }

    @Test
    public void shouldFailWithoutDirectory() throws Exception {
        rejects(() -> new DevelopmentDataAccess(f.root.resolve("absent"), f.pin, 10));
    }

    @Test
    public void shouldFailWithoutManifest() throws Exception {
        Files.delete(f.root.resolve(DevelopmentDataAccess.MANIFEST));
        rejects(f::open);
    }

    @Test
    public void shouldRejectModifiedManifest() throws Exception {
        Files.writeString(f.root.resolve(DevelopmentDataAccess.MANIFEST), "{}");
        rejects(f::open);
    }

    @Test
    public void shouldRejectChangedAssignments() throws Exception {
        Files.writeString(f.root.resolve(ASSIGN), assignments().replace("development,0", "development,1"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectChangedFeatures() throws Exception {
        Files.writeString(f.root.resolve(FEATURES), features().replace(",17", ",18"));
        rejects(() -> f.open().features());
    }

    @Test
    public void shouldNotFallback() throws Exception {
        Files.move(f.root.resolve(FEATURES), f.root.resolve("sgcc_features.csv"));
        rejects(() -> f.open().features());
    }

    @Test
    public void shouldRejectLinkedOrUnapprovedInput() throws Exception {
        Path link = f.root.resolve("sgcc_development_raw.csv");
        f.put("sgcc_development_raw.csv", features());
        Files.delete(link);
        try {
            Files.createSymbolicLink(link, f.root.resolve(FEATURES));
        } catch (IOException | UnsupportedOperationException denied) {
            // On Windows without link privileges also exercise redirection via an unapproved path.
            rejects(() -> f.open().verifyInput(tmp.getRoot().toPath().resolve(FEATURES)));
            return;
        }
        rejects(() -> f.open().input("sgcc_development_raw.csv"));
    }

    @Test
    public void shouldKeepRunsSeparate() throws Exception {
        var access = f.open();
        assertFalse(access.newRun("trial").equals(access.newRun("trial")));
        Files.writeString(access.output("existing.csv"), "sentinel");
        rejects(() -> access.output("existing.csv"));
    }
}
