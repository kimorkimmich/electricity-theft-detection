package com.electricitytheft;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.concurrent.Executors;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

public class VerifiedInputTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private SyntheticDevelopment fixture;

    @Before
    public void createDevelopment() throws IOException {
        fixture = new SyntheticDevelopment(tmp.newFolder("development").toPath());
        fixture.put(FEATURES, features());
        fixture.put(OOF, predictions());
    }

    @Test
    public void productionCannotAdoptCallerReplacementPin() throws Exception {
        assertEquals("0b50901bae63f81c545b29f647c7583de2d565edb516151f709558c9ee079162", DevelopmentDataAccess.PHASE_1C_PIN);
        try {
            new DevelopmentDataAccess(fixture.root, fixture.pin, 36_012);
            fail("Accepted a replacement trust root");
        } catch (IOException expected) {
            assertTrue(expected.getMessage().contains("Phase 1C"));
        }
        rejects(() -> DevelopmentDataAccess.staging(fixture.root, fixture.pin, 10));
    }

    @Test
    public void rejectsChangedManifestAndRepinnedFeaturesOnExistingAccess() throws Exception {
        var access = fixture.open();
        String prior = fixture.pin;
        fixture.put(FEATURES, features().replace(",17", ",18"));
        rejects(access::features);
        rejects(() -> new DevelopmentDataAccess(fixture.root, prior, 10));
    }

    @Test
    public void concurrentReplacementCannotChangeBytesBetweenValidationAndConsumption() throws Exception {
        var access = fixture.open();
        var snapshot = access.features();
        Path data = fixture.root.resolve(FEATURES);
        var originalTime = Files.getLastModifiedTime(data);
        try (var reader = snapshot.reader(); var executor = Executors.newSingleThreadExecutor()) {
            String header = reader.readLine();
            executor.submit(() -> {
                Path replacement = fixture.root.resolve("replacement");
                Files.writeString(replacement, features().replace(",17", ",18"));
                Files.setLastModifiedTime(replacement, originalTime);
                Files.move(replacement, data, StandardCopyOption.REPLACE_EXISTING);
                return null;
            }).get();
            assertEquals(features().lines().findFirst().orElseThrow(), header);
            assertEquals(features().lines().skip(1).toList(), reader.lines().toList());
        }
        try (var freshReaderFromSnapshot = snapshot.reader()) {
            assertEquals(features().lines().toList(), freshReaderFromSnapshot.lines().toList());
        }
        rejects(access::features);
        rejects(() -> XGBoostDataLoader.loadDevelopment(access));
    }

    @Test
    public void cachedPredictionsAndAssignmentsCannotBeChangedByLaterWrites() throws Exception {
        var access = fixture.open();
        var snapshot = access.predictions();
        Files.writeString(fixture.root.resolve(OOF), predictions().replace("0.25", "0.75"));
        Files.writeString(fixture.root.resolve(ASSIGN), assignments().replace("C0,0", "C0,1"));
        assertEquals(0, access.assignments().get("C0").label());
        assertEquals(0.25, XGBoostDataLoader.readPredictions(access, snapshot.reader()).getFirst().score(), 0);
        rejects(access::predictions);
        rejects(fixture::open);
    }

    @Test
    public void rejectsHardLinkedInputEvenWhenContentsMatch() throws Exception {
        var access = fixture.open();
        Files.createLink(fixture.root.resolve("alias"), fixture.root.resolve(FEATURES));
        rejects(access::features);
    }

    @Test
    public void refusesTruncatedAndOversizedFilesBeforeParsing() throws Exception {
        var access = fixture.open();
        Path file = fixture.root.resolve(FEATURES);
        Files.writeString(file, "");
        rejects(access::features);
        // Exercise the smaller manifest limit without creating a huge file.
        Files.writeString(fixture.root.resolve(DevelopmentDataAccess.MANIFEST), "x".repeat(1024 * 1024 + 1));
        rejects(fixture::open);
    }

    @Test
    public void refusesOpenWindowsWriterOrModifiedContentsOnOtherSystems() throws Exception {
        var access = fixture.open();
        try (var writer = Files.newOutputStream(fixture.root.resolve(FEATURES), StandardOpenOption.WRITE)) {
            if (java.io.File.separatorChar != '\\') writer.write('X');
            rejects(access::features);
        }
    }

    @Test
    public void stagingCannotAuthorizeAnExperiment() throws Exception {
        var staging = new SyntheticDevelopment(tmp.newFolder(".preparation-fixture", "pending", "development").toPath());
        staging.variant = "CAPPED";
        staging.put(PreprocessingVariant.CAPPED.featureName(), features());
        var access = DevelopmentDataAccess.staging(staging.root, staging.pin, 10);
        rejects(access::experimentInputs);
    }
}
