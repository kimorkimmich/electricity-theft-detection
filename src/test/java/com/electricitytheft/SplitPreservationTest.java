package com.electricitytheft;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class SplitPreservationTest {
    @Rule public TemporaryFolder tmp = new TemporaryFolder();
    private SyntheticDevelopment f;

    @Before
    public void provision() throws Exception {
        f = new SyntheticDevelopment(tmp.newFolder("development").toPath());
        f.put(FEATURES, features());
        f.put(OOF, predictions());
    }

    @Test
    public void shouldDisableRegeneration() throws Exception {
        Path target = f.root.resolve(ASSIGN);
        try {
            StratifiedFiveFoldSplitter.main(new String[]{target.toString()});
            fail("Splitter was enabled");
        } catch (UnsupportedOperationException expected) {
            assertEquals(assignments(), Files.readString(target));
        }
    }

    @Test
    public void shouldPreserveEveryFold() throws Exception {
        var map = f.open().assignments();
        for (int i = 0; i < 10; i++) {
            assertEquals(i / 2, map.get("C" + i).fold());
        }
    }

    @Test
    public void shouldAcceptReorderedTrustedMembership() throws Exception {
        var before = f.open().assignments();
        f.put(ASSIGN, assignments().replace("C0,0,development,0\n", "") + "C0,0,development,0\n");
        assertEquals(before, f.open().assignments());
    }

    @Test
    public void shouldRejectProductionCountMismatch() throws Exception {
        rejects(() -> new DevelopmentDataAccess(f.root, f.pin, 36012));
    }

    @Test
    public void shouldRejectDuplicate() throws Exception {
        f.put(ASSIGN, assignments().replace("C1,", "C0,"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectMissing() throws Exception {
        f.put(ASSIGN, assignments().replace("C0,0,development,0\n", ""));
        rejects(f::open);
    }

    @Test
    public void shouldRejectNonDevelopment() throws Exception {
        f.put(ASSIGN, assignments().replace("development", "test"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectInvalidLabel() throws Exception {
        f.put(ASSIGN, assignments().replace("C0,0,", "C0,2,"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectInvalidFold() throws Exception {
        f.put(ASSIGN, assignments().replace("development,0", "development,5"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectMissingClass() throws Exception {
        f.put(ASSIGN, assignments().replace("C1,1,", "C1,0,"));
        rejects(f::open);
    }

    @Test
    public void shouldRejectMultipleFolds() throws Exception {
        f.put(ASSIGN, assignments().replace("C3,", "C0,"));
        rejects(f::open);
    }
}
