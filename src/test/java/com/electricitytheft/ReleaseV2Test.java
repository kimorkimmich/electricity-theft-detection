package com.electricitytheft;

import java.io.*;
import java.util.*;
import org.junit.Test;
import static org.junit.Assert.*;

public class ReleaseV2Test {
    private static final Map<String, DevelopmentDataAccess.Assignment> ONE =
            Map.of("A", new DevelopmentDataAccess.Assignment(1, 0));

    interface Action { void run() throws IOException; }

    private static void reject(Action action) {
        try {
            action.run();
            fail("Unapproved input accepted");
        } catch (IOException expected) {
            // fail closed
        }
    }

    @Test public void requiresMatchingExplicitReleaseAndPin() throws IOException {
        String old = DevelopmentDataAccess.PHASE_1C_PIN;
        assertNull(DevelopmentDataAccess.selection("V1", old));
        for (var v : PreprocessingVariant.values()) {
            assertEquals(v, DevelopmentDataAccess.selection("V2_" + v, ReleaseV2.PIN));
            reject(() -> DevelopmentDataAccess.selection("V2_" + v, old));
        }
        reject(() -> DevelopmentDataAccess.selection("", old));
        reject(() -> DevelopmentDataAccess.selection("V2", ReleaseV2.PIN));
        reject(() -> DevelopmentDataAccess.selection("V1", ReleaseV2.PIN));
        reject(() -> DevelopmentDataAccess.selection("V2_CAPPED", null));
    }

    @Test public void rejectsWrongSchemaDuplicateLabelOrNonfiniteFeature() throws IOException {
        String header = "CONS_NO,FLAG," + String.join(",", XGBoostDataLoader.FEATURE_NAMES) + "\n";
        String row = "A,1," + "1,".repeat(16) + "0\n";
        ReleaseV2.verifyMatrix(new StringReader(header + row), ONE, true);
        for (String bad : List.of(header, header + row + row, header + row.replace("A", "B"),
                header + row.replace("A,1", "A,0"), header.replace("MEAN", "FLAG") + row,
                header + row.replace("0", "NaN"), header + row.replace("0", "1e60"))) {
            reject(() -> ReleaseV2.verifyMatrix(new StringReader(bad), ONE, true));
        }
    }

    @Test public void requiresFullDailyGridAndNonnegativeReadings() throws IOException {
        String matrix = "CONS_NO,FLAG," + String.join(",", ReleaseV2.DAYS) + "\nA,1," + "0,".repeat(1034) + "1\n";
        ReleaseV2.verifyMatrix(new StringReader(matrix), ONE, false);
        reject(() -> ReleaseV2.verifyMatrix(new StringReader(matrix.replace("9/18/2016", "9/19/2016")), ONE, false));
        reject(() -> ReleaseV2.verifyMatrix(new StringReader(matrix.replace("A,1,0", "A,1,-1")), ONE, false));
    }

    @Test public void validatesMaskAgainstRawIncludingZeroInvalidMissingAndAbsent() throws IOException {
        var dates = new ArrayList<>(ReleaseV2.DAYS);
        int gap = dates.indexOf("9/18/2016");
        dates.remove(gap);
        String raw = "CONS_NO,FLAG," + String.join(",", dates) + "\nA,1,0,,-1" + ",1".repeat(1031) + "\n";
        String mask = "CONS_NO,MASK\nA,OMI" + "O".repeat(gap - 3) + "G" + "O".repeat(1034 - gap);
        ReleaseV2.verifyMasks(new StringReader(mask), new StringReader(raw), ONE);
        for (String bad : List.of(mask.replace("G", "M"), mask.replace("OMI", "OOI"),
                mask.replace("OMI", "MMI"), mask.replace("OMI", "OMM"), mask.substring(0, mask.length()-1))) {
            reject(() -> ReleaseV2.verifyMasks(new StringReader(bad), new StringReader(raw), ONE));
        }
    }
}
