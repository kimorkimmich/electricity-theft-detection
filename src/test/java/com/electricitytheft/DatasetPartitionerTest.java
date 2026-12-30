package com.electricitytheft;

import static com.electricitytheft.SyntheticDevelopment.*;
import static org.junit.Assert.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

public class DatasetPartitionerTest {
    @Rule public TemporaryFolder temporary = new TemporaryFolder();
    private static final String SPLIT = assignments() + "H,1,test,\n";
    private static final String HEADER = "1/1/2020,1/2/2020,CONS_NO,FLAG\n";

    private String raw() {
        StringBuilder rows = new StringBuilder(HEADER + "99,1,H,1\n,,excluded,0\n");
        for (int i = 9; i >= 0; i--) rows.append(i + ",,C" + i + "," + i % 2 + "\n");
        return rows.toString();
    }

    private Path inputs(String data, String split) throws IOException {
        Path root = temporary.newFolder().toPath().toRealPath();
        Files.writeString(root.resolve(DatasetPartitioner.RAW), data);
        Files.writeString(root.resolve(DatasetPartitioner.SPLIT), split);
        return root;
    }

    private DatasetPartitioner.Source source(Path root) throws IOException {
        Path expected = Files.writeString(temporary.newFile().toPath(), assignments().replace("\n", "\r\n"));
        return new DatasetPartitioner.Source(10, 1, 1, hash(root.resolve(DatasetPartitioner.RAW)),
                hash(root.resolve(DatasetPartitioner.SPLIT)), hash(expected));
    }

    private DevelopmentDataAccess prepare(Path root, PreprocessingVariant variant) throws IOException {
        String pin = DatasetPartitioner.prepare(root, source(root), variant);
        return new DevelopmentDataAccess(root.resolve("isolated/development"), pin, 10);
    }

    @Test
    public void preservesCoverageLabelsOrderAndFolds() throws IOException {
        Path root = inputs(raw(), SPLIT);
        var access = prepare(root, PreprocessingVariant.CAPPED);
        assertEquals(List.of(HEADER.strip(), "99,1,H,1"),
                Files.readAllLines(root.resolve("isolated/holdout/sgcc_holdout_raw.csv")));
        assertEquals(List.of("CONS_NO,FLAG,SPLIT,CV_FOLD", "H,1,test,"),
                Files.readAllLines(root.resolve("isolated/holdout/sgcc_holdout_assignments.csv")));
        try (var reader = access.input(DatasetPartitioner.DEV_RAW).reader()) {
            assertEquals(raw().replace("99,1,H,1\n,,excluded,0\n", "").lines().toList(), reader.lines().toList());
        }
        assertEquals(10, XGBoostDataLoader.loadDevelopment(access).size());
        for (int i = 0; i < 10; i++) {
            assertEquals(new DevelopmentDataAccess.Assignment(i % 2, i / 2), access.assignments().get("C" + i));
        }
        rejects(() -> access.verifyInput(root.resolve("isolated/holdout/sgcc_holdout_raw.csv")));
        rejects(() -> prepare(root, PreprocessingVariant.UNCAPPED));
        assertEquals(raw(), Files.readString(root.resolve(DatasetPartitioner.RAW)));
        assertEquals(SPLIT, Files.readString(root.resolve(DatasetPartitioner.SPLIT)));
    }

    @Test
    public void reproducibleWithoutHoldoutInfluence() throws IOException {
        for (var variant : PreprocessingVariant.values()) {
            Path a = inputs(raw(), SPLIT);
            Path b = inputs(raw(), SPLIT);
            assertEquals(DatasetPartitioner.prepare(a, source(a), variant),
                    DatasetPartitioner.prepare(b, source(b), variant));
            var changed = prepare(inputs(raw().replace("99,", "999999,"), SPLIT), variant);
            for (String name : List.of(ASSIGN, DatasetPartitioner.DEV_RAW, variant.featureName(),
                    PreprocessingVariant.CAPPED.inputName(), PreprocessingVariant.UNCAPPED.inputName())) {
                try (var reader = changed.input(name).reader()) {
                    assertEquals(Files.readAllLines(a.resolve("isolated/development").resolve(name)), reader.lines().toList());
                }
            }
            assertEquals(-1L, Files.mismatch(a.resolve("isolated/holdout/sgcc_holdout_raw.csv"),
                    b.resolve("isolated/holdout/sgcc_holdout_raw.csv")));
        }
    }

    private void refuse(String data, String split) throws IOException {
        Path root = inputs(data, split);
        var expected = source(root);
        rejects(() -> DatasetPartitioner.prepare(root, expected, PreprocessingVariant.CAPPED));
        assertFalse(Files.exists(root.resolve("isolated")));
    }

    @Test
    public void rejectsBadAssignmentsAndFoldDrift() throws IOException {
        for (String split : List.of(assignments(), SPLIT.replace("H,", "C0,"),
                SPLIT.replace("test,", "test,1"), SPLIT.replace("test", "other"),
                SPLIT.replace("C0,0,development,0", "C0,0,development,1"),
                SPLIT.replace("C1,", ","), SPLIT + "H,1,test,\n")) {
            refuse(raw(), split);
        }
    }

    @Test
    public void rejectsInvalidRawOrIncompleteCoverage() throws IOException {
        for (String data : List.of("", raw().replace("H,1", "H,0"), raw().replace("C0", "C1"),
                raw().replace("C0", ""), raw().replace("C0", "unknown"), raw().replace("99,1,H,1\n", ""),
                raw().replace("99,1", ","), raw().replace("99", "NaN"), raw().replace("99,", ""),
                raw().replace("1/1/", "1/2/"), raw() + ",,extra,0\n")) {
            refuse(data, SPLIT);
        }
    }

    @Test
    public void rejectsMissingOrChangedInputsBeforeWriting() throws IOException {
        Path root = inputs(raw(), SPLIT);
        var expected = source(root);
        Files.writeString(root.resolve(DatasetPartitioner.SPLIT), SPLIT.replace("C0", "X0"));
        rejects(() -> DatasetPartitioner.prepare(root, expected, PreprocessingVariant.CAPPED));
        Files.delete(root.resolve(DatasetPartitioner.RAW));
        rejects(() -> DatasetPartitioner.prepare(root, expected, PreprocessingVariant.CAPPED));
        assertEquals(1, root.toFile().list().length);
    }

    @Test
    public void rejectsMixedPinnedReadingsBeforePreviewOrCleaning() throws IOException {
        var fixture = new SyntheticDevelopment(temporary.newFolder().toPath());
        for (String name : List.of(DatasetPartitioner.DEV_RAW, PreprocessingVariant.CAPPED.inputName(),
                PreprocessingVariant.UNCAPPED.inputName())) {
            fixture.put(name, raw().replace(",,excluded,0\n", ""));
            rejects(() -> fixture.open().verifyInput(fixture.root.resolve(name)));
        }
    }
}
