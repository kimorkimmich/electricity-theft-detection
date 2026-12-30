# Phase 1C preparation and access

## Approval boundary

Run only after approval of the physical partition and the active feature variant.
From the repository root in PowerShell with JDK 27, choose exactly one command.

```powershell
& 'C:\Program Files\apache-maven-3.9.16\bin\mvn.cmd' compile exec:java "-Dexec.mainClass=com.electricitytheft.DatasetPartitioner" "-Dexec.args=CAPPED"
```

```powershell
& 'C:\Program Files\apache-maven-3.9.16\bin\mvn.cmd' compile exec:java "-Dexec.mainClass=com.electricitytheft.DatasetPartitioner" "-Dexec.args=UNCAPPED"
```

Both produce both cleaned series. Only the named variant is activated for the 17-feature
table. No default variant or historical feature provenance is inferred. The GUI and CLI
can extract either variant into generated outputs, which are never automatically trusted.
Reserve several GB of private space including cleaning logs and staging copies.

## Audited contract

DatasetPartitioner.ORIGINAL fixes the SHA-256 digests of the following two inputs
and the canonical development assignment CSV (original order, UTF-8, CRLF).
Reformatting or replacing either input requires a new provenance review.

- `dataset/data set.csv` contains 42,372 unique IDs and 1,034 date columns.
  Five IDs outside the split have completely empty readings. Only these exclusions
  are permitted by the pinned input and count checks.
- `dataset/sgcc_split_assignments.csv` has 42,367 unique IDs with matching labels.
  Development folds 0 through 4 contain 7,203, 7,203, 7,202, 7,202 and 7,202 rows.
  The remaining 6,355 assignments use literal `test` with an empty fold.

The offline utility routes by ID, preserves raw column order and values, and checks
coverage before invoking the cleaner. CSV quoting, BOM and record separators may
be normalized. No random split, model fitting or holdout scoring occurs.

```text
dataset/
  .preparation-<unique>/cleaning-audit/    private development logs and cleaner products
  isolated/
    development/
      development_manifest.json
      sgcc_development_assignments.csv
      sgcc_development_raw.csv
      sgcc_development_capped.csv
      sgcc_development_uncapped.csv
      sgcc_development_features_<variant>_v1.csv
      generated/                           created on demand
    holdout/
      sgcc_holdout_assignments.csv
      sgcc_holdout_raw.csv
```

The utility stages under a fresh private preparation directory and moves both
partitions together after rechecking source hashes and loading the feature table
through XGBoostDataLoader. An existing isolated directory blocks publication.
Interrupted runs can leave sensitive pending files. Keep the entire preparation
area private. Cleaning reports contain staging paths from before publication.

## Development

The layout above describes the issued Phase 1C release. R1 generates separate
v2 features. R2 still admits only the independently recorded Phase 1C manifest
in normal development. The caller must supply the matching external pin.
Provisioning never rotates that approval. A future release requires separate
review of its provenance, digest and code change before it can be used.

Capture the printed manifest digest at preparation time in a separate trusted
record. Supply it as `-Dpowerguard.development.manifestSha256=<trusted digest>`
to the development JVM or Maven exec:java invocation. Never self-pin from a
working copy. Restrict original, legacy, staging and holdout files to preparation
or authorized final evaluation accounts using filesystem permissions. Give the
development process read-only provisioned inputs and write access to generated/
only. The application does not configure OS permissions or OneDrive sharing.

Use `DevelopmentDataAccess.open()` for all development consumers. Open a reader
with `try (var reader = access.input(variant.inputName()).reader())` and join IDs
to `access.assignments()`. Each verified input owns a private in-memory snapshot.
Parse only that snapshot. Paths in reports are for identification. The manifest
limit is 1 MiB and the per-input limit is 256 MiB. Budget heap for the largest
input and parsing overhead. On Windows use a local volume supporting single-link
verification with System32 fsutil. An unavailable link check fails closed.
Pre-create the generated directory with a separate write grant when provisioning
a read-only development parent. Do not give development write access to its inputs.

Interpolation, edge filling, mean-plus-two-SD
capping and feature calculations are local to a single consumer. Any future learned
imputer, scaler or selector must fit only on training IDs for each validation fold.
No learned preprocessing is currently needed.

Legacy combined cleaned files and features lack a verified chain of provenance.
Do not promote them. Existing OOF or cascade files are not imported. Shortlist
and finalization require separately authorized development predictions with the
existing feature and assignment lineage checks. No holdout reader is provided.

Run `mvn test` for synthetic verification without private data.
