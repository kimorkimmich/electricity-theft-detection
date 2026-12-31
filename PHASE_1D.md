# Phase 1D experiment provenance

## Trust and scope

Development workflows use the isolated Phase 1C inputs. Keep the development
manifest SHA-256 from preparation in a separate trusted record. Supply that
value at launch. Never calculate a trusted pin from the directory being checked.
The development manifest and the experiment manifest have independent schemas
and trust anchors. Neither is a digital signature.

The six entry points use the same lifecycle. No initialization step, database,
copy of the development manifest or new provisioned prediction file is needed.
The dataset, generated outputs and historical results remain private.

| Entry point | Type | Required inputs and outputs |
| --- | --- | --- |
| XGBoostTrainer | BASELINE | Development features and assignments. Six CSVs including consumer-keyed OOF scores |
| XGBoostOptimizedTrainer | OPTIMIZED | Same inputs and six CSVs with the existing Trial 94 settings |
| XGBoostTuner | TUNING | Same inputs. All trials, ranked trials and best configuration |
| XGBoostFeatureImportance | IMPORTANCE | Same inputs. Per-fold and aggregate importance |
| XGBoostShortlistEvaluator | SHORTLIST | Pinned OPTIMIZED OOF. Threshold and Top-K results |
| XGBoostTier1Finalizer | FINALIZATION | Pinned OPTIMIZED OOF. All configurations and, if feasible, selected configuration and Tier-2 development consumers |

The optimized configuration and importance implementation use fixed parameters.
They do not load a tuning run. The two screening tools independently consume
optimized OOF predictions. There is no implied tuning or shortlist parent.

## Lifecycle and example

An illustrative synthetic producer directory looks like this.

```text
dataset/isolated/development/generated/experiments/
  11111111-1111-4111-8111-111111111111/
    running.json
    artifacts/
      fold_summary.csv
      oof_predictions.csv
      threshold_candidates.csv
      threshold_sweep.csv
      topk_per_fold.csv
      topk_summary.csv
    completed.json
```

A UUIDv4 directory is reserved exclusively. Initial and terminal manifests are
separate immutable-by-convention snapshots. Each is written with CREATE_NEW,
hashed and moved within the same directory without replacement. The output
writers use CREATE_NEW. Only the completed manifest publishes the artifact set.
The start snapshot remains for audit. A running snapshot alone, a partial file,
a failed.json or loose CSVs cannot authorize a consumer. A failure records the
exception class without exception text or private paths. Failures before a run
can be initialized may leave no manifest. A crash or I/O failure can leave
private partial files. Preserve those for investigation and start a fresh run.
There is no automatic resume, overwrite or deletion.

Illustrative excerpt from a synthetic completed manifest. Digest placeholders
and omitted sections make this example intentionally unusable as an input.

```json
{
  "schemaVersion": 1,
  "type": "OPTIMIZED",
  "id": "11111111-1111-4111-8111-111111111111",
  "status": "completed",
  "startedUtc": "2026-01-01T00:00:00Z",
  "finishedUtc": "2026-01-01T00:00:01Z",
  "checkedFits": 5,
  "inputIntegrity": "VERIFIED",
  "historicalProvenance": "UNVERIFIED",
  "inputs": {
    "partition": "development",
    "population": 10,
    "variant": "CAPPED",
    "manifestSha256": "<external development pin>",
    "featureSha256": "<feature digest>",
    "assignmentSha256": "<assignment digest>",
    "sourceRawSha256": "UNAVAILABLE",
    "sourceSplitSha256": "UNAVAILABLE"
  },
  "parents": [],
  "prediction": {
    "producerId": "11111111-1111-4111-8111-111111111111",
    "file": "oof_predictions.csv",
    "coverage": 10,
    "validation": "VERIFIED",
    "sha256": "<OOF digest>"
  }
}
```

## Manifest schema v1

UTF-8 JSON uses sorted map keys and preserves list order. Digests are lowercase
hexadecimal SHA-256 over actual file bytes. The configuration digest uses the
serialized configuration record, independent of run identity and timestamps.
Changes to field meaning, serialization contract, required fields or compatible
producer rules require a new schema version and explicit reader support.
Unknown versions are rejected. The ordered feature schema has its own version.

| Field | Meaning |
| --- | --- |
| schemaVersion, id, type | Format version, directory identity, workflow kind |
| status, startedUtc, finishedUtc | running, completed or failed with UTC instants. Only terminal states have a finish time |
| inputs | Partition, trusted manifest SHA-256, original raw and split SHA-256 from Phase 1C, population, variant, features and assignments filenames and SHA-256 |
| inputIntegrity, historicalProvenance | VERIFIED concerns present input checks. UNVERIFIED remains attached to historical evidence. UNAVAILABLE means a value could not be observed |
| featureSchema, crossValidation | Ordered feature names, schema version, fixed five-fold strategy and training/validation roles |
| configuration | Algorithm, implementation, methodology, settings and ordered fits. Each fit carries trial index, validation fold, rounds and full explicit parameter map including seed and fold-specific class weight |
| configurationSha256, checkedFits | Canonical configuration digest and number of parameter maps checked immediately before native calls. These checks alone do not prove fit success |
| metrics | Definition glossary. The workflow and its outputs determine which entries apply |
| environment | Git HEAD and dirty flag, Java runtime and vendor, OS and architecture, processor count, native thread settings and loaded JAR versions and digests when available |
| parents | Verified dependencies with producer ID, external manifest SHA-256, artifact name, SHA-256 and verification status. Root runs have an empty array |
| outputs | Complete filename-to-digest map relative to artifacts/ on success |
| prediction | Producer ID, OOF file and digest, configuration, feature and assignment digests, verified coverage and validation status |
| failureClass | Exception class for failed runs |

The tuner records the actual ordered sampled configurations, RNG and seed,
and the effective native parameters for every planned fold. Trainer plans use
the same parameter builders as the native callers. Weight ratios count only
the other four folds. Screening settings include the exact thresholds or recall
targets, Top-K grid and requested constraints. Both screening plans use the
parent model configuration through the pinned manifest reference.

## Usage

Run `mvn test` with JDK 27 for synthetic verification. The tests simulate fit
checks and CSV production without native training or screening experiments.
For a separately authorized future run, replace placeholders with approved
values. These templates launch real workflows and are not test commands.

```powershell
mvn compile exec:java "-Dexec.mainClass=com.electricitytheft.<entry-point>" "-Dpowerguard.development.release=<approved-release>" "-Dpowerguard.development.manifestSha256=<trusted-development-pin>"
```

Capture the printed producer ID and completed manifest SHA-256 outside the
working tree at publication. For either screening entry point supply both
additional system properties. The finalizer retains its optional recall and
budget arguments, for example `"-Dexec.args=0.90 1.0"`.

```powershell
mvn compile exec:java "-Dexec.mainClass=com.electricitytheft.<screening-entry-point>" "-Dpowerguard.development.release=<approved-release>" "-Dpowerguard.development.manifestSha256=<trusted-development-pin>" "-Dpowerguard.parent.id=<authorized-optimized-uuid>" "-Dpowerguard.parent.manifestSha256=<trusted-completed-manifest-pin>"
```

Consumers accept only a direct UUID child of the approved experiments directory.
They check the pinned manifest bytes, completed state, root ancestry, active
development lineage, feature schema, configuration, environment fields and all
expected output hashes. The exact OOF bytes checked against the digest are parsed
with the existing development validator. The required header is
`consumer_id,fold,actual_label,theft_score`. Each development ID must occur once
with its assigned label and validation fold and a finite score in [0,1].
Baseline predictions now include IDs. Historical files and standalone Phase 1A
predictions cannot serve as Phase 1D parents.

## Historical evidence

The historical GUI passed capped readings to the extractor. The CLI defaulted
to uncapped readings. Both wrote the same feature filename. The tuner at
`ba0d914` and optimized trainer at `4d13622` read that fixed file. Phase 1C
reconstruction matched all 17 archived features for 36,012 of 36,012 development
consumers using capped readings and 2,398 using uncapped readings. The isolated
capped table reproduced all 36,012 rows. The surviving feature file predates
the recorded runs, and optimized OOF IDs, labels and folds matched the split.
This supports CAPPED as a reconstruction. The missing contemporaneous input
digest leaves historical Trial 94 UNVERIFIED. No retrospective manifest is issued.

## Reproducibility and limits

- Configuration reproducibility means reconstructing the ordered inputs, folds,
  parameters, random seeds and evaluation settings. Preserve the exact source,
  especially for dirty runs. Git metadata cannot restore uncommitted changes.
- Statistical reproducibility requires separate repeated runs and a defined
  tolerance for metrics. Phase 1D performs no such comparison.
- Bitwise reproducibility requires identical output bytes under repeated execution.
  It has not been demonstrated. Timings and run IDs vary. Native XGBoost builds,
  CPU architecture, floating-point reduction order and OpenMP scheduling can
  affect predictions. The current code leaves nthread at the library default.
  The effective native thread count and native library version may be unavailable.
  JAR fingerprints identify Java dependencies without proving which native binary
  ran. Parameters omitted by existing callers retain their library defaults.
- Use read-only inputs, controlled output directories and a trusted pin store.
  Hashes cannot protect an attacker-controlled trust anchor. Filesystem ACLs,
  concurrent hostile writers and crash durability require operational controls.
  A manifest verifies declared lineage and structural coverage. It cannot
  independently prove that a native model was fitted or that scores are correct.

## Future LSTM integration contract

Add a versioned sequence input descriptor using DevelopmentDataAccess and the
authorized variant. Bind sequence date order, windowing, padding, masks, schema
and raw or cleaned input hashes. Require a pinned completed finalizer parent
and verify its selected configuration and exact authorized development subset
against fold assignments before reading sequences. Fit learned transforms only
on training folds and record their parameters as hashed artifacts. Extend the
plan and validators with network architecture, optimizer, loss, batch order,
seeds, epochs, early stopping, DL4J/ND4J backend, device and thread settings.
Define an explicit subset coverage policy, retain exclusive publication and
version any schema changes. No sequence model or holdout reader is provided.
