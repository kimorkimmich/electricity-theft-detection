# POWER GUARD development release verification

Only the owner-authorized development releases are supported. Supply both JVM properties at process startup. The release key is `powerguard.development.release` and the pin key is `powerguard.development.manifestSha256`. Obtain the trusted digest from a separately retained issuance record. Never derive the approved value from a working copy.

| Release key value | Required issuance record | Permitted inputs |
|---|---|---|
| V1 | Phase 1C | Original provisioned development release, CAPPED features |
| V2_CAPPED | Approved R4 | CAPPED daily series and matching v2 features, shared observation mask |
| V2_UNCAPPED | Approved R4 | UNCAPPED daily series and matching v2 features, shared observation mask |

The R4 manifest remains byte-for-byte as issued under `dataset/r4-v2/proposed_manifest.json`. Its original CANDIDATE_ONLY field describes generation time. The external approval and independently checked pin allow the two named selections. An unrecognized selection or pin fails closed. V2 validates both variants and uses the original Phase 1C assignments. It consults authenticated development raw only to validate observation masks. No v1 readings, features or historical predictions are returned as v2 inputs.

Use `access.readings(variant)`, `access.observationMask()`, `access.features()` and the immutable assignment map. Join by CONS_NO. Validate the selected variant when calling a preview. Old raw cleaning is a V1 operation. Generated previews never replace approved input files. The v2 observation mask follows the 1,035 dates in ascending order. O means originally observed, M missing, I invalid and G globally absent. Never use masks, consumer IDs or folds as extra tree features. Model comparisons require independent nested evaluation. Historical results remain UNVERIFIED.

## Local Java tools

These utilities are separate from the shipped application and the synthetic Maven suite. They contain no consumer records. Keep outputs, classpaths, logs and private inputs out of Git. Use JDK 27 from the repository root. After `mvn test` has finished, compile against that same build. PowerShell can obtain its classpath from the standard Surefire report.

```powershell
$report = [xml](Get-Content -Raw target/surefire-reports/TEST-com.electricitytheft.AppTest.xml)
$cp = ($report.testsuite.properties.property | Where-Object name -eq 'java.class.path').value
javac -proc:none -cp $cp -d target/release-tools research/R4.java research/R4Check.java research/VerifyRelease.java
$tools = "$cp;target/release-tools"
```

For an authorized read-only check supply independently retained values as `$v1Pin` and `$v2Pin`. The independent verifier opens V1 and checks the approved v2 files. The smoke test exercises both production release selections, without starting any trainer.

```powershell
java -Xmx2800m "-Dpowerguard.development.release=V1" "-Dpowerguard.development.manifestSha256=$v1Pin" -cp $tools com.electricitytheft.R4Check $v2Pin
foreach ($v in 'V2_CAPPED','V2_UNCAPPED') {
    java -Xmx2100m "-Dpowerguard.development.release=$v" "-Dpowerguard.development.manifestSha256=$v2Pin" -cp $tools com.electricitytheft.VerifyRelease
    if ($LASTEXITCODE -ne 0) { throw "Release check failed" }
}
```

R4.java preserves the generation procedure. Only reproduce under separate authorization in a fresh controlled workspace containing the approved original development inputs and no existing `dataset/r4-v2`. Invoke `com.electricitytheft.R4` with the V1 properties and the same classpath and heap as R4Check, without the final digest argument. The generator uses exclusive creation and cannot update an issued release. Compare emitted data hashes and validate the new inventory independently. JSON map ordering can change the inventory digest. A different digest never inherits approval.

## Synthetic evaluation boundary

NestedEvaluation is an in-memory fold coordinator. Its scorer receives immutable training membership and held-out IDs for joining only. The callback must keep IDs and fold numbers out of predictors. The current synthetic fixture supplies scores directly. No production scorer, fitted calibration, policy search or authenticated nested run is provided. Fixed policies use fold-local threshold survivors, ceiling rounding and inclusive cutoff ties. A budget conflict retains diagnostic counts and authorizes no cohort. A zero request or empty eligibility has no cutoff. Selection maximizes unweighted mean inner fold AP with candidate order resolving equal AP. The locked record is immutable in memory. It does not certify the behavior of a future scorer or persist a production experiment.
