package com.electricitytheft;

import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import com.electricitytheft.XGBoostDataLoader.Consumer;
import com.electricitytheft.XGBoostDataLoader.Prediction;
import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;

import static com.electricitytheft.ExperimentManifest.*;

/** Matrices and ordered membership are derived together. No caller-supplied prediction receipts. */
final class NativeFold implements AutoCloseable {
    static final int THREADS = 1;
    private final DMatrix train;
    private final DMatrix validation;
    private final List<Consumer> heldOut;
    private final String trainHash;
    private final String validationHash;

    record Evidence(int trial, int fold, int rounds, String parametersSha256, String trainingIdsSha256,
                    String validationIdsSha256, int predictionCount, String predictionsSha256,
                    double averagePrecision, double rocAuc) {}

    record Result(Booster model, List<Prediction> rows, Evidence evidence,
                  double trainingSeconds, double inferenceSeconds) implements AutoCloseable {
        @Override public void close() { model.dispose(); }
    }

    NativeFold(List<Consumer> development, int fold) throws Exception {
        var training = development.stream().filter(c -> c.fold != fold).toList();
        heldOut = development.stream().filter(c -> c.fold == fold).toList();
        trainHash = membership(training);
        validationHash = membership(heldOut);
        train = matrix(training, true);
        try {
            validation = matrix(heldOut, false);
        } catch (Exception | Error failure) {
            train.dispose();
            throw failure;
        }
    }

    static String membership(List<Consumer> consumers) throws IOException {
        return digest(serialize(consumers.stream().map(c -> c.consumerId).toList()));
    }

    private static DMatrix matrix(List<Consumer> rows, boolean fitting) throws Exception {
        int width = XGBoostDataLoader.FEATURE_NAMES.length;
        float[] data = new float[rows.size() * width], labels = new float[rows.size()];
        for (int i = 0; i < rows.size(); i++) {
            Consumer row = rows.get(i);
            check(row.features.length == width, "Unexpected feature width");
            System.arraycopy(row.features, 0, data, i * width, width);
            labels[i] = row.label;
        }
        var result = new DMatrix(data, rows.size(), width, Float.NaN);
        try {
            if (fitting) result.setLabel(labels);
            return result;
        } catch (Exception | Error failure) {
            result.dispose();
            throw failure;
        }
    }

    Result train(ExperimentPlan.Fit fit) throws Exception {
        long start = System.nanoTime();
        Booster model = XGBoost.train(train, new HashMap<>(fit.parameters()), fit.rounds(),
                new HashMap<>(), null, null);
        try {
            long trained = System.nanoTime();
            float[][] scores = model.predict(validation);
            long predicted = System.nanoTime();
            validate(scores, heldOut.size());
            List<Prediction> rows = new ArrayList<>();
            for (int i = 0; i < scores.length; i++) {
                Consumer consumer = heldOut.get(i);
                rows.add(new Prediction(consumer.consumerId, consumer.fold, consumer.label, scores[i][0]));
            }
            return new Result(model, List.copyOf(rows), evidence(fit, trainHash, validationHash, rows),
                    (trained - start) / 1e9, (predicted - trained) / 1e9);
        } catch (Exception | Error failure) {
            model.dispose();
            throw failure;
        }
    }

    static void validate(float[][] scores, int count) throws IOException {
        check(count > 0 && scores != null && scores.length == count, "Native prediction count mismatch");
        for (float[] row : scores) {
            check(row != null && row.length == 1 && Float.isFinite(row[0]) && row[0] >= 0 && row[0] <= 1,
                    "Expected one finite probability per validation consumer");
        }
    }

    static Evidence evidence(ExperimentPlan.Fit fit, String trainHash, String validationHash,
                             List<Prediction> rows) throws IOException {
        var metrics = PredictionMetrics.calculate(rows);
        return new Evidence(fit.trial(), fit.validationFold(), fit.rounds(), digest(serialize(fit.parameters())),
                trainHash, validationHash, rows.size(), digest(serialize(rows)), metrics.ap(), metrics.roc());
    }

    @Override public void close() {
        try {
            validation.dispose();
        } finally {
            train.dispose();
        }
    }
}
