package com.electricitytheft;

import java.io.BufferedWriter;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.*;

import ml.dmlc.xgboost4j.java.Booster;
import ml.dmlc.xgboost4j.java.DMatrix;
import ml.dmlc.xgboost4j.java.XGBoost;

public class XGBoostTuner {

    private static final int NUM_FOLDS = 5;
    private static final int NUM_TRIALS = 100;
    private static final int SEED = 42;

    private static final int NUM_FEATURES =
            XGBoostDataLoader.FEATURE_NAMES.length;

    // Hyperparameter search space

    private static final int[] DEPTHS =
            {3, 4, 5, 6, 7, 9};

    private static final double[] LEARNING_RATES =
            {0.01, 0.03, 0.05, 0.10};

    private static final int[] ROUNDS =
            {100, 150, 300, 500};

    private static final int[] CHILD_WEIGHTS =
            {1, 3, 5, 10};

    private static final double[] SUBSAMPLES =
            {0.7, 0.8, 0.9, 1.0};

    private static final double[] COLSAMPLES =
            {0.6, 0.8, 1.0};

    private static final double[] GAMMAS =
            {0.0, 0.1, 0.5, 1.0};

    private static final double[] LAMBDAS =
            {1.0, 3.0, 5.0, 10.0};

    private static final double[] ALPHAS =
            {0.0, 0.1, 0.5, 1.0};

    private static final double[] WEIGHT_MULTIPLIERS =
            {0.1, 0.3, 0.5, 1.0, 1.5};

    // Stores one hyperparameter configuration

    private record Config(
            int depth,
            double eta,
            int rounds,
            int childWeight,
            double subsample,
            double colsample,
            double gamma,
            double lambda,
            double alpha,
            double weightMultiplier
    ) {}

    // Stores one validation prediction

    private record Prediction(
            int label,
            double score
    ) {}

    // Stores matrices for one cross-validation fold

    private record FoldData(
            DMatrix train,
            DMatrix validation,
            int[] validationLabels,
            double classRatio
    ) {}

    // Stores complete results for one trial

    private record TrialResult(
            int trial,
            Config config,
            double meanAP,
            double sdAP,
            double pooledAP,
            double recall20,
            double recall30,
            double reduction90,
            double reduction95,
            double trainingSeconds
    ) {}

    public static void main(String[] args) throws Exception {

        Locale.setDefault(Locale.US);

        System.out.println(
                "========================================");
        System.out.println(
                " XGBOOST HYPERPARAMETER OPTIMIZATION");
        System.out.println(
                "========================================");

        DevelopmentDataAccess access = DevelopmentDataAccess.open();
        List<Config> configurations = generateConfigurations();
        ExperimentRun.execute(access, ExperimentRun.Type.TUNING, plan(access, configurations),
                run -> perform(access, run, configurations));
    }

    private static ExperimentPlan plan(DevelopmentDataAccess access, List<Config> configurations) {
        var ratios = ExperimentPlan.classRatios(access);
        List<ExperimentPlan.Fit> fits = new ArrayList<>();
        for (int i = 0; i < configurations.size(); i++) {
            Config config = configurations.get(i);
            fits.addAll(ExperimentPlan.folds(ratios, i + 1, config.rounds(),
                    ratio -> buildParameters(config, ratio)));
        }
        return ExperimentPlan.training("Seeded unique random search with baseline first; rank mean fold AP"
                + " then reduction at 95% recall, descending",
                Map.of("seed", SEED, "generator", "java.util.Random", "trials", configurations,
                        "topFractions", List.of(0.20, 0.30), "recallTargets", List.of(0.90, 0.95)), fits);
    }

    private static void perform(DevelopmentDataAccess access, ExperimentRun run, List<Config> configurations) throws Exception {
        Path outputDir = run.artifacts();
        List<XGBoostDataLoader.Consumer> development =
                XGBoostDataLoader.loadDevelopment(access);

        System.out.println("Features: " + NUM_FEATURES);
        System.out.println("Development: " + development.size());
        System.out.println("Trials: " + NUM_TRIALS);
        System.out.println("Folds: " + NUM_FOLDS);

        System.out.println("Total model fits: "
                + NUM_TRIALS * NUM_FOLDS);

        List<FoldData> folds =
                prepareFolds(development);

        List<TrialResult> results =
                new ArrayList<>();

        long searchStart = System.nanoTime();

        try (BufferedWriter writer = Files.newBufferedWriter(
                outputDir.resolve("all_trials.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(csvHeader());
            writer.newLine();

            try {

                for (int i = 0; i < configurations.size(); i++) {

                    int trial = i + 1;

                    Config config = configurations.get(i);

                    TrialResult result =
                            evaluateConfiguration(
                                    trial, config, folds, run);

                    results.add(result);

                    printTrial(result);

                    writer.write(toCsv(result));
                    writer.newLine();
                    writer.flush();

                    TrialResult best = results.stream()
                            .max(Comparator.comparingDouble(
                                    TrialResult::meanAP))
                            .orElseThrow();

                    System.out.printf(
                            "Best so far: Trial %d | AP = %.6f%n%n",
                            best.trial(),
                            best.meanAP());
                }

            } finally {

                for (FoldData fold : folds) {
                    fold.train().dispose();
                    fold.validation().dispose();
                }
            }
        }

        // Rank configurations by mean cross-validation AP

        results.sort(
                Comparator.comparingDouble(
                        TrialResult::meanAP)
                        .reversed()
                        .thenComparing(
                                Comparator.comparingDouble(
                                        TrialResult::reduction95)
                                        .reversed()));

        writeRankedResults(outputDir, results);

        TrialResult best = results.get(0);

        writeBestConfiguration(outputDir, best);

        printTopResults(results);

        double totalSeconds =
                (System.nanoTime() - searchStart) / 1e9;

        System.out.printf(
                "%nTotal search time: %.2f seconds%n",
                totalSeconds);

        System.out.printf(
                "Total search time: %.2f minutes%n",
                totalSeconds / 60.0);

        System.out.println(
                "Results saved to: "
                        + outputDir.toAbsolutePath());
    }

    // --------------------------------------------------
    // GENERATE RANDOM HYPERPARAMETER CONFIGURATIONS
    // --------------------------------------------------

    private static List<Config> generateConfigurations() {

        Random random = new Random(SEED);

        Set<Config> unique = new LinkedHashSet<>();

        // Trial 1: Original baseline configuration

        unique.add(new Config(
                5,
                0.05,
                150,
                1,
                0.8,
                0.8,
                0.0,
                1.0,
                0.0,
                1.0
        ));

        while (unique.size() < NUM_TRIALS) {

            Config config = new Config(

                    DEPTHS[random.nextInt(DEPTHS.length)],

                    LEARNING_RATES[
                            random.nextInt(LEARNING_RATES.length)],

                    ROUNDS[random.nextInt(ROUNDS.length)],

                    CHILD_WEIGHTS[
                            random.nextInt(CHILD_WEIGHTS.length)],

                    SUBSAMPLES[
                            random.nextInt(SUBSAMPLES.length)],

                    COLSAMPLES[
                            random.nextInt(COLSAMPLES.length)],

                    GAMMAS[random.nextInt(GAMMAS.length)],

                    LAMBDAS[random.nextInt(LAMBDAS.length)],

                    ALPHAS[random.nextInt(ALPHAS.length)],

                    WEIGHT_MULTIPLIERS[
                            random.nextInt(
                                    WEIGHT_MULTIPLIERS.length)]
            );

            unique.add(config);
        }

        return new ArrayList<>(unique);
    }

    // --------------------------------------------------
    // PREPARE CROSS-VALIDATION FOLDS
    // --------------------------------------------------

    private static List<FoldData> prepareFolds(
            List<XGBoostDataLoader.Consumer> development)
            throws Exception {

        List<FoldData> folds = new ArrayList<>();

        for (int fold = 0; fold < NUM_FOLDS; fold++) {

            List<XGBoostDataLoader.Consumer> training =
                    new ArrayList<>();

            List<XGBoostDataLoader.Consumer> validation =
                    new ArrayList<>();

            int positives = 0;
            int negatives = 0;

            for (XGBoostDataLoader.Consumer consumer
                    : development) {

                if (consumer.fold == fold) {

                    validation.add(consumer);

                } else {

                    training.add(consumer);

                    if (consumer.label == 1) {
                        positives++;
                    } else {
                        negatives++;
                    }
                }
            }

            if (positives == 0 || negatives == 0
                    || validation.isEmpty()) {

                throw new IllegalStateException(
                        "Invalid cross-validation fold: " + fold);
            }

            double classRatio =
                    (double) negatives / positives;

            DMatrix trainMatrix = createMatrix(training);

            DMatrix validationMatrix =
                    createMatrix(validation);

            int[] validationLabels =
                    new int[validation.size()];

            for (int i = 0; i < validation.size(); i++) {

                validationLabels[i] =
                        validation.get(i).label;
            }

            folds.add(new FoldData(
                    trainMatrix,
                    validationMatrix,
                    validationLabels,
                    classRatio
            ));

            System.out.printf(
                    "Fold %d | Train: %d | Validation: %d"
                            + " | Class ratio: %.4f%n",
                    fold + 1,
                    training.size(),
                    validation.size(),
                    classRatio);
        }

        return folds;
    }

    // --------------------------------------------------
    // CONVERT CONSUMERS INTO XGBOOST MATRIX
    // --------------------------------------------------

    private static DMatrix createMatrix(
            List<XGBoostDataLoader.Consumer> consumers)
            throws Exception {

        int rows = consumers.size();

        float[] data =
                new float[rows * NUM_FEATURES];

        float[] labels =
                new float[rows];

        for (int i = 0; i < rows; i++) {

            XGBoostDataLoader.Consumer consumer =
                    consumers.get(i);

            System.arraycopy(
                    consumer.features,
                    0,
                    data,
                    i * NUM_FEATURES,
                    NUM_FEATURES
            );

            labels[i] = consumer.label;
        }

        DMatrix matrix = new DMatrix(
                data,
                rows,
                NUM_FEATURES,
                Float.NaN
        );

        matrix.setLabel(labels);

        return matrix;
    }

    // --------------------------------------------------
    // EVALUATE ONE HYPERPARAMETER CONFIGURATION
    // --------------------------------------------------

    private static TrialResult evaluateConfiguration(
            int trial,
            Config config,
            List<FoldData> folds, ExperimentRun run)
            throws Exception {

        double[] foldAP = new double[NUM_FOLDS];

        double[] foldRecall20 = new double[NUM_FOLDS];

        double[] foldRecall30 = new double[NUM_FOLDS];

        List<Prediction> pooledPredictions =
                new ArrayList<>();

        double totalTrainingSeconds = 0;

        for (int i = 0; i < NUM_FOLDS; i++) {

            FoldData fold = folds.get(i);

            Map<String, Object> params =
                    buildParameters(config, fold.classRatio());

            run.checkFit(trial, i, config.rounds(), params);
            long start = System.nanoTime();

            Booster model = XGBoost.train(
                    fold.train(),
                    params,
                    config.rounds(),
                    new HashMap<String, DMatrix>(),
                    null,
                    null
            );

            totalTrainingSeconds +=
                    (System.nanoTime() - start) / 1e9;

            try {

                float[][] predictions =
                        model.predict(fold.validation());

                List<Prediction> foldPredictions =
                        new ArrayList<>();

                for (int j = 0; j < predictions.length; j++) {

                    double score = predictions[j][0];

                    if (!Double.isFinite(score)) {
                        throw new IllegalStateException(
                                "Invalid model prediction.");
                    }

                    Prediction prediction = new Prediction(
                            fold.validationLabels()[j],
                            score
                    );

                    foldPredictions.add(prediction);
                    pooledPredictions.add(prediction);
                }

                foldPredictions.sort(
                        Comparator.comparingDouble(
                                Prediction::score)
                                .reversed());

                foldAP[i] =
                        averagePrecision(foldPredictions);

                foldRecall20[i] =
                        recallAtK(foldPredictions, 0.20);

                foldRecall30[i] =
                        recallAtK(foldPredictions, 0.30);

            } finally {

                model.dispose();
            }
        }

        pooledPredictions.sort(
                Comparator.comparingDouble(
                        Prediction::score)
                        .reversed());

        double pooledAP =
                averagePrecision(pooledPredictions);

        double reduction90 =
                workloadReductionAtRecall(
                        pooledPredictions, 0.90);

        double reduction95 =
                workloadReductionAtRecall(
                        pooledPredictions, 0.95);

        return new TrialResult(
                trial,
                config,
                mean(foldAP),
                standardDeviation(foldAP),
                pooledAP,
                mean(foldRecall20),
                mean(foldRecall30),
                reduction90,
                reduction95,
                totalTrainingSeconds
        );
    }

    // --------------------------------------------------
    // BUILD XGBOOST PARAMETERS
    // --------------------------------------------------

    private static Map<String, Object> buildParameters(
            Config config,
            double classRatio) {

        Map<String, Object> params = new HashMap<>();

        params.put("objective", "binary:logistic");

        params.put("booster", "gbtree");

        params.put("tree_method", "hist");

        params.put("eval_metric", "aucpr");

        params.put("max_depth", config.depth());

        params.put("eta", config.eta());

        params.put("min_child_weight", config.childWeight());

        params.put("subsample", config.subsample());

        params.put("colsample_bytree", config.colsample());

        params.put("gamma", config.gamma());

        params.put("lambda", config.lambda());

        params.put("alpha", config.alpha());

        params.put(
                "scale_pos_weight",
                classRatio * config.weightMultiplier()
        );

        params.put("seed", SEED);

        params.put("verbosity", 0);

        return params;
    }

    // --------------------------------------------------
    // AVERAGE PRECISION
    // --------------------------------------------------

    private static double averagePrecision(
            List<Prediction> sorted) {

        int totalPositives = 0;

        for (Prediction prediction : sorted) {
            if (prediction.label() == 1) {
                totalPositives++;
            }
        }

        if (totalPositives == 0) {
            return 0;
        }

        int tp = 0;
        int fp = 0;

        double ap = 0;
        double previousRecall = 0;

        int i = 0;

        while (i < sorted.size()) {

            double score = sorted.get(i).score();

            // Process equal scores as one threshold group

            while (i < sorted.size()
                    && Double.compare(
                            sorted.get(i).score(), score) == 0) {

                if (sorted.get(i).label() == 1) {
                    tp++;
                } else {
                    fp++;
                }

                i++;
            }

            double recall =
                    (double) tp / totalPositives;

            double precision =
                    (double) tp / (tp + fp);

            ap += (recall - previousRecall) * precision;

            previousRecall = recall;
        }

        return ap;
    }

    // --------------------------------------------------
    // RECALL AT TOP K PERCENT
    // --------------------------------------------------

    private static double recallAtK(
            List<Prediction> sorted,
            double percentage) {

        int totalPositives = 0;

        for (Prediction prediction : sorted) {
            if (prediction.label() == 1) {
                totalPositives++;
            }
        }

        if (totalPositives == 0) {
            return 0;
        }

        int k = Math.max(
                1,
                (int) Math.round(
                        sorted.size() * percentage));

        int captured = 0;

        for (int i = 0; i < k; i++) {

            if (sorted.get(i).label() == 1) {
                captured++;
            }
        }

        return (double) captured / totalPositives;
    }

    // --------------------------------------------------
    // WORKLOAD REDUCTION AT TARGET RECALL
    // --------------------------------------------------

    private static double workloadReductionAtRecall(
            List<Prediction> sorted,
            double targetRecall) {

        int totalPositives = 0;

        for (Prediction prediction : sorted) {

            if (prediction.label() == 1) {
                totalPositives++;
            }
        }

        if (totalPositives == 0) {
            return 0;
        }

        int requiredPositives =
                (int) Math.ceil(
                        targetRecall * totalPositives);

        int captured = 0;
        int forwarded = 0;

        int i = 0;

        while (i < sorted.size()) {

            double score = sorted.get(i).score();

            // Include all customers with the same score

            while (i < sorted.size()
                    && Double.compare(
                            sorted.get(i).score(), score) == 0) {

                if (sorted.get(i).label() == 1) {
                    captured++;
                }

                forwarded++;
                i++;
            }

            if (captured >= requiredPositives) {

                return 1.0 -
                        (double) forwarded / sorted.size();
            }
        }

        return 0;
    }

    // --------------------------------------------------
    // STATISTICAL FUNCTIONS
    // --------------------------------------------------

    private static double mean(double[] values) {

        double sum = 0;

        for (double value : values) {
            sum += value;
        }

        return sum / values.length;
    }

    private static double standardDeviation(
            double[] values) {

        if (values.length < 2) {
            return 0;
        }

        double average = mean(values);

        double sum = 0;

        for (double value : values) {

            double difference = value - average;

            sum += difference * difference;
        }

        return Math.sqrt(sum / (values.length - 1));
    }

    // --------------------------------------------------
    // PRINT INDIVIDUAL TRIAL
    // --------------------------------------------------

    private static void printTrial(TrialResult result) {

        Config c = result.config();

        System.out.println(
                "----------------------------------------");

        System.out.printf(
                "TRIAL %d / %d%n",
                result.trial(), NUM_TRIALS);

        System.out.printf(
                "Depth: %d | Eta: %.3f | Rounds: %d%n",
                c.depth(), c.eta(), c.rounds());

        System.out.printf(
                "Child weight: %d | Subsample: %.2f%n",
                c.childWeight(), c.subsample());

        System.out.printf(
                "Colsample: %.2f | Gamma: %.2f%n",
                c.colsample(), c.gamma());

        System.out.printf(
                "Lambda: %.2f | Alpha: %.2f%n",
                c.lambda(), c.alpha());

        System.out.printf(
                "Class-weight multiplier: %.2f%n",
                c.weightMultiplier());

        System.out.printf(
                "Mean AP: %.6f +/- %.6f%n",
                result.meanAP(), result.sdAP());

        System.out.printf(
                "Pooled AP: %.6f%n",
                result.pooledAP());

        System.out.printf(
                "Recall@20%%: %.2f%%%n",
                result.recall20() * 100);

        System.out.printf(
                "Recall@30%%: %.2f%%%n",
                result.recall30() * 100);

        System.out.printf(
                "Reduction at R90: %.2f%%%n",
                result.reduction90() * 100);

        System.out.printf(
                "Reduction at R95: %.2f%%%n",
                result.reduction95() * 100);

        System.out.printf(
                "Training time: %.3f seconds%n",
                result.trainingSeconds());
    }

    // --------------------------------------------------
    // CSV OUTPUT
    // --------------------------------------------------

    private static String csvHeader() {

        return "trial,max_depth,eta,rounds,"
                + "min_child_weight,subsample,"
                + "colsample_bytree,gamma,lambda,alpha,"
                + "weight_multiplier,mean_ap,sd_ap,"
                + "pooled_ap,recall_at_20,recall_at_30,"
                + "reduction_at_r90,reduction_at_r95,"
                + "training_seconds";
    }

    private static String toCsv(TrialResult r) {

        Config c = r.config();

        return String.format(
                Locale.US,

                "%d,%d,%.6f,%d,%d,"
                        + "%.6f,%.6f,%.6f,%.6f,%.6f,"
                        + "%.6f,%.8f,%.8f,%.8f,"
                        + "%.8f,%.8f,%.8f,%.8f,%.6f",

                r.trial(),
                c.depth(),
                c.eta(),
                c.rounds(),
                c.childWeight(),
                c.subsample(),
                c.colsample(),
                c.gamma(),
                c.lambda(),
                c.alpha(),
                c.weightMultiplier(),
                r.meanAP(),
                r.sdAP(),
                r.pooledAP(),
                r.recall20(),
                r.recall30(),
                r.reduction90(),
                r.reduction95(),
                r.trainingSeconds()
        );
    }

    private static void writeRankedResults(
            Path outputDir,
            List<TrialResult> results)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "ranked_trials.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write("rank," + csvHeader());
            writer.newLine();

            for (int i = 0; i < results.size(); i++) {

                writer.write(
                        (i + 1) + "," + toCsv(results.get(i)));

                writer.newLine();
            }
        }
    }

    private static void writeBestConfiguration(
            Path outputDir,
            TrialResult best)
            throws Exception {

        try (BufferedWriter writer =
                     Files.newBufferedWriter(
                             outputDir.resolve(
                                     "best_configuration.csv"),
                             StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW)) {

            writer.write(csvHeader());
            writer.newLine();

            writer.write(toCsv(best));
            writer.newLine();
        }
    }

    // --------------------------------------------------
    // PRINT TOP 10 CONFIGURATIONS
    // --------------------------------------------------

    private static void printTopResults(
            List<TrialResult> results) {

        System.out.println(
                "\n========================================");

        System.out.println(
                " TOP 10 HYPERPARAMETER CONFIGURATIONS");

        System.out.println(
                "========================================");

        System.out.printf(
                "%-6s %-7s %-10s %-10s %-10s %-10s%n",
                "Rank",
                "Trial",
                "Mean AP",
                "Recall20",
                "Recall30",
                "Red@R95");

        int limit = Math.min(10, results.size());

        for (int i = 0; i < limit; i++) {

            TrialResult r = results.get(i);

            System.out.printf(
                    "%-6d %-7d %-10.6f %-10.4f "
                            + "%-10.4f %-10.4f%n",

                    i + 1,
                    r.trial(),
                    r.meanAP(),
                    r.recall20(),
                    r.recall30(),
                    r.reduction95());
        }

        System.out.println(
                "\nBEST CONFIGURATION BY MEAN AP");

        printTrial(results.get(0));
    }
}
