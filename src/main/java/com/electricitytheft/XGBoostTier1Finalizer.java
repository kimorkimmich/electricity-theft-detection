package com.electricitytheft;

import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

/** Development-only selection. Does not train a model or access holdout readings. */
public final class XGBoostTier1Finalizer {
    private static final int FOLDS = 5;
    private static final int[] INITIAL_RECALL = {80,85,90,95,98};
    private static final int[] TOP_PERCENT = {10,15,20,25,30,40,50,60,70,80,90,100};
    private static final Path OOF = Path.of("results/optimized_xgboost/oof_predictions.csv");
    private static final Path SPLITS = Path.of("dataset/sgcc_split_assignments.csv");
    private static final Path OUT = Path.of("results/tier1_final");
    private record Assignment(int fold, int label) {}
    private record Prediction(String id, int fold, int label, double score) {}
    private record Selected(Prediction prediction, int foldRank) {}
    private record Config(int initialRecall, double threshold, int percentage,
                          int thresholdPassed, int thresholdFraud, int forwarded, int tp,
                          double recall, double precision, double lift, double reduction) {}
    private static final Comparator<Prediction> ORDER = Comparator
            .comparingDouble(Prediction::score).reversed().thenComparing(Prediction::id);
    private static final CSVFormat READ = CSVFormat.DEFAULT.builder().setHeader()
            .setSkipHeaderRecord(true).get();

    public static void main(String[] args) throws Exception {
        // Arguments are fractions: 0.90 = final screening recall; 1.0 = no budget cap.
        double target = args.length > 0 ? Double.parseDouble(args[0]) : 0.90;
        double budget = args.length > 1 ? Double.parseDouble(args[1]) : 1.0;
        if (!(target > 0 && target <= 1 && budget > 0 && budget <= 1))
            throw new IllegalArgumentException("Usage: XGBoostTier1Finalizer [recall 0..1] [budget 0..1]");
        List<Prediction> all = loadVerified();
        all.sort(ORDER);
        int positives = (int) all.stream().filter(p -> p.label == 1).count();
        if (positives == 0 || positives == all.size()) throw new IllegalStateException("Both labels required");
        List<List<Prediction>> folds = new ArrayList<>();
        for (int f = 0; f < FOLDS; f++) folds.add(new ArrayList<>());
        for (Prediction p : all) folds.get(p.fold).add(p);
        if (folds.stream().anyMatch(List::isEmpty)) throw new IllegalStateException("Empty validation fold");
        List<Config> configs = new ArrayList<>();
        for (int initial : INITIAL_RECALL) {
            double threshold = thresholdAtRecall(all, positives, initial / 100.0);
            int passed = 0, passedFraud = 0;
            for (Prediction p : all) if (p.score >= threshold) {passed++; passedFraud += p.label;}
            for (int percent : TOP_PERCENT) {
                List<Selected> selected = select(folds, threshold, percent);
                int tp = selected.stream().mapToInt(s -> s.prediction.label).sum();
                int k = selected.size();
                double precision = k == 0 ? 0 : (double) tp / k;
                configs.add(new Config(initial, threshold, percent, passed, passedFraud, k, tp,
                        (double) tp / positives, precision, precision / ((double) positives / all.size()),
                        1.0 - (double) k / all.size()));
            }
        }
        Files.createDirectories(OUT);
        // Remove stale final selection files if the requested constraints cannot be satisfied.
        Files.deleteIfExists(OUT.resolve("selected_configuration.csv"));
        Files.deleteIfExists(OUT.resolve("tier2_development_consumers.csv"));
        try (CSVPrinter csv = output("all_configurations.csv")) {
            header(csv); for (Config c : configs) print(csv,c,all.size(),positives);
        }
        int maxK = (int) Math.floor(budget * all.size());
        Optional<Config> best = configs.stream().filter(c -> c.recall >= target && c.forwarded <= maxK)
                .min(Comparator.comparingInt(Config::forwarded)
                        .thenComparing(Comparator.comparingDouble(Config::recall).reversed())
                        .thenComparing(Comparator.comparingDouble(Config::threshold).reversed())
                        .thenComparing(Comparator.comparingInt(Config::percentage).reversed()));
        if (best.isEmpty()) {
            System.out.printf(Locale.US,"No configuration meets recall %.2f%% and budget %.2f%%.%n",target*100,budget*100);
            System.out.println("Inspect all_configurations.csv. No final shortlist was exported.");
            return;
        }
        Config c = best.get();
        List<Selected> selected = select(folds,c.threshold,c.percentage);
        try (CSVPrinter csv = output("selected_configuration.csv")) {
            header(csv); print(csv,c,all.size(),positives);
        }
        try (CSVPrinter csv = output("tier2_development_consumers.csv")) {
            csv.printRecord("CONS_NO","FLAG","CV_FOLD","TIER1_SCORE","FOLD_RANK");
            for (Selected s : selected) {
                Prediction p=s.prediction;
                csv.printRecord(p.id,p.label,p.fold,p.score,s.foldRank);
            }
        }
        System.out.printf(Locale.US,"Threshold %.17g (initial R%d); Top-K %d%% of survivors per fold%n",
                c.threshold,c.initialRecall,c.percentage);
        System.out.printf(Locale.US,"Forwarded %d/%d | Fraud captured %d/%d | Recall %.2f%% | Precision %.2f%% | Lift %.3f | Reduction %.2f%%%n",
                c.forwarded,all.size(),c.tp,positives,c.recall*100,c.precision*100,c.lift,c.reduction*100);
        System.out.println("Development-only candidate policy and consumer IDs exported to " + OUT.toAbsolutePath());
        System.out.println("These are tuning-set results, not independent holdout performance.");
    }
    private static double thresholdAtRecall(List<Prediction> sorted,int positives,double target) {
        int required=(int)Math.ceil(positives*target), captured=0;
        for (Prediction p:sorted) if (p.label==1 && ++captured>=required) return p.score;
        throw new IllegalStateException("Recall target unreachable");
    }
    private static List<Selected> select(List<List<Prediction>> folds,double threshold,int percent) {
        List<Selected> result=new ArrayList<>();
        for (List<Prediction> fold:folds) {
            int passed=0;
            while (passed<fold.size() && fold.get(passed).score>=threshold) passed++;
            int k=(int)Math.ceil(passed*percent/100.0);
            for(int i=0;i<k;i++) result.add(new Selected(fold.get(i),i+1));
        }
        return result;
    }
    private static List<Prediction> loadVerified() throws IOException {
        Map<String,Assignment> expected=new HashMap<>();
        Set<String> allIds=new HashSet<>();
        try (Reader r=Files.newBufferedReader(SPLITS,StandardCharsets.UTF_8); CSVParser parser=READ.parse(r)) {
            for(CSVRecord row:parser) {
                String id=row.get("CONS_NO").trim();
                if(id.isEmpty()||!allIds.add(id)) throw new IOException("Invalid or duplicate split ID: "+id);
                String split=row.get("SPLIT").trim().toLowerCase(Locale.ROOT);
                if(Set.of("test","holdout","final_test").contains(split)) continue;
                if(!split.equals("development")) throw new IOException("Unknown split: "+split);
                int fold=Integer.parseInt(row.get("CV_FOLD").trim());
                int label=Integer.parseInt(row.get("FLAG").trim());
                if(fold<0||fold>=FOLDS||(label!=0&&label!=1)) throw new IOException("Invalid assignment: "+id);
                expected.put(id,new Assignment(fold,label));
            }
        }
        List<Prediction> result=new ArrayList<>();
        try (Reader r=Files.newBufferedReader(OOF,StandardCharsets.UTF_8); CSVParser parser=READ.parse(r)) {
            for(CSVRecord row:parser) {
                String id=row.get("consumer_id").trim();
                int fold=Integer.parseInt(row.get("fold"));
                int label=Integer.parseInt(row.get("actual_label"));
                double score=Double.parseDouble(row.get("theft_score"));
                Assignment a=expected.remove(id);
                if(a==null||a.fold!=fold||a.label!=label||!Double.isFinite(score)||score<0||score>1)
                    throw new IOException("OOF ID/fold/label/score mismatch or duplicate: "+id);
                result.add(new Prediction(id,fold,label,score));
            }
        }
        if(!expected.isEmpty()||result.isEmpty()) throw new IOException("Missing development predictions: "+expected.size());
        return result;
    }
    private static CSVPrinter output(String name) throws IOException {
        return new CSVPrinter(Files.newBufferedWriter(OUT.resolve(name),StandardCharsets.UTF_8),CSVFormat.DEFAULT);
    }
    private static void header(CSVPrinter csv) throws IOException {
        csv.printRecord("initial_recall_target","threshold","top_percentage_of_survivors","total","total_fraud",
                "threshold_passed","threshold_fraud","forwarded","tp","fp","tn","fn","overall_recall","precision",
                "conditional_recall","lift","fpr","workload_reduction");
    }
    private static void print(CSVPrinter csv,Config c,int total,int positives) throws IOException {
        int fp=c.forwarded-c.tp, tn=total-positives-fp, fn=positives-c.tp;
        csv.printRecord(c.initialRecall,c.threshold,c.percentage,total,positives,c.thresholdPassed,c.thresholdFraud,
                c.forwarded,c.tp,fp,tn,fn,c.recall,c.precision,c.thresholdFraud==0?0:(double)c.tp/c.thresholdFraud,
                c.lift,(double)fp/(total-positives),c.reduction);
    }
}
