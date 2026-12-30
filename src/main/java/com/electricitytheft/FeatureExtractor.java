package com.electricitytheft;

import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.DayOfWeek;
import java.time.LocalDate;
import java.time.YearMonth;
import java.time.format.DateTimeFormatter;
import java.time.format.DateTimeParseException;
import java.time.format.ResolverStyle;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

/** Extracts 17 engineered electricity-consumption features per SGCC consumer. */
public final class FeatureExtractor {
    private FeatureExtractor() {}

    static final int CALCULATION_VERSION = 2;
    private static final int WINDOW = 30;
    private static final int MIN_MONTH_DAYS = 20;
    private static final double LOW_USAGE_FRACTION = 0.50;

    private record DatedColumn(String name, LocalDate day) {}

    public static Path extract(DevelopmentDataAccess access, PreprocessingVariant variant)
            throws IOException {
        return extractForPreview(access, variant).source();
    }

    // The desktop preview must consume the bytes emitted by this extraction.
    static VerifiedInput extractForPreview(DevelopmentDataAccess access, PreprocessingVariant variant)
            throws IOException {
        if (variant == null) throw new IllegalArgumentException("Choose CAPPED or UNCAPPED.");
        var source = access.input(variant.inputName());
        Path destination = access.output(variant.featureName());
        Path staged = access.newRun("extract").resolve(variant.featureName() + ".partial");
        var digest = DevelopmentDataAccess.sha256();
        writeFeatures(access, source, staged, digest);
        Files.move(staged, destination);
        return VerifiedInput.capture(destination, java.util.HexFormat.of().formatHex(digest.digest()));
    }

    private static void writeFeatures(DevelopmentDataAccess access, VerifiedInput source, Path destination,
                                      java.security.MessageDigest digest)
            throws IOException {
        String datePattern = "M/d/uuuu";
        DateTimeFormatter dateFormat = DateTimeFormatter.ofPattern(datePattern, Locale.US)
                .withResolverStyle(ResolverStyle.STRICT);
        CSVFormat csvFormat = CSVFormat.DEFAULT;

        try (Reader reader = source.reader();
             CSVParser parser = csvFormat.builder()
                     .setHeader().setSkipHeaderRecord(true).get().parse(reader);
             var stream = new java.security.DigestOutputStream(
                     Files.newOutputStream(destination, StandardOpenOption.CREATE_NEW), digest);
             Writer writer = new java.io.BufferedWriter(new java.io.OutputStreamWriter(stream, StandardCharsets.UTF_8));
             CSVPrinter csv = new CSVPrinter(writer, csvFormat)) {

            Map<String, Integer> columns = parser.getHeaderMap();
            List<String> originalHeaders = parser.getHeaderNames();
            if (columns.size() != originalHeaders.size())
                throw new IOException("Duplicate column names in CSV header.");
            if (!columns.containsKey("CONS_NO") || !columns.containsKey("FLAG"))
                throw new IOException("Required CONS_NO and FLAG columns are missing.");

            List<DatedColumn> dated = new ArrayList<>();
            Set<LocalDate> uniqueDays = new HashSet<>();
            for (String header : originalHeaders) {
                if (header.equals("CONS_NO") || header.equals("FLAG")) continue;
                LocalDate day;
                try {
                    day = LocalDate.parse(header.trim(), dateFormat);
                } catch (DateTimeParseException e) {
                    throw new IOException("Invalid date header '" + header
                            + "' (expected " + datePattern + ")", e);
                }
                if (!uniqueDays.add(day))
                    throw new IOException("Duplicate calendar date in headers: " + day);
                dated.add(new DatedColumn(header, day));
            }
            if (dated.isEmpty()) throw new IOException("No daily consumption columns found.");
            dated.sort((a, b) -> a.day().compareTo(b.day()));

            int n = dated.size();
            String[] names = new String[n];
            LocalDate[] days = new LocalDate[n];
            int[] lag7Index = new int[n];
            int[] continuityBreaks = new int[n + 1];
            Map<LocalDate, Integer> dayPositions = new HashMap<>();
            for (int i = 0; i < n; i++) {
                names[i] = dated.get(i).name();
                days[i] = dated.get(i).day();
                dayPositions.put(days[i], i);
                if (i > 0) {
                    continuityBreaks[i + 1] = continuityBreaks[i]
                            + (days[i - 1].plusDays(1).equals(days[i]) ? 0 : 1);
                }
            }
            Arrays.fill(lag7Index, -1);
            for (int i = 0; i < n; i++) {
                Integer previousWeek = dayPositions.get(days[i].minusDays(7));
                if (previousWeek != null) lag7Index[i] = previousWeek;
            }

            csv.printRecord("CONS_NO", "FLAG",
                    "MEAN", "STD_DEV", "MIN", "MAX", "MEDIAN", "CV", "PAR",
                    "SKEWNESS", "P10", "P90", "ZERO_READING_RATE",
                    "TREND", "LAG7_AUTOCORR", "WEEKEND_WEEKDAY_RATIO", "MONTHLY_VARIABILITY",
                    "MAX_ROLLING_DROP", "LONGEST_LOW_CONSUMPTION_STREAK");

            Set<String> seenConsumers = new HashSet<>();
            long processed = 0;
            for (CSVRecord row : parser) {
                if (row.size() != originalHeaders.size())
                    throw new IOException("Malformed CSV row " + row.getRecordNumber());
                String id = row.get("CONS_NO").trim();
                String flag = row.get("FLAG").trim();
                if (id.isEmpty() || !(flag.equals("0") || flag.equals("1")))
                    throw new IOException("Invalid consumer or fraud label at row " + row.getRecordNumber());
                var assignment = access.assignments().get(id);
                if (assignment == null || assignment.label() != Integer.parseInt(flag)) {
                    throw new IOException("Consumer or label differs from the frozen development split.");
                }

                if (!seenConsumers.add(id))
                    throw new IOException("Duplicate consumer ID in cleaned dataset: " + id);

                double[] consumption = new double[n];
                for (int i = 0; i < n; i++) {
                    String cell = row.get(names[i]).trim();
                    try {
                        consumption[i] = Double.parseDouble(cell);
                    } catch (NumberFormatException e) {
                        throw new IOException("Non-numeric consumption for consumer " + id
                                + " on " + days[i] + ": " + cell, e);
                    }
                    if (!Double.isFinite(consumption[i]) || consumption[i] < 0)
                        throw new IOException("Invalid consumption for consumer " + id
                                + " on " + days[i] + ": " + cell);
                }

                double[] f = calculateFeatures(consumption, days, lag7Index, continuityBreaks);
                List<Object> record = new ArrayList<>(f.length + 2);
                record.add(id);
                record.add(flag);
                for (double value : f) record.add(value);
                csv.printRecord(record);

                processed++;
                if (processed % 5000 == 0)
                    System.out.printf(Locale.US, "Processed %,d consumers%n", processed);
            }
            if (processed != access.assignments().size()) {
                throw new IOException("Incomplete development feature cohort.");
            }
        }
    }

    // Package-private for testing. Feature order must match the CSV header above.
    static double[] calculateFeatures(double[] v, LocalDate[] days,
                                      int[] lag7Index, int[] continuityBreaks) {
        int n = v.length;
        if (n == 0) throw new IllegalArgumentException("Empty consumption series");
        double[] sorted = v.clone();
        Arrays.sort(sorted);
        double min = sorted[0], max = sorted[n - 1];
        if (min < 0 || !Double.isFinite(max)) throw new IllegalArgumentException("Invalid consumption");
        int zeroCount = 0;
        for (double x : v) if (x == 0) zeroCount++;

        // Center in units of the observed range. Tiny but distinct readings remain distinct.
        double[] centered = v.clone();
        double range = max - min;
        double mean = min + range * center(centered, min, range);
        double m2 = 0, m3 = 0;
        for (double x : centered) {
            m2 += x * x;
            m3 += x * x * x;
        }
        double sigma = Math.sqrt(m2 / n);
        double sd = range * sigma;
        double median, p10, p90;
        median = percentile(sorted, 0.50);
        p10 = percentile(sorted, 0.10);
        p90 = percentile(sorted, 0.90);
        double cv = mean > 0 ? sd / mean : 0;
        double par = mean > 0 ? max / mean : 0;
        double skewness = sigma == 0 ? 0 : (m3 / n) / (sigma * sigma * sigma);
        double zeroRate = (double) zeroCount / n;

        // Least-squares trend per actual calendar day, not merely per column position.
        double timeMean = 0;
        long origin = days[0].toEpochDay();
        for (LocalDate day : days) timeMean += day.toEpochDay() - origin;
        timeMean /= n;
        double trendNum = 0, trendDen = 0;
        for (int i = 0; i < n; i++) {
            double dx = days[i].toEpochDay() - origin - timeMean;
            trendNum += dx * centered[i];
            trendDen += dx * dx;
        }
        double trend = trendDen > 0 ? (trendNum / trendDen) * range : 0;

        // Pearson correlation of observed dates exactly 7 calendar days apart.
        int pairs = 0;
        for (int index : lag7Index) if (index >= 0) pairs++;
        double lag = 0;
        if (pairs >= 2) {
            double[] x = new double[pairs], y = new double[pairs];
            for (int i = 0, j = 0; i < n; i++) {
                if (lag7Index[i] < 0) continue;
                x[j] = v[i];
                y[j++] = v[lag7Index[i]];
            }
            normalize(x);
            normalize(y);
            double cov = 0, vx = 0, vy = 0;
            for (int i = 0; i < pairs; i++) {
                cov += x[i] * y[i];
                vx += x[i] * x[i];
                vy += y[i] * y[i];
            }
            if (vx > 0 && vy > 0) lag = Math.clamp(cov / Math.sqrt(vx * vy), -1, 1);
        }

        // Calendar-based weekend/weekday consumption ratio.
        double weekdaySum = 0, weekendSum = 0;
        int weekdayDays = 0, weekendDays = 0;
        Map<YearMonth, double[]> monthly = new LinkedHashMap<>();
        for (int i = 0; i < n; i++) {
            DayOfWeek dayOfWeek = days[i].getDayOfWeek();
            if (dayOfWeek == DayOfWeek.SATURDAY || dayOfWeek == DayOfWeek.SUNDAY) {
                weekendSum += v[i];
                weekendDays++;
            } else {
                weekdaySum += v[i];
                weekdayDays++;
            }
            double[] bucket = monthly.computeIfAbsent(YearMonth.from(days[i]), m -> new double[2]);
            bucket[0] += v[i];
            bucket[1]++;
        }
        double weekdayMean = weekdayDays > 0 ? weekdaySum / weekdayDays : 0;
        double weekendMean = weekendDays > 0 ? weekendSum / weekendDays : 0;
        // Zero denotes unavailable when weekday mean is zero; keep this convention documented.
        double weekendWeekdayRatio = weekdayMean > 0 && weekendDays > 0
                ? weekendMean / weekdayMean : 0;

        // Coefficient of variation across approximate calendar-month means.
        // Require at least 20 available days per included month to reduce edge bias.
        List<Double> monthMeans = new ArrayList<>();
        for (double[] bucket : monthly.values()) {
            if (bucket[1] >= MIN_MONTH_DAYS)
                monthMeans.add(bucket[0] / bucket[1]);
        }
        double monthlyVariability = 0;
        if (monthMeans.size() >= 2 && range != 0) {
            double[] months = monthMeans.stream().mapToDouble(Double::doubleValue).toArray();
            double mu = Arrays.stream(months).average().orElseThrow();
            if (mu > 0) {
                double variance = 0;
                for (double x : months) variance += Math.pow((x - mu) / mu, 2);
                monthlyVariability = Math.sqrt(variance / months.length);
            }
        }

        // Largest relative drop from one 30-day period to the immediately following 30 days,
        // anywhere in the sequence. Skip 60-day windows containing missing calendar dates.
        double maxRollingDrop = 0;
        for (int start = 0; start + 2 * WINDOW <= n; start++) {
            int end = start + 2 * WINDOW;
            if (continuityBreaks[end] != continuityBreaks[start + 1]) continue;
            // Local sums avoid cancellation after a large earlier spike.
            double previousMean = 0, followingMean = 0;
            for (int j = start; j < start + WINDOW; j++) {
                previousMean += v[j] / WINDOW;
                followingMean += v[j + WINDOW] / WINDOW;
            }
            if (previousMean > 0) {
                double drop = (previousMean - followingMean) / previousMean;
                maxRollingDrop = Math.max(maxRollingDrop, drop);
            }
        }

        // Longest calendar-consecutive streak below 50% of the consumer's median.
        // Median=0: no meaningful below-median threshold, hence return 0.
        int currentStreak = 0, longestStreak = 0;
        if (median > 0) {
            double lowThreshold = LOW_USAGE_FRACTION * median;
            for (int i = 0; i < n; i++) {
                boolean consecutive = i == 0 || days[i - 1].plusDays(1).equals(days[i]);
                if (v[i] < lowThreshold) {
                    currentStreak = consecutive ? currentStreak + 1 : 1;
                    longestStreak = Math.max(longestStreak, currentStreak);
                } else {
                    currentStreak = 0;
                }
            }
        }

        double[] features = {mean, sd, min, max, median, cv, par,
                skewness, p10, p90, zeroRate,
                trend, lag, weekendWeekdayRatio, monthlyVariability,
                maxRollingDrop, longestStreak};
        for (double value : features) {
            if (!Double.isFinite(value) || Math.abs(value) > Float.MAX_VALUE)
                throw new IllegalArgumentException("Feature outside finite model range");
        }
        return features;
    }

    private static void normalize(double[] values) {
        var stats = Arrays.stream(values).summaryStatistics();
        center(values, stats.getMin(), stats.getMax() - stats.getMin());
    }

    private static double center(double[] values, double min, double range) {
        if (range == 0) {
            Arrays.fill(values, 0);
            return 0;
        }
        for (int i = 0; i < values.length; i++) values[i] = (values[i] - min) / range;
        double mean = Arrays.stream(values).average().orElseThrow();
        for (int i = 0; i < values.length; i++) values[i] -= mean;
        return mean;
    }

    /** Linear interpolation between adjacent sorted observations. */
    private static double percentile(double[] sorted, double fraction) {
        double position = (sorted.length - 1) * fraction;
        int lo = (int) Math.floor(position);
        int hi = (int) Math.ceil(position);
        double part = position - lo;
        return sorted[lo] + part * (sorted[hi] - sorted[lo]);
    }

    public static void main(String[] args) throws IOException {
        PreprocessingVariant variant = PreprocessingVariant.fromArgs(args);
        extract(DevelopmentDataAccess.open(), variant);
    }
}
