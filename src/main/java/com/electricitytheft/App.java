
package com.electricitytheft;

import java.awt.BorderLayout;
import java.awt.CardLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Desktop;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridLayout;
import java.awt.event.ActionListener;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.io.File;
import java.io.IOException;
import java.io.Reader;
import java.io.Writer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.BoxLayout;
import javax.swing.JButton;
import javax.swing.JFileChooser;
import javax.swing.JFrame;
import javax.swing.JLabel;
import javax.swing.JOptionPane;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTable;
import javax.swing.JTextArea;
import javax.swing.ListSelectionModel;
import javax.swing.SwingConstants;
import javax.swing.SwingUtilities;
import javax.swing.SwingWorker;
import javax.swing.border.EmptyBorder;
import javax.swing.table.DefaultTableCellRenderer;
import javax.swing.table.DefaultTableModel;

import org.apache.commons.csv.CSVFormat;
import org.apache.commons.csv.CSVParser;
import org.apache.commons.csv.CSVPrinter;
import org.apache.commons.csv.CSVRecord;

/**
 * Electricity Theft Detection System.
 * Swing UI, dataset exploration and imported model predictions.
 */
public class App extends JFrame {

    private static final Color NAVY = new Color(22, 34, 57);
    private static final Color BLUE = new Color(43, 107, 205);
    private static final Color BG = new Color(245, 248, 252);
    private static final Color MUTED = new Color(93, 105, 124);

    private static final String[] FEATURES =
            XGBoostDataLoader.FEATURE_NAMES.clone();

    private static final String[] PAGES = {
        "Dataset Management",
        "Cleaning Report",
        "Feature Extraction",
        "Consumer Analysis",
        "Theft Detection",
        "Alerts",
        "Model Evaluation",
        "Dashboard",
        "Reports"
    };

    private final CardLayout cards = new CardLayout();
    private final JPanel screens = new JPanel(cards);
    private final Map<String, JButton> menu = new LinkedHashMap<>();

    private final JLabel status = new JLabel("No dataset loaded");
    private final JLabel fileLabel = new JLabel("No dataset selected");

    private final JLabel datasetSummary =
            new JLabel("Select a raw SGCC CSV to begin.");

    private final JLabel inputRowsLabel = new JLabel("—");
    private final JLabel retainedRowsLabel = new JLabel("—");
    private final JLabel removedRowsLabel = new JLabel("—");

    private final JLabel featureSummary =
            new JLabel("No extracted features loaded.");

    private final JTextArea cleaningReport =
            new JTextArea("No cleaning run yet.");

    private DataCleaner.CleaningResult lastCleaning;

    private final JLabel qualityLabel =
            new JLabel("No cleaning run yet.");

    private final DefaultTableModel featuresModel =
            model("Feature", "Status", "Missing cells");

    private final DefaultTableModel consumerModel =
            model("Consumer ID", "Known dataset label",
                  "Feature count", "Missing values");

    private final DefaultTableModel alertsModel =
            model("Consumer ID", "Category", "Details", "Status");

    private final DefaultTableModel detectionModel =
            model("Consumer ID", "Tier 1 score",
                  "Tier 2 result", "Case status");

    private final JLabel[] qualityValues = new JLabel[5];

    private final String[] qualityNames = {
        "Missing readings found",
        "Invalid readings found",
        "Duplicate rows removed",
        "Empty rows removed",
        "Outliers capped"
    };

    private final JLabel detectionInfo = new JLabel(
            "No model predictions loaded. Dataset labels are not predictions.");

    private final JLabel evaluationInfo = new JLabel(
            "Evaluation unavailable: provide held-out predictions and ground-truth labels.");

    private final JLabel overview =
            new JLabel("No analysis has been run.");

    private final JLabel consumerDetail =
            new JLabel("Choose a consumer to inspect their source feature values.");

    private final JTextArea featureDetail = new JTextArea();

    private final JTable consumersTable = table(consumerModel);
    private final JTable alertsTable = table(alertsModel);
    private final JTable detectionTable = table(detectionModel);

    private final List<Consumer> consumers = new ArrayList<>();
    private final List<Alert> alerts = new ArrayList<>();

    private String[] headers = new String[0];
    private long[] qualityCounts = new long[5];
    private boolean predictionsImported = false;

    public App() {
        super("Electricity Theft Detection System");

        setSize(1250, 790);
        setMinimumSize(new Dimension(980, 630));
        setLocationRelativeTo(null);
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setLayout(new BorderLayout());

        screens.setBackground(BG);

        registerPages();

        add(sidebar(), BorderLayout.WEST);
        add(screens, BorderLayout.CENTER);

        status.setBorder(new EmptyBorder(8, 16, 8, 16));
        add(status, BorderLayout.SOUTH);

        showPage(PAGES[0]);
    }

    private void registerPages() {
        screens.add(datasetPage(), "Dataset Management");
        screens.add(cleaningPage(), "Cleaning Report");
        screens.add(featurePage(), "Feature Extraction");
        screens.add(consumerPage(), "Consumer Analysis");
        screens.add(detectionPage(), "Theft Detection");
        screens.add(alertsPage(), "Alerts");
        screens.add(evaluationPage(), "Model Evaluation");
        screens.add(dashboardPage(), "Dashboard");
        screens.add(reportsPage(), "Reports");
    }

    private JPanel sidebar() {
        JPanel sidebar = new JPanel();

        sidebar.setLayout(new BoxLayout(sidebar, BoxLayout.Y_AXIS));
        sidebar.setBackground(NAVY);
        sidebar.setPreferredSize(new Dimension(222, 0));
        sidebar.setBorder(new EmptyBorder(23, 12, 12, 12));

        JLabel brand = new JLabel("ELECTRICITY THEFT");
        brand.setForeground(Color.WHITE);
        brand.setFont(new Font("SansSerif", Font.BOLD, 17));
        brand.setAlignmentX(Component.LEFT_ALIGNMENT);

        sidebar.add(brand);

        JLabel sub = new JLabel("Detection System");
        sub.setForeground(new Color(177, 194, 218));
        sub.setAlignmentX(Component.LEFT_ALIGNMENT);

        sidebar.add(sub);
        sidebar.add(Box.createVerticalStrut(24));

        for (String name : PAGES) {
            JButton b = new JButton(name);

            b.setFont(new Font("SansSerif", Font.PLAIN, 13));
            b.setMaximumSize(
                    new Dimension(Integer.MAX_VALUE, 38));

            b.setAlignmentX(Component.LEFT_ALIGNMENT);
            b.setHorizontalAlignment(SwingConstants.LEFT);
            b.setBorder(new EmptyBorder(10, 13, 10, 8));
            b.setFocusPainted(false);
            b.setOpaque(true);
            b.setForeground(Color.WHITE);

            b.addActionListener(e -> showPage(name));

            menu.put(name, b);
            sidebar.add(b);
            sidebar.add(Box.createVerticalStrut(5));
        }

        sidebar.add(Box.createVerticalGlue());
        return sidebar;
    }

    private void showPage(String name) {
        cards.show(screens, name);

        for (Map.Entry<String, JButton> e : menu.entrySet()) {
            e.getValue().setBackground(
                    e.getKey().equals(name)
                            ? BLUE
                            : new Color(39, 54, 78));
        }
    }

    private JPanel page(String title, String subtitle) {
        JPanel p = new JPanel(new BorderLayout(0, 15));

        p.setBackground(BG);
        p.setBorder(new EmptyBorder(24, 25, 22, 25));

        JPanel header = new JPanel();
        header.setOpaque(false);
        header.setLayout(new BoxLayout(header, BoxLayout.Y_AXIS));

        JLabel t = new JLabel(title);
        t.setFont(new Font("SansSerif", Font.BOLD, 26));
        t.setForeground(NAVY);

        JLabel st = new JLabel(subtitle);
        st.setForeground(MUTED);

        header.add(t);
        header.add(Box.createVerticalStrut(5));
        header.add(st);

        p.add(header, BorderLayout.NORTH);
        return p;
    }

    private JPanel panel() {
        JPanel p = new JPanel(new BorderLayout(8, 10));
        p.setBackground(Color.WHITE);

        p.setBorder(BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(
                        new Color(222, 229, 239)),
                new EmptyBorder(16, 16, 16, 16)));

        return p;
    }

    private static DefaultTableModel model(String... cols) {
        return new DefaultTableModel(cols, 0) {
            @Override
            public boolean isCellEditable(int r, int c) {
                return false;
            }
        };
    }

    private static JTable table(DefaultTableModel m) {
        JTable t = new JTable(m);

        t.setRowHeight(31);
        t.setAutoCreateRowSorter(true);
        t.setSelectionMode(ListSelectionModel.SINGLE_SELECTION);

        t.getTableHeader().setReorderingAllowed(false);
        t.getTableHeader().setBackground(
                new Color(237, 242, 249));
        t.getTableHeader().setForeground(NAVY);
        t.getTableHeader().setFont(
                new Font("SansSerif", Font.BOLD, 12));

        t.setShowVerticalLines(false);
        t.setGridColor(new Color(232, 237, 245));
        t.setSelectionBackground(new Color(219, 232, 252));
        t.setSelectionForeground(NAVY);
        t.setFont(new Font("SansSerif", Font.PLAIN, 12));

        DefaultTableCellRenderer renderer =
                new DefaultTableCellRenderer() {
                    @Override
                    public Component getTableCellRendererComponent(
                            JTable tbl,
                            Object val,
                            boolean selected,
                            boolean focused,
                            int row,
                            int col) {

                        Component c =
                                super.getTableCellRendererComponent(
                                        tbl, val, selected,
                                        focused, row, col);

                        if (!selected) {
                            c.setBackground(
                                    row % 2 == 0
                                            ? Color.WHITE
                                            : new Color(249, 251, 254));
                        }

                        setBorder(new EmptyBorder(0, 10, 0, 7));
                        return c;
                    }
                };

        t.setDefaultRenderer(Object.class, renderer);
        return t;
    }

    private static JScrollPane scroll(JTable table) {
        return new JScrollPane(table);
    }

    private static JButton button(
            String title, ActionListener action) {

        JButton b = new JButton(title);

        b.setBackground(BLUE);
        b.setForeground(Color.WHITE);
        b.setFocusPainted(false);
        b.setOpaque(true);
        b.setBorder(new EmptyBorder(10, 16, 10, 16));

        b.setCursor(new java.awt.Cursor(
                java.awt.Cursor.HAND_CURSOR));

        b.addActionListener(action);
        return b;
    }

    private static JLabel section(String text) {
        JLabel label = new JLabel(text);
        label.setFont(new Font("SansSerif", Font.BOLD, 16));
        return label;
    }

    // DATASET MANAGEMENT

    private JPanel datasetPage() {
        JPanel p = page(
                "Dataset Management",
                "Import raw SGCC data and prepare it for analysis.");

        JPanel body = new JPanel();
        body.setOpaque(false);
        body.setLayout(new BoxLayout(body, BoxLayout.Y_AXIS));

        JPanel upload = panel();
        upload.add(section("Import dataset"), BorderLayout.NORTH);

        JPanel uploadLine = new JPanel(
                new FlowLayout(FlowLayout.LEFT, 12, 8));

        uploadLine.setOpaque(false);
        uploadLine.add(button(
                "Upload and process CSV", e -> chooseCsv()));
        uploadLine.add(fileLabel);

        upload.add(uploadLine, BorderLayout.CENTER);
        upload.setPreferredSize(new Dimension(0, 118));
        upload.setMaximumSize(
                new Dimension(Integer.MAX_VALUE, 118));
        upload.setAlignmentX(Component.LEFT_ALIGNMENT);

        body.add(upload);
        body.add(Box.createVerticalStrut(15));

        JPanel summary =
                new JPanel(new GridLayout(1, 3, 14, 0));

        summary.setOpaque(false);

        summary.add(summaryCard(
                "Input records", inputRowsLabel));

        summary.add(summaryCard(
                "Retained records", retainedRowsLabel));

        summary.add(summaryCard(
                "Removed records", removedRowsLabel));

        summary.setPreferredSize(new Dimension(0, 105));
        summary.setMaximumSize(
                new Dimension(Integer.MAX_VALUE, 105));
        summary.setAlignmentX(Component.LEFT_ALIGNMENT);

        body.add(summary);
        body.add(Box.createVerticalStrut(15));

        JPanel note = panel();
        note.add(section("Processing status"), BorderLayout.NORTH);

        datasetSummary.setForeground(MUTED);
        note.add(datasetSummary, BorderLayout.CENTER);

        JPanel actions = new JPanel(
                new FlowLayout(FlowLayout.LEFT, 10, 2));

        actions.setOpaque(false);

        actions.add(button(
                "View extracted features",
                e -> showPage("Feature Extraction")));

        actions.add(button(
                "View cleaning report",
                e -> showPage("Cleaning Report")));

        note.add(actions, BorderLayout.SOUTH);
        note.setPreferredSize(new Dimension(0, 145));
        note.setMaximumSize(
                new Dimension(Integer.MAX_VALUE, 145));
        note.setAlignmentX(Component.LEFT_ALIGNMENT);

        body.add(note);
        p.add(body, BorderLayout.CENTER);

        return p;
    }

    private JPanel summaryCard(String name, JLabel value) {
        JPanel card = panel();

        JLabel title = new JLabel(name);
        title.setForeground(MUTED);
        title.setFont(new Font("SansSerif", Font.PLAIN, 13));

        value.setFont(new Font("SansSerif", Font.BOLD, 27));
        value.setForeground(NAVY);

        card.add(title, BorderLayout.NORTH);
        card.add(value, BorderLayout.CENTER);
        card.setPreferredSize(new Dimension(150, 105));

        return card;
    }

    // CLEANING REPORT

    private JPanel cleaningPage() {
        JPanel p = page(
                "Cleaning Report",
                "Detailed data-quality results and generated files.");

        JPanel body = new JPanel(new BorderLayout(12, 12));
        body.setOpaque(false);

        JPanel metrics = panel();
        metrics.add(
                section("Data-quality indicators"),
                BorderLayout.NORTH);

        JPanel indicatorList =
                new JPanel(new GridLayout(5, 1, 0, 9));

        indicatorList.setOpaque(false);

        for (int i = 0; i < qualityValues.length; i++) {
            qualityValues[i] = new JLabel(
                    qualityNames[i] + ": —");
            qualityValues[i].setForeground(NAVY);
            indicatorList.add(qualityValues[i]);
        }

        metrics.add(indicatorList, BorderLayout.CENTER);

        qualityLabel.setForeground(MUTED);
        metrics.add(qualityLabel, BorderLayout.SOUTH);

        JPanel details = panel();
        details.add(
                section("Cleaning details"),
                BorderLayout.NORTH);

        cleaningReport.setEditable(false);
        cleaningReport.setFont(
                new Font(Font.MONOSPACED, Font.PLAIN, 12));

        cleaningReport.setBackground(Color.WHITE);
        cleaningReport.setBorder(
                new EmptyBorder(7, 5, 7, 5));

        details.add(
                new JScrollPane(cleaningReport),
                BorderLayout.CENTER);

        JPanel split =
                new JPanel(new GridLayout(1, 2, 12, 12));

        split.setOpaque(false);
        split.add(metrics);
        split.add(details);

        body.add(split, BorderLayout.CENTER);

        JPanel files = panel();
        JPanel exports = new JPanel(
                new FlowLayout(FlowLayout.LEFT, 10, 0));

        exports.setOpaque(false);

        exports.add(button(
                "Open full report",
                e -> openProducedFile(
                        lastCleaning == null
                                ? null : lastCleaning.report)));

        exports.add(button(
                "Open cleaned CSV",
                e -> openProducedFile(
                        lastCleaning == null
                                ? null : lastCleaning.cleaned)));

        exports.add(button(
                "Open change log",
                e -> openProducedFile(
                        lastCleaning == null
                                ? null : lastCleaning.log)));

        files.add(exports, BorderLayout.CENTER);
        body.add(files, BorderLayout.SOUTH);

        p.add(body, BorderLayout.CENTER);
        return p;
    }

    // FEATURE EXTRACTION

    private JPanel featurePage() {
        JPanel p = page(
                "Feature Extraction",
                "Features produced for the Tier 1 XGBoost screener.");

        JPanel card = panel();

        card.add(
                section("Extracted feature availability"),
                BorderLayout.NORTH);

        card.add(
                scroll(table(featuresModel)),
                BorderLayout.CENTER);

        JPanel info =
                new JPanel(new GridLayout(2, 1, 0, 6));

        info.setOpaque(false);
        featureSummary.setForeground(NAVY);
        info.add(featureSummary);

        JLabel hint = new JLabel(
                "Individual feature values are available under Consumer Analysis.");

        hint.setForeground(MUTED);
        info.add(hint);

        card.add(info, BorderLayout.SOUTH);
        p.add(card, BorderLayout.CENTER);

        return p;
    }

    // CONSUMER ANALYSIS

    private JPanel consumerPage() {
        JPanel p = page(
                "Consumer Analysis",
                "Select or double-click an individual consumer to inspect their data.");

        JPanel split =
                new JPanel(new GridLayout(1, 2, 12, 12));

        split.setOpaque(false);

        JPanel left = panel();
        left.add(
                section("Consumers (dataset labels, not predictions)"),
                BorderLayout.NORTH);

        left.add(
                scroll(consumersTable),
                BorderLayout.CENTER);

        JPanel right = panel();
        right.add(consumerDetail, BorderLayout.NORTH);

        featureDetail.setEditable(false);
        featureDetail.setFont(
                new Font(Font.MONOSPACED, Font.PLAIN, 13));

        right.add(
                new JScrollPane(featureDetail),
                BorderLayout.CENTER);

        split.add(left);
        split.add(right);
        p.add(split, BorderLayout.CENTER);

        consumersTable.getSelectionModel()
                .addListSelectionListener(e -> {

                    if (!e.getValueIsAdjusting()
                            && consumersTable.getSelectedRow() >= 0) {

                        int viewRow =
                                consumersTable.getSelectedRow();

                        String id = consumersTable
                                .getValueAt(viewRow, 0).toString();

                        showConsumer(id);
                    }
                });

        return p;
    }

    // THEFT DETECTION

    private JPanel detectionPage() {
        JPanel p = page(
                "Theft Detection",
                "XGBoost screening → Top-K selection → LSTM temporal refinement.");

        JPanel top = panel();
        top.add(section("Model pipeline"), BorderLayout.NORTH);

        top.add(
                new JLabel(
                        "Tier 1: XGBoost  →  Top-K suspicious consumers  →  Tier 2: LSTM  →  Review queue"),
                BorderLayout.CENTER);

        top.add(detectionInfo, BorderLayout.SOUTH);

        JPanel grid = panel();
        grid.add(
                section("Predicted cases (not verified theft)"),
                BorderLayout.NORTH);

        grid.add(
                scroll(detectionTable),
                BorderLayout.CENTER);

        JPanel bottom =
                new JPanel(new FlowLayout(FlowLayout.LEFT));

        bottom.setOpaque(false);

        bottom.add(button(
                "Import prediction CSV",
                e -> choosePredictions()));

        bottom.add(new JLabel(
                "Columns: CONS_NO, TIER1_SCORE, TIER2_SCORE, PREDICTION, optionally TRUE_LABEL"));

        grid.add(bottom, BorderLayout.SOUTH);

        JPanel body =
                new JPanel(new BorderLayout(12, 12));

        body.setOpaque(false);
        body.add(top, BorderLayout.NORTH);
        body.add(grid, BorderLayout.CENTER);

        p.add(body, BorderLayout.CENTER);

        detectionTable.addMouseListener(new MouseAdapter() {
            @Override
            public void mouseClicked(MouseEvent e) {

                if (e.getClickCount() == 2
                        && detectionTable.getSelectedRow() >= 0) {

                    String id = detectionTable.getValueAt(
                            detectionTable.getSelectedRow(), 0
                    ).toString();

                    selectConsumer(id);
                    showPage("Consumer Analysis");
                }
            }
        });

        return p;
    }

    // ALERTS

    private JPanel alertsPage() {
        JPanel p = page(
                "Alerts",
                "Data-quality alerts and investigation queue. Model alerts require imported predictions.");

        JPanel card = panel();

        card.add(
                section("Alerts"),
                BorderLayout.NORTH);

        card.add(
                scroll(alertsTable),
                BorderLayout.CENTER);

        JPanel bottom =
                new JPanel(new FlowLayout(FlowLayout.LEFT));

        bottom.setOpaque(false);

        bottom.add(button(
                "Acknowledge selected",
                e -> changeAlert("Acknowledged")));

        bottom.add(button(
                "Under review",
                e -> changeAlert("Under Review")));

        bottom.add(button(
                "Resolved",
                e -> changeAlert("Resolved")));

        card.add(bottom, BorderLayout.SOUTH);
        p.add(card, BorderLayout.CENTER);

        return p;
    }

    // MODEL EVALUATION

    private JPanel evaluationPage() {
        JPanel p = page(
                "Model Evaluation",
                "Scores must come from held-out ground-truth labels and real predictions.");

        JPanel card = panel();

        card.add(
                section("Evaluation summary"),
                BorderLayout.NORTH);

        JTextArea explanation = new JTextArea("""
                Metrics: accuracy, precision, recall, F1,
                false-positive rate, and confusion matrix.

                Additional model integration:
                PR-AUC, ROC-AUC, Precision@K,
                Recall@K and runtime.

                No scores are invented.
                Import model output with TRUE_LABEL
                to calculate binary classification metrics.
                """);

        explanation.setEditable(false);
        explanation.setOpaque(false);
        explanation.setLineWrap(true);
        explanation.setWrapStyleWord(true);

        JPanel center =
                new JPanel(new BorderLayout(10, 15));

        center.setOpaque(false);

        center.add(
                evaluationInfo,
                BorderLayout.NORTH);

        center.add(
                explanation,
                BorderLayout.CENTER);

        card.add(center, BorderLayout.CENTER);
        p.add(card, BorderLayout.CENTER);

        return p;
    }

    // DASHBOARD

    private JPanel dashboardPage() {
        JPanel p = page(
                "Dashboard",
                "Summary of imported data and completed analysis runs.");

        JPanel card = panel();

        card.add(
                section("Analysis overview"),
                BorderLayout.NORTH);

        card.add(
                overview,
                BorderLayout.CENTER);

        JLabel label = new JLabel(
                "Dataset counts, model predictions and confirmed inspections must remain distinct.");

        label.setForeground(MUTED);
        card.add(label, BorderLayout.SOUTH);

        p.add(card, BorderLayout.CENTER);
        return p;
    }

    // REPORTS

    private JPanel reportsPage() {
        JPanel p = page(
                "Reports",
                "Export the data actually loaded into the application.");

        JPanel card = panel();

        card.add(
                section("Available exports"),
                BorderLayout.NORTH);

        JPanel buttons =
                new JPanel(new GridLayout(4, 1, 12, 12));

        buttons.setOpaque(false);

        buttons.add(button(
                "Export dataset quality summary (CSV)",
                e -> exportQuality()));

        buttons.add(button(
                "Export consumer feature records (CSV)",
                e -> exportConsumers()));

        buttons.add(button(
                "Export alert queue (CSV)",
                e -> exportAlerts()));

        buttons.add(button(
                "Export predicted case list (CSV)",
                e -> exportPredictions()));

        card.add(buttons, BorderLayout.CENTER);

        card.add(
                new JLabel(
                        "PDF investigation reports can be added after the reporting library and model evidence are integrated."),
                BorderLayout.SOUTH);

        p.add(card, BorderLayout.CENTER);
        return p;
    }

    // DATASET LOADING

    private void chooseCsv() {
        JFileChooser chooser = new JFileChooser();

        if (chooser.showOpenDialog(this)
                == JFileChooser.APPROVE_OPTION) {

            loadAsync(chooser.getSelectedFile().toPath());
        }
    }

    private static final class WorkflowResult {
        DataCleaner.CleaningResult cleaning;
        Path features;
        LoadResult dataset;
    }

    private void loadAsync(Path path) {
        status.setText(
                "Cleaning raw SGCC: "
                        + path.getFileName()
                        + " ... (may take a while)");

        new SwingWorker<WorkflowResult, Void>() {

            @Override
            protected WorkflowResult doInBackground()
                    throws Exception {

                WorkflowResult result = new WorkflowResult();

                Path dir = Paths.get("dataset");

                result.cleaning =
                        DataCleaner.clean(path, dir);

                result.features =
                        FeatureExtractor.extract(
                                result.cleaning.cleaned,
                                dir.resolve("sgcc_features.csv"));

                result.dataset =
                        parseDataset(result.features);

                return result;
            }

            @Override
            protected void done() {
                try {
                    WorkflowResult result = get();

                    applyDataset(
                            result.features,
                            result.dataset);

                    showCleaningResults(result.cleaning);

                    status.setText(
                            "Cleaning and feature extraction complete — "
                                    + result.cleaning.retainedRows
                                    + " consumers retained.");

                } catch (InterruptedException ex) {

                    Thread.currentThread().interrupt();
                    status.setText("Processing interrupted.");

                } catch (java.util.concurrent.ExecutionException ex) {

                    Throwable cause = ex.getCause();
                    status.setText("Cleaning failed.");

                    JOptionPane.showMessageDialog(
                            App.this,
                            cause != null
                                    ? cause.getMessage()
                                    : ex.getMessage(),
                            "SGCC processing error",
                            JOptionPane.ERROR_MESSAGE);
                }
            }

        }.execute();
    }

    private void showCleaningResults(
            DataCleaner.CleaningResult c) {

        lastCleaning = c;

        qualityCounts = new long[]{
            c.missingFound,
            c.invalidFound,
            c.removedDuplicates,
            c.removedEmpty,
            c.outliersCapped
        };

        for (int i = 0; i < qualityCounts.length; i++) {
            qualityValues[i].setText(
                    qualityNames[i] + ": "
                            + String.format("%,d", qualityCounts[i]));
        }

        qualityLabel.setText(
                "Raw SGCC counts (not missing feature columns).");

        fileLabel.setText(
                c.input.getFileName().toString());

        inputRowsLabel.setText(
                String.format("%,d", c.inputRows));

        retainedRowsLabel.setText(
                String.format("%,d", c.retainedRows));

        removedRowsLabel.setText(
                String.format("%,d",
                        c.inputRows - c.retainedRows));

        datasetSummary.setText(
                String.format(
                        "Ready — %d of %d model features available.",
                        countFeatureHeaders(),
                        FEATURES.length));

        cleaningReport.setText(
                c.summary() + "\n"
                + "Rows removed — empty: " + c.removedEmpty
                + ", duplicates: " + c.removedDuplicates
                + ", invalid metadata: " + c.removedMetadata
                + "\n"
                + "Missing repaired: " + c.missingFilled
                + " | Invalid repaired: " + c.invalidFilled
                + " | Outliers capped: " + c.outliersCapped
                + "\n"
                + "Normal retained: " + c.normalRows
                + " | Theft-labelled retained: " + c.fraudRows
                + "\n"
                + "Cleaned CSV: " + c.cleaned
                + "\n"
                + "Detailed changes: " + c.log
                + "\n"
                + "Full report: " + c.report);

        cleaningReport.setCaretPosition(0);
    }

    private void openProducedFile(Path path) {
        if (path == null || !Files.isRegularFile(path)) {

            JOptionPane.showMessageDialog(
                    this, "Run cleaning first.");

            return;
        }

        try {
            Desktop.getDesktop().open(path.toFile());

        } catch (IOException | UnsupportedOperationException ex) {

            JOptionPane.showMessageDialog(
                    this,
                    "File location: " + path.toAbsolutePath());
        }
    }

    // DATA MODELS

    private static class Consumer {
        String id;
        String label;

        LinkedHashMap<String, String> values =
                new LinkedHashMap<>();

        int missing;
        int invalid;

        Consumer(String id, String label) {
            this.id = id;
            this.label = label;
        }
    }

    private static class Alert {
        String id;
        String kind;
        String details;
        String status = "New";

        Alert(String id, String kind, String details) {
            this.id = id;
            this.kind = kind;
            this.details = details;
        }
    }

    private static class LoadResult {
        List<Consumer> consumers = new ArrayList<>();
        List<Alert> alerts = new ArrayList<>();

        long[] quality = new long[5];
        long[] missingByFeature =
                new long[FEATURES.length];

        String[] headers;
    }

    // FEATURE CSV PARSING

    private LoadResult parseDataset(Path path)
            throws IOException {

        LoadResult result = new LoadResult();
        Set<String> seen = new HashSet<>();

        try (
            Reader reader = Files.newBufferedReader(
                    path, StandardCharsets.UTF_8);

            CSVParser parser = CSVFormat.DEFAULT
                    .builder()
                    .setHeader()
                    .setSkipHeaderRecord(true)
                    .get()
                    .parse(reader)
        ) {

            Map<String, Integer> col =
                    parser.getHeaderMap();

            if (!col.containsKey("CONS_NO")
                    || !col.containsKey("FLAG")) {

                throw new IOException(
                        "CSV must have CONS_NO and FLAG headers.");
            }

            result.headers =
                    col.keySet().toArray(String[]::new);

            for (CSVRecord row : parser) {

                if (!row.isConsistent()) {
                    throw new IOException(
                            "Malformed row "
                                    + row.getRecordNumber());
                }

                String id = row.get("CONS_NO").trim();
                String flag = row.get("FLAG").trim();

                Consumer c = new Consumer(id, flag);

                if (!seen.add(id)) {
                    result.quality[2]++;

                    result.alerts.add(
                            new Alert(
                                    id,
                                    "Duplicate ID",
                                    "Repeated consumer identifier"));
                }

                if (!flag.equals("0")
                        && !flag.equals("1")) {

                    result.quality[4]++;

                    result.alerts.add(
                            new Alert(
                                    id,
                                    "Invalid label",
                                    "FLAG must be 0 or 1"));
                }

                for (int i = 0; i < FEATURES.length; i++) {

                    String feature = FEATURES[i];

                    String raw =
                            col.containsKey(feature)
                                    ? row.get(feature).trim()
                                    : "";

                    c.values.put(feature, raw);

                    if (raw.isBlank()
                            || raw.equalsIgnoreCase("nan")
                            || raw.equalsIgnoreCase("null")) {

                        c.missing++;
                        result.quality[0]++;
                        result.missingByFeature[i]++;

                    } else {

                        try {
                            double v = Double.parseDouble(raw);

                            if (!Double.isFinite(v)) {
                                throw new NumberFormatException();
                            }

                        } catch (NumberFormatException ex) {

                            c.invalid++;
                            result.quality[1]++;
                        }
                    }
                }

                if (c.missing + c.invalid > 0) {

                    result.quality[3]++;

                    result.alerts.add(
                            new Alert(
                                    id,
                                    "Data quality",
                                    c.missing + " missing / "
                                            + c.invalid
                                            + " invalid feature cells"));
                }

                result.consumers.add(c);
            }
        }

        return result;
    }

    // APPLY LOADED DATA

    private void applyDataset(
            Path path, LoadResult result) {

        headers = result.headers;

        consumers.clear();
        consumers.addAll(result.consumers);

        alerts.clear();
        alerts.addAll(result.alerts);

        qualityCounts = result.quality;

        predictionsImported = false;

        detectionModel.setRowCount(0);

        detectionInfo.setText(
                "No model predictions loaded. Dataset labels are not predictions.");

        evaluationInfo.setText(
                "Evaluation unavailable: provide held-out predictions and ground-truth labels.");

        consumerModel.setRowCount(0);
        featuresModel.setRowCount(0);

        for (Consumer c : consumers) {

            consumerModel.addRow(new Object[]{
                c.id,
                c.label,
                FEATURES.length - c.missing - c.invalid,
                c.missing
            });
        }

        for (int i = 0; i < FEATURES.length; i++) {

            boolean present =
                    Arrays.asList(headers).contains(FEATURES[i]);

            featuresModel.addRow(new Object[]{
                FEATURES[i],
                present ? "Available" : "Not found",
                result.missingByFeature[i]
            });
        }

        featureSummary.setText(
                String.format(
                        "%d of %d model features found in %,d consumer records.",
                        countFeatureHeaders(),
                        FEATURES.length,
                        consumers.size()));

        fileLabel.setText(
                path.getFileName().toString());

        datasetSummary.setText(
                String.format(
                        "%,d consumer records loaded.",
                        consumers.size()));

        status.setText(
                "Loaded: " + path.toAbsolutePath());

        refreshAlerts();
        refreshOverview();

        consumerDetail.setText("Choose a consumer");
        featureDetail.setText("");
    }

    private int countFeatureHeaders() {
        int n = 0;

        for (String f : FEATURES) {
            if (Arrays.asList(headers).contains(f)) {
                n++;
            }
        }

        return n;
    }

    // INDIVIDUAL CONSUMER ANALYSIS

    private void showConsumer(String id) {
        for (Consumer c : consumers) {

            if (c.id.equals(id)) {

                consumerDetail.setText(
                        "Consumer: " + c.id
                                + " | Dataset FLAG: " + c.label);

                StringBuilder s = new StringBuilder(
                        "Dataset label 0 = normal, 1 = theft "
                                + "(source data only)\n\n");

                for (Map.Entry<String, String> entry
                        : c.values.entrySet()) {

                    s.append(String.format(
                            "%-23s %s%n",
                            entry.getKey(),
                            entry.getValue().isEmpty()
                                    ? "(missing)"
                                    : entry.getValue()));
                }

                s.append("\nMissing feature cells: ")
                        .append(c.missing);

                s.append("\nInvalid cells: ")
                        .append(c.invalid);

                featureDetail.setText(s.toString());
                featureDetail.setCaretPosition(0);

                return;
            }
        }

        consumerDetail.setText(
                "No consumer found: " + id);

        featureDetail.setText("");
    }

    private void selectConsumer(String id) {

        for (int i = 0; i < consumersTable.getRowCount(); i++) {

            if (consumersTable.getValueAt(i, 0).equals(id)) {

                consumersTable.setRowSelectionInterval(i, i);

                consumersTable.scrollRectToVisible(
                        consumersTable.getCellRect(i, 0, true));

                break;
            }
        }

        showConsumer(id);
    }

    // ALERT HANDLING

    private void refreshAlerts() {
        alertsModel.setRowCount(0);

        for (Alert a : alerts) {

            alertsModel.addRow(new Object[]{
                a.id,
                a.kind,
                a.details,
                a.status
            });
        }
    }

    private void changeAlert(String state) {
        int view = alertsTable.getSelectedRow();

        if (view < 0) {
            return;
        }

        int index =
                alertsTable.convertRowIndexToModel(view);

        alerts.get(index).status = state;

        refreshAlerts();
        refreshOverview();
    }

    // DASHBOARD SUMMARY

    private void refreshOverview() {
        int suspected = 0;

        for (int i = 0; i < detectionModel.getRowCount(); i++) {

            if ("Flagged".equals(
                    detectionModel.getValueAt(i, 3))) {

                suspected++;
            }
        }

        long unresolved = alerts.stream()
                .filter(a -> !a.status.equals("Resolved"))
                .count();

        overview.setText(
                "Consumers loaded: "
                        + String.format("%,d", consumers.size())
                        + "  |  Predicted flags: "
                        + (predictionsImported
                                ? suspected
                                : "not available")
                        + "  |  Unresolved alerts: "
                        + unresolved
                        + "  |  Model status: "
                        + (predictionsImported
                                ? "Predictions imported"
                                : "Not connected"));
    }

    // PREDICTION IMPORT

    private void choosePredictions() {
        JFileChooser ch = new JFileChooser();

        if (ch.showOpenDialog(this)
                != JFileChooser.APPROVE_OPTION) {
            return;
        }

        try {
            importPredictions(
                    ch.getSelectedFile().toPath());

        } catch (IOException ex) {

            JOptionPane.showMessageDialog(
                    this,
                    ex.getMessage(),
                    "Prediction import error",
                    JOptionPane.ERROR_MESSAGE);
        }
    }

    private void importPredictions(Path path)
            throws IOException {

        DefaultTableModel tmp = model(
                "Consumer ID",
                "Tier 1 score",
                "Tier 2 result",
                "Case status");

        List<Alert> modelAlerts = new ArrayList<>();

        long tp = 0;
        long fp = 0;
        long tn = 0;
        long fn = 0;

        int labelled = 0;
        int flagged = 0;
        int records = 0;

        try (
            Reader r = Files.newBufferedReader(
                    path, StandardCharsets.UTF_8);

            CSVParser parser = CSVFormat.DEFAULT
                    .builder()
                    .setHeader()
                    .setSkipHeaderRecord(true)
                    .get()
                    .parse(r)
        ) {

            Set<String> h =
                    parser.getHeaderMap().keySet();

            for (String required : new String[]{
                    "CONS_NO",
                    "TIER1_SCORE",
                    "TIER2_SCORE",
                    "PREDICTION"
            }) {

                if (!h.contains(required)) {
                    throw new IOException(
                            "Missing prediction CSV column: "
                                    + required);
                }
            }

            for (CSVRecord row : parser) {

                String id = row.get("CONS_NO").trim();
                String pred = row.get("PREDICTION").trim();

                if (!pred.equals("0")
                        && !pred.equals("1")) {

                    throw new IOException(
                            "PREDICTION must be 0 or 1 at row "
                                    + row.getRecordNumber());
                }

                double t1 = Double.parseDouble(
                        row.get("TIER1_SCORE"));

                double t2 = Double.parseDouble(
                        row.get("TIER2_SCORE"));

                if (!Double.isFinite(t1)
                        || !Double.isFinite(t2)
                        || t1 < 0 || t1 > 1
                        || t2 < 0 || t2 > 1) {

                    throw new IOException(
                            "Scores must be in [0,1]");
                }

                boolean yes = pred.equals("1");
                records++;

                if (yes) {
                    flagged++;

                    modelAlerts.add(
                            new Alert(
                                    id,
                                    "Model review",
                                    "Tier 2 predicted suspicious; score "
                                            + String.format(
                                                    Locale.US,
                                                    "%.3f", t2)));
                }

                tmp.addRow(new Object[]{
                    id,
                    String.format(Locale.US, "%.3f", t1),
                    String.format(Locale.US, "%.3f", t2),
                    yes ? "Flagged" : "Not flagged"
                });

                if (h.contains("TRUE_LABEL")
                        && !row.get("TRUE_LABEL").trim().isEmpty()) {

                    String truth =
                            row.get("TRUE_LABEL").trim();

                    if (!truth.equals("0")
                            && !truth.equals("1")) {

                        throw new IOException(
                                "TRUE_LABEL must be 0 or 1");
                    }

                    labelled++;

                    if (yes && truth.equals("1")) {
                        tp++;
                    } else if (yes) {
                        fp++;
                    } else if (truth.equals("1")) {
                        fn++;
                    } else {
                        tn++;
                    }
                }
            }

        } catch (NumberFormatException ex) {

            throw new IOException(
                    "Invalid numeric prediction score", ex);
        }

        detectionModel.setRowCount(0);

        for (int i = 0; i < tmp.getRowCount(); i++) {

            detectionModel.addRow(new Object[]{
                tmp.getValueAt(i, 0),
                tmp.getValueAt(i, 1),
                tmp.getValueAt(i, 2),
                tmp.getValueAt(i, 3)
            });
        }

        alerts.removeIf(
                a -> a.kind.equals("Model review"));

        alerts.addAll(modelAlerts);

        refreshAlerts();

        predictionsImported = true;

        detectionInfo.setText(
                records + " predictions imported; "
                        + flagged
                        + " flagged for review (not confirmed theft).");

        if (labelled > 0) {

            double precision = ratio(tp, tp + fp);
            double recall = ratio(tp, tp + fn);

            double accuracy =
                    ratio(tp + tn, tp + tn + fp + fn);

            double f1 =
                    precision + recall > 0
                            ? 2 * precision * recall
                                    / (precision + recall)
                            : 0;

            double fpr = ratio(fp, fp + tn);

            evaluationInfo.setText(
                    String.format(
                            Locale.US,
                            "Held-out labels: %d | Accuracy %.3f | Precision %.3f | Recall %.3f | F1 %.3f | FPR %.3f | TP %d FP %d TN %d FN %d",
                            labelled,
                            accuracy,
                            precision,
                            recall,
                            f1,
                            fpr,
                            tp,
                            fp,
                            tn,
                            fn));

        } else {

            evaluationInfo.setText(
                    "No TRUE_LABEL values imported; evaluation metrics unavailable.");
        }

        refreshOverview();

        status.setText(
                "Prediction results imported: "
                        + path.getFileName());
    }

    private static double ratio(long a, long b) {
        return b == 0 ? 0 : (double) a / b;
    }

    // CSV EXPORT

    private interface CsvWriter {
        void write(CSVPrinter printer) throws IOException;
    }

    private void export(
            String filename,
            String[] names,
            CsvWriter content) {

        JFileChooser c = new JFileChooser();
        c.setSelectedFile(new File(filename));

        if (c.showSaveDialog(this)
                != JFileChooser.APPROVE_OPTION) {
            return;
        }

        try (
            Writer w = Files.newBufferedWriter(
                    c.getSelectedFile().toPath(),
                    StandardCharsets.UTF_8);

            CSVPrinter csv = new CSVPrinter(
                    w, CSVFormat.DEFAULT)
        ) {

            csv.printRecord((Object[]) names);
            content.write(csv);

            status.setText(
                    "Exported: "
                            + c.getSelectedFile().getName());

        } catch (IOException ex) {

            JOptionPane.showMessageDialog(
                    this,
                    ex.getMessage(),
                    "Export failed",
                    JOptionPane.ERROR_MESSAGE);
        }
    }

    private void exportQuality() {
        export(
                "quality_report.csv",
                new String[]{"Indicator", "Count"},
                csv -> {
                    for (int i = 0; i < qualityCounts.length; i++) {
                        csv.printRecord(
                                qualityNames[i],
                                qualityCounts[i]);
                    }
                });
    }

    private void exportConsumers() {
        List<String> cols = new ArrayList<>();

        cols.add("CONS_NO");
        cols.add("FLAG");
        cols.addAll(Arrays.asList(FEATURES));

        export(
                "consumer_features.csv",
                cols.toArray(String[]::new),
                csv -> {

                    for (Consumer c : consumers) {

                        List<String> row = new ArrayList<>();

                        row.add(c.id);
                        row.add(c.label);

                        for (String f : FEATURES) {
                            row.add(c.values.get(f));
                        }

                        csv.printRecord(row);
                    }
                });
    }

    private void exportAlerts() {
        export(
                "alerts.csv",
                new String[]{
                    "Consumer ID",
                    "Category",
                    "Details",
                    "Status"
                },
                csv -> {

                    for (Alert a : alerts) {
                        csv.printRecord(
                                a.id,
                                a.kind,
                                a.details,
                                a.status);
                    }
                });
    }

    private void exportPredictions() {
        export(
                "prediction_cases.csv",
                new String[]{
                    "Consumer ID",
                    "Tier 1 score",
                    "Tier 2 score",
                    "Status"
                },
                csv -> {

                    for (int i = 0;
                            i < detectionModel.getRowCount();
                            i++) {

                        csv.printRecord(
                                detectionModel.getValueAt(i, 0),
                                detectionModel.getValueAt(i, 1),
                                detectionModel.getValueAt(i, 2),
                                detectionModel.getValueAt(i, 3));
                    }
                });
    }

    // APPLICATION ENTRY POINT

    public static void main(String[] args) {
        SwingUtilities.invokeLater(
                () -> new App().setVisible(true));
    }
}
