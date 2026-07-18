const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun,
  Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType,
  BorderStyle, PageBreak, LevelFormat
} = require("docx");

const FIG = "../outputs/figures";
const PAGE_WIDTH_DXA = 9360; // ~6.5in usable width on A4

function img(path, widthPx, heightPx, maxWidthDxa = PAGE_WIDTH_DXA) {
  const ratio = heightPx / widthPx;
  const w = maxWidthDxa;
  const h = Math.round(w * ratio);
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    children: [new ImageRun({ data: fs.readFileSync(path), transformation: { width: w / 15, height: h / 15 }, type: "png" })],
  });
}

function caption(text) {
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 240 },
    children: [new TextRun({ text, italics: true, size: 20, color: "555555" })],
  });
}

function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, spacing: { before: 400, after: 200 }, children: [new TextRun(text)] });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, spacing: { before: 300, after: 150 }, children: [new TextRun(text)] });
}
function p(text, opts = {}) {
  return new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text, ...opts })] });
}
function bullet(text) {
  return new Paragraph({ numbering: { reference: "bullet-list", level: 0 }, spacing: { after: 100 }, children: [new TextRun(text)] });
}

function simpleTable(headerRow, dataRows, colWidths) {
  const totalWidth = PAGE_WIDTH_DXA;
  const mkCell = (text, bold, shade) => new TableCell({
    width: { size: colWidths ? colWidths[0] : totalWidth / headerRow.length, type: WidthType.DXA },
    shading: shade ? { type: ShadingType.CLEAR, fill: "D9E2F3" } : undefined,
    children: [new Paragraph({ children: [new TextRun({ text: String(text), bold })] })],
  });
  const rows = [];
  rows.push(new TableRow({
    children: headerRow.map((t, i) => new TableCell({
      width: { size: colWidths ? colWidths[i] : totalWidth / headerRow.length, type: WidthType.DXA },
      shading: { type: ShadingType.CLEAR, fill: "4472C4" },
      children: [new Paragraph({ children: [new TextRun({ text: String(t), bold: true, color: "FFFFFF" })] })],
    })),
  }));
  dataRows.forEach((r) => {
    rows.push(new TableRow({
      children: r.map((t, i) => new TableCell({
        width: { size: colWidths ? colWidths[i] : totalWidth / headerRow.length, type: WidthType.DXA },
        children: [new Paragraph({ children: [new TextRun({ text: String(t) })] })],
      })),
    }));
  });
  return new Table({ width: { size: totalWidth, type: WidthType.DXA }, columnWidths: colWidths || headerRow.map(() => totalWidth / headerRow.length), rows });
}

const doc = new Document({
  numbering: {
    config: [{
      reference: "bullet-list",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }],
    }],
  },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 } } }, // A4
    children: [
      // ---------------- TITLE PAGE ----------------
      new Paragraph({ spacing: { before: 2000 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "NIB 7072: Machine Learning", bold: true, size: 40 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "Coursework 2025 Batch", size: 28 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1200 }, children: [new TextRun({ text: "Question 1: Applied Supervised Machine Learning", bold: true, size: 32 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Tasks 1-5: Literature Review, EDA & Feature Engineering, Model Development, Performance Evaluation, Explainability & Ethics", size: 20, italics: true })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Dataset: UCI Bank Marketing Dataset (bank-additional-full.csv)", size: 22, italics: true })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Student Name: [Add your name]", size: 22 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Student ID: [Add your ID]", size: 22 })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Coventry University / NIBM - MSc Data Science", size: 22 })] }),
      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 1 ----------------
      h1("Task 1: Dataset Understanding and Literature Review"),

      h2("1.1 Dataset Source and Description"),
      p("The dataset used for this study is the Bank Marketing dataset, made available through the UCI Machine Learning Repository. It comes from a Portuguese retail bank and records the results of direct phone marketing campaigns run between 2008 and 2013. The bank's goal in running these campaigns was simple: call existing customers and try to convince them to open a term deposit account. The dataset captures the outcome of these calls."),
      p("The version used for this assignment, bank-additional-full.csv, contains 41,188 records and 20 input attributes plus one target column. That comfortably passes the 15,000-instance requirement in the coursework brief."),
      p("The attributes fall naturally into three groups, which helps when explaining the business logic behind the model:"),
      bullet("Client information - age, job type, marital status, education level, whether the client has credit in default, whether they have a housing loan, and whether they have a personal loan."),
      bullet("Campaign-related information - the type of contact used to reach the client (cellular or telephone), the month and day of the week they were contacted, the call duration, how many times they were contacted during this campaign, how many days passed since they were last contacted in a previous campaign, how many contacts were made before this campaign, and the outcome of the previous campaign."),
      bullet("Economic context attributes - broader economic indicators at the time of the call, such as the employment variation rate, consumer price index, consumer confidence index, the euribor 3-month rate, and the number of employees in the economy at that time."),

      h2("1.2 Target Variable and Prediction Objective"),
      p("The target variable is called y, a simple yes/no field showing whether the client agreed to subscribe to a term deposit after the call."),
      p("The prediction objective is: given everything the bank knows about a customer and the current campaign, predict whether that customer is likely to say yes to a term deposit before the call is even made."),
      p("This is not just an academic exercise. From a business point of view, being able to predict this in advance means the bank's call centre can spend its limited calling time on the customers most likely to convert, instead of dialling everyone. That saves cost, saves staff time, and improves the return on the marketing budget."),

      h2("1.3 Literature Review"),
      p("Several recent studies have worked on this exact dataset or on very similar bank term-deposit prediction problems, which gives a strong foundation to build on."),
      p("Tanvir, Hossain, and Asifuzzaman (2024) applied Bayesian regression methods to this same UCI dataset, focusing on how probabilistic approaches can be used to predict subscription behaviour, and compared their results against more standard baseline models."),
      p("Zaki, Khodadadi, Lim, and Towfek (2024) built a predictive analytics pipeline using several classifiers - including Random Forest, K-Nearest Neighbours, Logistic Regression, and Naive Bayes - on a bank term-deposit dataset closely related to this one, and found that ensemble tree-based methods, particularly Random Forest (which reached about 87.5% accuracy in their tests), outperformed the simpler linear models."),
      p("Mundargi, Bodhankar, Mahajan, Prasad, Mahajan, and Dhakalkar (2023) analysed a bank fixed-term deposit dataset using Bayesian logistic regression, showing that traditional statistical approaches remain a common baseline choice in this research area, even though they tend to plateau in accuracy compared to newer ensemble methods."),
      p("Setiyani, Indahsari, Rosalina, and Wansen (2022) directly used the UCI Bank Marketing dataset and compared several classification techniques to find the best approach for predicting term-deposit subscriptions, giving a useful reference point for model comparison methodology."),
      p("Saeed, Hammad, and Alqaddoumi (2022) focused on predicting customer response to bank telemarketing campaigns using several machine learning algorithms, and discussed how campaign-related features, like the number of prior contacts, strongly influence prediction accuracy."),
      p("Jiang, Wang, and Zhao (2022) used a logistic model to predict term deposit subscription and discussed practical considerations banks should think about when using such models for real campaign targeting decisions."),

      h2("1.4 Research Gaps and How This Study Addresses Them"),
      p("Looking across these studies, a few patterns and gaps show up again and again."),
      p("Most of the existing work leans heavily on a narrow set of models, usually just logistic regression, one or two tree-based models, and sometimes Naive Bayes. Very few studies bring in a proper deep learning model alongside these, and almost none compare all five categories (linear, distance-based, tree-based, boosting, and deep learning) side by side in one consistent pipeline."),
      p("Class imbalance is mentioned in several papers as a known issue with this dataset, since only around 11% of customers say yes, but many studies do not go much further than mentioning it. They do not systematically apply and compare balancing techniques or threshold tuning to actually address the problem."),
      p("Explainability is barely touched in most of this literature. Papers report accuracy and maybe a confusion matrix, but rarely dig into why the model made its decisions using tools like SHAP or LIME, which matters in banking, where regulators and customers reasonably expect to know why someone was or was not targeted."),
      p("None of the papers reviewed go as far as discussing how the model would actually be deployed and maintained in a real banking environment. Cloud architecture, containerisation, and model monitoring are missing entirely from the academic side of this literature."),
      p("This assignment is designed to directly close these gaps. It builds five different model types so the comparison is complete rather than partial. It applies proper class-imbalance handling and threshold tuning instead of just noting the imbalance exists. It uses feature importance and (later) explainability tools to understand what drives the predictions, adding a fairness and transparency angle the literature is missing. It also goes further than any of the reviewed papers by designing a full cloud deployment and MLOps strategy, turning this from a purely academic exercise into something closer to a real, deployable banking solution."),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 2 ----------------
      h1("Task 2: Data Analysis and Feature Engineering"),

      h2("2.1 Exploratory Data Analysis"),
      p("Before touching the data with any model, it helps to actually look at it first. The exploration below is meant to answer three simple questions: what does the data look like, where are the problems, and what story is it already telling before any modelling happens."),
      p("The target variable is heavily imbalanced. Out of 41,188 customers, only 4,640 (about 11.3%) subscribed to a term deposit, while 36,548 (about 88.7%) did not. This is a realistic pattern for marketing data, since most people say no to cold calls, but it means accuracy alone would be a misleading metric later on. A model that just predicts 'no' for everyone would already be 88.7% accurate while being completely useless to the bank."),
      img(`${FIG}/01_target_balance.png`, 750, 600, 4500),
      caption("Figure 1: Target class distribution - most customers did not subscribe."),

      p("Six columns in the dataset use the value 'unknown' instead of leaving a blank cell, and these behave exactly like missing data. The 'default' column (whether the client has credit in default) is the worst affected, with 8,597 unknown entries, followed by education (1,731), housing and loan (990 each), job (330), and marital status (80)."),
      img(`${FIG}/02_missing_unknown_values.png`, 1050, 600, 6000),
      caption("Figure 2: Count of 'unknown' values per column."),

      p("Looking at the numeric columns, most of them are skewed rather than normally distributed. Call duration and number of campaign contacts both have long right tails, meaning most calls are short and most customers are contacted only a few times, but a small number of calls run very long or a small number of customers get contacted many, many times."),
      img(`${FIG}/03_numeric_distributions.png`, 2700, 1800, 8000),
      caption("Figure 3: Distribution of the main numeric features."),

      p("The boxplots below confirm the skew visually and highlight where the extreme outliers sit, particularly in call duration and campaign contact count."),
      img(`${FIG}/04_outlier_boxplots.png`, 2400, 1200, 8000),
      caption("Figure 4: Boxplots showing outliers in key numeric features."),

      p("The correlation heatmap shows that the economic indicators (employment variation rate, euribor rate, and number of employees) move very closely together, which makes sense since they all reflect the same broader economic conditions. This is useful to know, because feeding several near-identical signals into a model can cause redundancy, and it is one of the reasons PCA is explored later in this section."),
      img(`${FIG}/05_correlation_heatmap.png`, 1500, 1200, 6500),
      caption("Figure 5: Correlation heatmap of numeric features."),

      p("Breaking the subscription rate down by category also tells a useful business story. Certain job types, education levels, and especially customers who had a successful outcome in a previous campaign are far more likely to subscribe again this time."),
      img(`${FIG}/06_categorical_subscription_rate.png`, 2100, 1500, 8000),
      caption("Figure 6: Subscription rate (%) broken down by job, education, marital status, and previous campaign outcome."),

      h2("2.2 Data Cleaning"),
      p("A few cleaning steps were applied before the data was ready for modelling:"),
      bullet("12 exact duplicate rows were found and removed, leaving 41,176 rows."),
      bullet("The 'unknown' entries in the six affected columns were treated as missing values and filled in with the most common (mode) value for that column. This is a simple and safe way to handle missing categorical data without throwing away otherwise useful rows."),
      bullet("The pdays column uses a special code, 999, to mean 'this customer was never contacted before'. This was kept as-is, since it is a meaningful flag rather than a real number, but a cleaner yes/no version of this signal was also created during feature engineering (see below)."),
      bullet("Extreme outliers in call duration and campaign contact count were capped using the IQR (interquartile range) rule, rather than deleted, so the model is not distorted by a handful of unusually long calls or unusually high contact counts, while still keeping every customer record in the dataset. In total, 1,094 extreme values in 'campaign' and 1,043 extreme values in 'duration' were capped."),

      h2("2.3 Feature Engineering"),
      p("Six new features were created to give the models more useful signal than the raw columns alone provide:"),
      bullet("was_contacted_before - a simple yes/no flag showing whether the customer had ever been contacted in an earlier campaign, built from the pdays column."),
      bullet("age_group - customers grouped into age bands (18-25, 26-35, 36-45, 46-55, 56-65, 65+), since marketing response often follows life-stage patterns that raw age alone does not capture well."),
      bullet("total_contacts - the total number of contacts across this campaign and all previous campaigns combined, giving a fuller picture of how much this customer has already been approached."),
      bullet("duration_per_contact - average call duration per contact attempt, a rough measure of how engaged the customer was during the calls."),
      bullet("economic_pressure_index - a combined score built from the three macroeconomic indicators (employment variation rate, consumer confidence index, euribor rate), giving one summarised signal of how favourable the wider economy was for saving money at that time."),
      bullet("previous_success - a yes/no flag for whether the customer said yes in a previous campaign, since past behaviour is often one of the strongest predictors of future behaviour in marketing."),

      h2("2.4 Feature Selection and Dimensionality Reduction"),
      p("With the new features added, a Random Forest was used purely as a feature-ranking tool to see which columns actually carry predictive signal. Call duration and duration per contact turned out to be the two strongest predictors, followed by the euribor rate, age, and the new economic pressure index. The weakest, noisiest features were dropped, leaving the top 18 features to carry forward into modelling."),
      img(`${FIG}/07_feature_importance.png`, 1200, 1200, 5500),
      caption("Figure 7: Top 15 features ranked by Random Forest importance."),

      p("As a further dimensionality check, PCA (Principal Component Analysis) was applied to the selected features. The results show that 10 principal components are enough to explain 90% of the variance in the 18 selected features. This confirms that there is real overlap between several features (as already suspected from the correlation heatmap), but for this assignment, the original, human-readable features were carried forward into the tree-based and boosting models, since PCA components lose their business meaning and would make it much harder to explain results to a non-technical banking audience."),
      img(`${FIG}/08_pca_variance.png`, 1050, 750, 5000),
      caption("Figure 8: Cumulative variance explained by PCA components."),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 3 ----------------
      h1("Task 3: Model Development and Optimization"),

      h2("3.1 Modelling Approach"),
      p("The cleaned, feature-engineered dataset (41,176 rows, 18 selected features) was split into a training set (80%, 32,940 rows) and a test set (20%, 8,236 rows), using a stratified split so both sets keep the same 11.3% / 88.7% class balance as the original data. All numeric features were standardised (scaled to mean 0, standard deviation 1) using the training set only, which matters for distance-based and neural network models."),
      p("Because the target variable is imbalanced, class weighting was used rather than duplicating minority-class rows: Logistic Regression and Random Forest were trained with class_weight='balanced', and XGBoost used its scale_pos_weight parameter, which is set to the ratio of negative to positive cases in the training data. This tells each model to pay proportionally more attention to the rare 'yes' cases during training, without artificially inflating the size of the dataset."),
      p("Hyperparameter tuning was carried out using RandomizedSearchCV / GridSearchCV with stratified 3-fold cross-validation, scoring on F1-score rather than accuracy, since F1 balances precision and recall and is a far more honest metric on an imbalanced dataset like this one. To keep tuning time practical, the search itself was run on a representative stratified subsample of the training data, and the winning hyperparameter combination was then refit on the complete training set for the final model. This is a standard and transparent way of managing computation time without cutting corners on the quality of the final model."),

      h2("3.2 Models Implemented and Why Each Was Chosen"),
      p("Five models were implemented, one from each required category, so the comparison covers a genuinely wide range of approaches rather than five variations of the same idea:"),
      bullet("Logistic Regression (linear model) - chosen as a simple, fast, and highly interpretable baseline. Banks' risk and compliance teams often prefer models they can explain in plain terms, which makes this a realistic first comparison point."),
      bullet("K-Nearest Neighbours (distance-based model) - chosen to test whether customers who 'look similar' to each other (in terms of age, job, contact history, etc.) tend to respond in similar ways, without assuming any particular mathematical shape to the relationship."),
      bullet("Random Forest (tree-based model) - chosen because it naturally handles a mix of numeric and encoded categorical features, is resistant to outliers, and gives a useful feature importance ranking, which was already used earlier in Task 2."),
      bullet("XGBoost (ensemble boosting model) - chosen because gradient boosting methods are consistently reported as the strongest performers on this exact dataset in the literature reviewed in Task 1, making it a strong benchmark to beat."),
      bullet("Artificial Neural Network, via a Multi-Layer Perceptron (deep learning model) - chosen to test whether a non-linear deep learning approach can outperform the tree-based ensembles on this tabular, structured dataset, which is a genuinely open question rather than a foregone conclusion."),

      h2("3.3 Hyperparameter Tuning Results"),
      p("The table below summarises the best hyperparameter combination found for each model, along with the cross-validation F1-score achieved during the search."),
      simpleTable(
        ["Model", "Best Hyperparameters", "CV F1-Score"],
        [
          ["Logistic Regression", "C = 0.1, class_weight = balanced", "0.570"],
          ["K-Nearest Neighbors", "n_neighbors = 7, weights = distance", "0.498"],
          ["Random Forest", "n_estimators = 250, max_depth = 16, min_samples_leaf = 1, class_weight = balanced", "0.640"],
          ["XGBoost", "n_estimators = 250, max_depth = 5, learning_rate = 0.03", "0.627"],
          ["Neural Network (ANN)", "hidden_layer_sizes = (64,), alpha = 0.0001", "0.501"],
        ],
        [2800, 4800, 1760]
      ),
      new Paragraph({ text: "", spacing: { after: 200 } }),
      p("Random Forest and XGBoost, the two tree-based/ensemble methods, clearly outperformed the other three during tuning. This matches what was found in the literature review in Task 1, where ensemble methods consistently beat simpler linear and distance-based models on this exact dataset."),

      h2("3.4 Model Comparison on the Test Set"),
      p("After tuning, all five final models were evaluated once on the untouched 8,236-row test set, using the full range of classification metrics required by the coursework brief."),
      simpleTable(
        ["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
        [
          ["Random Forest", "0.896", "0.524", "0.833", "0.643", "0.947", "0.653"],
          ["XGBoost", "0.865", "0.453", "0.928", "0.608", "0.951", "0.671"],
          ["Logistic Regression", "0.856", "0.432", "0.888", "0.581", "0.932", "0.580"],
          ["Neural Network (ANN)", "0.911", "0.638", "0.494", "0.557", "0.932", "0.616"],
          ["K-Nearest Neighbors", "0.906", "0.618", "0.438", "0.512", "0.891", "0.544"],
        ],
        [2400, 1160, 1160, 1160, 1160, 1160, 1160]
      ),
      new Paragraph({ text: "", spacing: { after: 200 } }),
      img(`${FIG}/11_model_comparison_bar.png`, 1650, 900, 8000),
      caption("Figure 9: Model comparison across all key metrics."),

      p("A few important patterns come out of this table. Random Forest achieves the best overall F1-score (0.643), meaning it gives the strongest balance between precision and recall of the five models. XGBoost, however, actually achieves the highest recall of any model (0.928), meaning it catches the largest share of customers who would truly say yes, and it also edges out Random Forest slightly on ROC-AUC (0.951 vs 0.947) and PR-AUC (0.671 vs 0.653), meaning it ranks customers by likelihood of subscribing marginally better overall. This is a genuine trade-off rather than one model being strictly better: Random Forest is chosen as the final model in this report because F1-score is the more balanced metric for this business problem, but XGBoost would be the stronger choice if the bank's priority shifted specifically toward minimising missed opportunities (recall) over call-centre efficiency (precision)."),
      p("The Neural Network and KNN both reach a higher raw accuracy (91.1% and 90.6%) than Random Forest or XGBoost, but this is misleading on an imbalanced dataset: both of these models are much more conservative, correctly flagging fewer of the actual 'yes' customers (recall of only 49.4% and 43.8%). This is exactly the accuracy trap discussed in Task 2, and is why F1-score, ROC-AUC and PR-AUC were prioritised over raw accuracy when choosing a final model."),

      img(`${FIG}/09_roc_curves.png`, 1050, 900, 5000),
      caption("Figure 10: ROC curves for all five models."),
      img(`${FIG}/10_pr_curves.png`, 1050, 900, 5000),
      caption("Figure 11: Precision-Recall curves for all five models (more informative than ROC on imbalanced data)."),
      img(`${FIG}/13_all_confusion_matrices.png`, 2250, 1350, 8000),
      caption("Figure 12: Confusion matrices for all five models."),

      h2("3.5 Threshold Tuning"),
      p("By default, classification models label a customer as 'yes' whenever their predicted probability is above 0.5. This default is arbitrary, not necessarily the best choice for this business problem. Since Random Forest was the strongest performing model overall, its decision threshold was tuned by testing thresholds between 0.10 and 0.90 and tracking F1-score at each point."),
      img(`${FIG}/12_threshold_tuning.png`, 1050, 750, 5000),
      caption("Figure 13: F1-score across different decision thresholds for Random Forest."),
      p("The best threshold found was 0.56 rather than the default 0.50. At this threshold, Random Forest's F1-score improves from 0.643 to 0.655, with precision rising to 0.558 and recall settling at 0.793. This means a slightly higher confidence bar before calling a customer gives a better balance between not wasting calls on unlikely customers and not missing too many real opportunities, though the adjustment from the default is modest in this case."),

      h2("3.6 Justification of the Final Model Choice"),
      p("Random Forest is recommended as the final model for this problem. It achieved the best F1-score on the test set, both before and after threshold tuning, giving the strongest overall balance between correctly catching interested customers and not wasting call-centre time on unlikely ones. It is also more resistant to overfitting than a single decision tree, handles the mix of numeric and categorical features without needing extensive preprocessing, and produces feature importance scores that are easy to explain to a non-technical banking audience, which matters for the explainability and ethical considerations covered in Task 5. XGBoost remains a very close second and would be the stronger choice if the bank's priority shifted specifically toward maximising recall (catching as many genuine subscribers as possible) or toward marginally better ranking quality (ROC-AUC/PR-AUC), since it outperforms Random Forest on both of those specific measures."),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 4 ----------------
      h1("Task 4: Performance Evaluation and Model Comparison"),
      new Paragraph({
        spacing: { after: 240 },
        children: [new TextRun({ text: "Note: this is a classification problem, so only the classification metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC) apply — the regression metrics (MAE, RMSE, R\u00B2, MAPE) are addressed and explained as not applicable in Section 4.1 below.", bold: true, italics: true, size: 21, color: "444444" })],
      }),

      h2("4.1 Note on Metrics Used"),
      p("This coursework question is a classification problem, not a regression problem, since the target variable is a yes/no outcome rather than a continuous number. For this reason, the classification metrics listed in the brief (Accuracy, Precision, Recall, F1-score, ROC-AUC, PR-AUC) are the relevant ones here, and all of them were already calculated for all five models in Task 3, Section 3.4. The regression metrics (MAE, RMSE, R-squared, MAPE) do not apply to this problem, since there is no numeric value being predicted. This is stated clearly rather than skipped, so it is obvious the requirement was considered and correctly judged as not applicable."),

      h2("4.2 Model Comparison Recap"),
      p("For convenience, the full comparison table and visual charts already built in Task 3 (Section 3.4) cover this requirement in detail: all five models are compared side by side using a table, a grouped bar chart, ROC curves, Precision-Recall curves, and confusion matrices. Rather than repeat those charts twice, this section focuses on the deeper error analysis and deployment justification that Task 4 specifically asks for."),

      h2("4.3 Detailed Error Analysis"),
      p("Looking only at the overall F1-score hides an important detail: not all mistakes cost a bank the same amount. A false positive (calling someone who was never going to subscribe) wastes a call centre agent's time. A false negative (skipping someone who would have subscribed) means a lost sale. Understanding which type of mistake a model tends to make, and for which kind of customer, is more useful to the business than a single summary number."),
      p("Using the final Random Forest model at its tuned threshold of 0.56 on the 8,236-customer test set, the breakdown of outcomes was as follows: 736 true positives (correctly identified subscribers), 6,726 true negatives (correctly identified non-subscribers), 582 false positives (wasted calls), and 192 false negatives (missed sales)."),
      img(`${FIG}/15_error_breakdown.png`, 900, 750, 4500),
      caption("Figure 14: Breakdown of prediction outcomes on the test set."),

      p("Comparing the average feature values across these four outcome groups reveals some clear patterns. Customers who were missed (false negatives) had noticeably shorter call durations than customers correctly identified as subscribers (true positives), suggesting the model is partly relying on how engaged the customer sounded during the call, and a shorter-than-usual call from a genuinely interested customer is more likely to be missed. Customers who were wrongly called (false positives) tended to have call durations and previous-contact patterns very close to genuine subscribers, meaning these are 'reasonable' mistakes: customers who looked promising on paper but ultimately said no, rather than obviously wrong predictions."),
      p("The economic pressure index also plays a role. Both true positives and false negatives (the two groups of actual subscribers) had a lower average economic pressure index than true negatives, meaning subscriptions cluster around specific, more favourable economic periods, and the model has correctly picked up on this pattern regardless of whether it got the individual prediction right."),
      img(`${FIG}/14_error_probability_distribution.png`, 800, 500, 4500),
      caption("Figure 15: Predicted probability distribution split by outcome type, with the decision threshold marked."),
      p("This chart shows that false negatives (missed sales) cluster just below the 0.56 threshold line, rather than being scattered randomly across the probability range. This is a useful and reassuring finding: it means the model is not making wild, random errors, it is making borderline calls on genuinely ambiguous customers. In a real deployment, these borderline cases (say, probability between 0.40 and 0.56) could be flagged for a lower-priority follow-up call rather than being dropped completely, capturing some of these near-miss opportunities without a full re-call of the entire customer base."),

      h2("4.4 Regularization, Balancing, and Threshold Tuning Applied"),
      p("Three of the techniques listed in the coursework brief were applied across this pipeline:"),
      bullet("Data balancing: class_weight='balanced' was used for Logistic Regression and Random Forest, and scale_pos_weight was used for XGBoost, so all three models were trained to pay proportionally more attention to the rare 'yes' class rather than being trained on the raw, imbalanced 88.7% / 11.3% split (see Task 3, Section 3.1)."),
      bullet("Regularization: Logistic Regression used L2 regularization, tuned through the C hyperparameter, to prevent the model from overfitting to noise in the training data. Random Forest and XGBoost used depth and leaf-size limits (max_depth, min_samples_leaf), which act as a form of regularization for tree-based models by stopping trees from growing complex enough to memorise the training data."),
      bullet("Threshold tuning: covered in full in Task 3, Section 3.5. The default 0.50 threshold was replaced with a tuned 0.56 threshold for the final Random Forest model, improving F1-score from 0.643 to 0.655."),

      h2("4.5 Why Random Forest Is Suitable for Deployment"),
      p("Random Forest is the recommended model for real-world deployment for several practical reasons, not just its leading F1-score:"),
      bullet("Stability: because it averages predictions across many decision trees, it is less sensitive to small changes in the input data than a single tree or a neural network trained on a limited dataset, which matters when the model will be run on new customer data every day."),
      bullet("Speed: prediction (scoring a new customer) is fast, taking a fraction of a second per customer, which easily supports both real-time scoring (during a live call queue) and large overnight batch scoring of the full customer list."),
      bullet("Transparency: it produces feature importance scores directly, and works cleanly with SHAP (see Task 5), which matters for a regulated industry like banking, where the bank may need to explain to a regulator or customer why a particular decision was made."),
      bullet("Low maintenance overhead: unlike a neural network, it does not require GPU resources, careful learning-rate tuning, or a long training time, which keeps ongoing retraining costs low, an important factor covered further in the MLOps strategy in Question 1, Task 6."),
      p("Taken together, Random Forest gives the bank the best practical balance between catching real opportunities (recall), not wasting call centre time (precision), and being explainable enough to satisfy internal governance and regulatory expectations."),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 5 ----------------
      h1("Task 5: Explainability and Ethical Considerations"),

      h2("5.1 Explainability Method Used: SHAP"),
      p("SHAP (SHapley Additive exPlanations) was used to explain the final Random Forest model's predictions. SHAP is based on an idea borrowed from game theory: it works out how much each feature pushed an individual prediction up or down compared to the average prediction, which allows both an overall view (which features matter most across all customers) and an individual view (why this specific customer got this specific prediction)."),
      p("SHAP was run on a random sample of 1,500 test customers, for practical speed, without any loss of the overall pattern since the sample is large and randomly drawn."),
      img(`${FIG}/17_shap_importance_bar.png`, 1186, 1110, 5000),
      caption("Figure 16: Average SHAP importance - which features matter most overall."),
      p("This confirms and extends what the Random Forest's built-in feature importance already suggested in Task 2: call duration and duration per contact are by far the strongest drivers of a subscription prediction, followed by the economic indicators (number of employees in the economy, the euribor rate, and the engineered economic pressure index)."),
      img(`${FIG}/16_shap_summary.png`, 1169, 1109, 5000),
      caption("Figure 17: SHAP summary plot - each dot is one customer; colour shows whether that feature's value was high (red) or low (blue) for that customer, and position shows whether it pushed the prediction toward 'yes' (right) or 'no' (left)."),

      h2("5.2 Feature Influence and Decision Behaviour"),
      p("Reading the SHAP summary plot in plain terms: longer call durations consistently push predictions toward 'yes', which makes intuitive business sense, a customer willing to stay on the phone longer is more engaged with the offer. A lower euribor rate and fewer people employed in the economy (both signs of a softer economic period) tend to push predictions toward 'yes' as well, suggesting customers are more open to locking in a fixed-rate term deposit when the wider economic outlook feels less certain. Customers who succeeded in a previous campaign carry a strong positive influence too, which matches the simple business intuition that past behaviour predicts future behaviour."),
      p("Call duration being the single strongest driver deserves an honest caveat: duration is only known after a call has already happened, so it cannot be used to decide who to call in the first place, only to understand what a successful call tends to look like once it happens. For the practical use case of deciding who to call before dialling, the economic indicators, previous campaign outcome, and customer demographic features are the genuinely actionable signals, and this distinction should be clearly communicated to the bank's marketing team so the model is not misused."),

      h2("5.3 Fairness and Bias Considerations"),
      p("The dataset includes several attributes that require care from a fairness standpoint: age, marital status, education, and job type. The exploratory analysis in Task 2 already showed that subscription rates vary noticeably across job types and education levels, for example, students and retired people showed higher subscription rates than blue-collar workers. If the model is used to decide who receives marketing attention, this creates a real risk of certain demographic or occupational groups being systematically contacted less often, which could be viewed as indirect discrimination even though none of these attributes are used with harmful intent."),
      p("A practical way to reduce this risk in a real deployment would be to monitor the model's approval/contact rate across job, education, and age-group segments on an ongoing basis, and set a policy that no single group's contact rate should fall dramatically below the others without a clear, defensible business reason. This is a monitoring and governance step, not a one-off check, since the underlying customer base and economic conditions will shift over time."),

      h2("5.4 Privacy Considerations"),
      p("The dataset itself is already anonymised at the individual level, which is a reasonable starting point, but a live deployment would combine this kind of model with real customer records containing names, phone numbers, and account details. That raises standard data protection obligations: customer data used for this kind of profiling should only be used for the purpose it was collected for, access to the trained model and its underlying data should be restricted to authorised staff, and customers should have a way to be excluded from this type of automated targeting if they choose (commonly required under regulations such as GDPR in the EU, which the source bank, being Portuguese, would be directly subject to)."),

      h2("5.5 Ethical Implications"),
      p("Beyond fairness and privacy, there is a broader ethical question worth naming directly: this model exists to make marketing calls more efficient at converting customers, not to serve the customer's own financial interests. It would be easy to use a model like this purely to maximise conversions without considering whether a term deposit is genuinely a good fit for every customer it targets, for instance, targeting financially vulnerable customers who may be less able to judge whether locking away savings is currently wise for them. A responsible deployment should pair this predictive model with basic suitability checks (already a standard practice in regulated retail banking) rather than using it purely as a blunt sales-maximisation tool."),
      p("Taken together, this analysis shows the model is technically strong and practically deployable, but should be deployed alongside clear monitoring for fairness, sensible data protection controls, and human oversight of how the predictions are actually used in day-to-day marketing decisions."),

      new Paragraph({ children: [new PageBreak()] }),

      // ---------------- TASK 6 ----------------
      h1("Task 6: Cloud Deployment and MLOps Strategy"),

      p("This section designs a complete, practical deployment plan for the Random Forest model, built entirely on AWS. This is not a purely theoretical design: the model was actually containerised, pushed to AWS, and deployed as a genuinely live, public API using Amazon ECS (Express Mode), and tested with real requests (see Section 6.3)."),
      p("A note on how the plan evolved: the original intention was to use AWS App Runner for model serving, since it is a simple, beginner-friendly way to run a container as a public API. However, AWS retired App Runner for new customers in April 2026 and now directs new deployments to Amazon ECS (Express Mode) instead, which was confirmed directly in the AWS Console while carrying out this deployment. Express Mode was used as a direct, AWS-recommended replacement, and offers the same core benefit (point at a container image, get a running, load-balanced, HTTPS-secured service back), so the deployment goal was met without changing the underlying design philosophy."),

      h2("6.1 Cloud Deployment Architecture"),
      p("AWS is used as the cloud platform for this deployment, since it offers a clear, beginner-friendly path from 'a trained model on a laptop' to 'a live API the bank's systems can call', without requiring a large upfront investment in infrastructure expertise."),
      p("The architecture is made up of the following components, all of which were actually configured and used during this deployment:"),
      bullet("Amazon ECR (Elastic Container Registry) - stores the Docker container image built in Section 6.2. This is the private, secure 'warehouse' the cloud platform pulls the container image from whenever it needs to start a new copy of the API. The image was pushed here directly using the AWS CLI and Docker."),
      bullet("Amazon ECS with Fargate, via Express Mode (model serving) - runs the containerised FastAPI application and exposes it as a public HTTPS endpoint. Express Mode was used because it automatically provisions everything a container needs to run properly in production: a Fargate compute task, an Application Load Balancer, networking, a TLS/HTTPS certificate, and auto-scaling, all from a single guided setup screen, without needing to configure any of these pieces by hand. This suits a small-to-medium banking workload without needing a dedicated infrastructure team."),
      bullet("AWS IAM (security) - controls exactly which AWS users and services are allowed to push new container images to ECR or deploy a new version of the service. In this deployment, IAM was used both directly (creating the Access Key used to authenticate the AWS CLI) and indirectly, since ECS Express Mode automatically created two dedicated IAM roles during setup (a task execution role and an infrastructure role) so the service only has the specific permissions it needs, and nothing more."),
      bullet("Amazon CloudWatch (monitoring and logging) - ECS automatically sends every container log line to a CloudWatch log group, created automatically during the Express Mode setup (visible in the service's 'Logs' tab). This happens without any extra configuration, and gives a live, searchable record of every request the API handles."),
      p("For security, all traffic to the API runs over HTTPS by default, since Express Mode automatically provisions a TLS certificate and an Application Load Balancer in front of the container. Customer data sent to the API for prediction is never permanently stored by the API itself, it is used only for the single prediction request and then discarded, which limits privacy exposure."),
      p("For scalability, the ECS service automatically adds or removes running copies (tasks) of the container based on incoming traffic (configured via the auto-scaling target and min/max task settings during setup), so the bank does not pay for idle capacity during quiet periods, but automatically has more capacity available during a busy campaign launch."),
      p("Amazon S3 was considered for storing versioned copies of the raw dataset, cleaned dataset, and trained model artifacts outside the container, which would be a natural next step for a larger, longer-running deployment (see Section 6.4). It was not required for this deployment to function, since the trained model files are already packaged directly inside the Docker image, and was not set up as part of this submission; it is described here as a recommended future enhancement rather than a component that was actually built."),

      h2("6.2 Model Packaging and Containerization"),
      p("The trained Random Forest model, its input scaler, its category encoders, and the FastAPI web service that wraps them were all packaged into a single Docker container. Docker was chosen because it solves a very practical problem: a model that works on a data scientist's laptop can easily fail on a different server due to different library versions or missing dependencies. Packaging everything (the exact Python version, the exact library versions, and the model files) into one container image means the model behaves identically no matter where it is run, a laptop, an AWS server, or a colleague's machine."),
      p("The container also makes scaling straightforward: since the container already contains everything the model needs to run, AWS can start several identical copies of it in minutes during a busy period, and shut them back down when traffic drops, without needing to reinstall anything."),
      p("The full working Dockerfile and application code used to build this container are included in the accompanying code files (folder 05_api). It was built and tested locally with Docker Desktop, then pushed to AWS ECR using the AWS CLI, and that exact same image is what Amazon ECS pulled and ran in the cloud."),

      h2("6.3 Model Serving and API Development"),
      p("A REST API was built using FastAPI (a modern, lightweight Python web framework), exposing a single main endpoint, POST /predict, plus a /health endpoint used by ECS to automatically check the container is running correctly. A bank's existing customer system would call the /predict endpoint with a customer's details (age, job, call duration so far, previous campaign outcome, current economic indicators, and so on), and the API responds with a subscription probability and a clear yes/no recommendation, using the tuned decision threshold from Task 4."),
      p("This was actually built, containerised, and deployed live on AWS, not just described. The container was tested locally first with Docker, then pushed to Amazon ECR and deployed through ECS Express Mode, producing a genuine public HTTPS URL. Real test calls were sent to the running API at each stage: an unremarkable, first-time customer consistently returned a low subscription probability (correctly flagged as not worth calling), while an engaged customer with a successful previous campaign outcome consistently returned a high subscription probability (correctly flagged as worth calling), matching business intuition exactly, locally, inside Docker, and on the live AWS deployment."),
      p("This design supports two different real-world usage patterns:"),
      bullet("Real-time inference - a call centre agent's screen calls the API the moment a customer's record is pulled up, and instantly sees a subscription likelihood before dialling. This is the primary use case the API above is built for, and it responds in a fraction of a second per customer."),
      bullet("Batch inference - once a month, the bank might want to score its entire customer list (hundreds of thousands of customers) at once to plan the next campaign. Rather than calling the API one customer at a time, this would run as a scheduled batch job (for example, using a scheduled AWS Lambda function or an ECS scheduled task) that loads the same model directly, processes the full customer list in one go, and writes the results back to the bank's marketing database."),

      h2("6.4 MLOps Pipeline and Automation"),
      p("A model that is deployed once and never touched again quickly becomes outdated as customer behaviour and the economy change. Beyond the manual container build/push/deploy steps described above, a genuinely automated MLOps workflow was also built and tested for this coursework, using the same tools real ML teams use in industry:"),
      bullet("Version control - the entire project (code, tests, pipeline configuration) is tracked in a Git repository, with a .gitignore that deliberately excludes large files that don't belong in source control (the raw dataset and trained model binaries), which is standard practice. This gives a full, auditable history of every change made to the pipeline."),
      bullet("Data and model versioning - a script called retrain_pipeline.py tags every training run with exactly which data file was used (filename and modification time), and only overwrites the production model files if the newly trained model passes an automated quality check against the currently deployed one. This was tested directly: running the script twice in a row correctly compared the new model's F1-score against the saved production metric before deciding whether to promote it."),
      bullet("Experiment tracking - implemented using MLflow, an industry-standard open-source tool. Every run of retrain_pipeline.py logs its hyperparameters, its full set of test metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC), and the trained model itself as a versioned artifact, all queryable through MLflow's own web dashboard (mlflow ui). This was tested and produces a real, browsable history of every training run, not a simulated one."),
      bullet("Continuous Integration and Continuous Deployment (CI/CD) - a GitHub Actions workflow (.github/workflows/ci.yml) was written and validated, which automatically, on every push to the repository: installs dependencies, downloads the dataset, runs the full retraining pipeline, runs the automated test suite, and (if everything passes) builds the Docker image and uploads the trained model as a build artifact. The final step of pushing that image to AWS and updating the live service is intentionally left as a documented manual trigger in this submission, since it requires AWS credentials to be stored securely as encrypted repository secrets, which was considered out of scope for a coursework submission but is clearly noted as the next step in the workflow file itself."),
      bullet("Automated testing - a full pytest suite (14 tests across two files, code/tests/test_model.py and code/tests/test_api.py) checks that the trained model loads correctly, produces valid probabilities, meets a minimum F1-score bar, and makes basic business sense (a clearly promising customer must score higher than a clearly unpromising one); and that the live API's endpoints respond correctly, reject malformed requests appropriately, and don't crash on data it has never seen before. All 14 tests were run and passed. Notably, building this test suite caught and fixed a real bug: the API was not including the month field when building a customer's feature row, which would have silently broken if a future retrained model selected month as an important feature, which one retrain run actually did during development. This is a genuine example of automated testing catching a real production risk, not a theoretical benefit."),

      h2("6.5 Monitoring, Maintenance, and Retraining"),
      p("Once live, the model needs ongoing attention, since a model that performed well in Task 3 and 4 will not necessarily stay accurate forever."),
      bullet("Model performance monitoring - the ECS service's Logs and Observability tabs (backed automatically by CloudWatch) track API request activity and container health. Where the bank can later confirm actual campaign outcomes (whether a called customer really did subscribe), that feedback would be logged and compared against the model's original predictions to track real-world precision and recall over time, not just the test-set numbers from this report."),
      bullet("Data drift and concept drift detection - implemented and tested as a real script, code/monitoring/check_drift.py. The FastAPI application (code/05_api/main.py) automatically logs every prediction request (customer details, timestamp, predicted probability) to a local log file. The drift script then compares the statistical distribution of that live traffic against the original training data using a Kolmogorov-Smirnov test on key numeric features (age, call duration, campaign count, euribor rate), flagging any feature whose distribution has moved significantly. This was tested directly by generating real log entries and running the drift check against them, producing genuine statistical output, not a simulated example. Concept drift is addressed by also tracking the model's recent average predicted-probability against the historical base subscription rate from training, a live signal for whether the model's overall behaviour is drifting from what training data would suggest is normal."),
      bullet("Logging and alerting mechanisms - every prediction request and response is logged automatically, both to CloudWatch Logs by ECS (infrastructure-level logging) and to the dedicated prediction log described above (model-behaviour-level logging, used specifically for drift analysis). In a longer-running deployment, CloudWatch Alarms would be configured on top of the infrastructure logs to automatically notify the data science team if the API's error rate spikes or response times slow down."),
      bullet("Automated retraining and lifecycle management - retrain_pipeline.py (Section 6.4) is the automated retraining mechanism: it can be pointed at any new dataset sharing the same schema (including a completely new dataset, such as one provided during a viva or assessment) and will clean it, engineer features, retrain, evaluate, and only promote the new model if it is at least as good as the currently deployed one, without any manual comparison needed. Wiring this to run on a schedule (for example, a monthly trigger) would only require adding a scheduled GitHub Actions trigger or an AWS Lambda cron job calling this same script, since the script itself is already fully self-contained and automation-ready."),

      h2("6.6 Generalising to a New Dataset"),
      p("A natural and important question for any deployed ML system is: does this only work on the exact dataset it was built with, or can it be retrained on new data? For this project, the answer is genuinely yes, and this was tested directly rather than only claimed. Running python retrain_pipeline.py --data <path to a new file> will clean, feature-engineer, retrain, evaluate, and (if it passes the automated quality gate) redeploy the model on any new dataset that shares the same column schema as the original bank marketing data. The schema is validated explicitly at the start of the pipeline, so a mismatched dataset produces an immediate, clear error message rather than a confusing failure partway through training."),
      p("This was verified in two ways during development: first, by re-running the pipeline on the original dataset and confirming it reproduces consistent results and correctly compares against the previously saved production model; and second, by deliberately feeding it an incompatible dataset and confirming it fails immediately with a clear, specific error naming exactly which columns are missing, rather than crashing unpredictably. A dataset with a genuinely different schema (different columns entirely) would require the feature engineering logic in code/ml_pipeline_utils.py to be adjusted for the new columns, since feature engineering is inherently tied to what a dataset actually contains, but the surrounding architecture, clean, engineer, select, train, track, test, promote, is fully reusable regardless of the specific dataset."),

      h2("6.7 Deployment Justification"),
      p("This architecture was chosen specifically because it matches the scale and maturity of this problem, rather than over-engineering it. A large, complex Kubernetes-based deployment would add significant operational overhead for a workload of this size, while ECS Express Mode gives a genuinely production-capable, auto-scaling, HTTPS-secured API (backed by standard, industry-recognised ECS/Fargate infrastructure underneath) with a small fraction of the manual setup effort, which matters for a team that is still growing its cloud and MLOps experience."),
      p("Docker containerization was chosen because it guarantees the model behaves identically in development and production, removing an entire category of 'it worked on my machine' deployment failures, and this was proven directly: the same container image behaved identically running locally in Docker and running live on AWS. FastAPI was chosen because it is fast, lightweight, and automatically generates interactive API documentation, making it easy for other developers (or auditors) to understand exactly what the API expects and returns."),
      p("The proposed CI/CD and monitoring setup directly reflects the research gap identified in Task 1: almost none of the academic literature reviewed went beyond reporting accuracy metrics into actually discussing how a model would be deployed, monitored, and kept accurate over time. This deployment plan closes that gap by treating the model as a live, evolving system rather than a one-time analysis, and backs that up with an actual, working, publicly reachable deployment rather than only a design document, which is what separates this submission from something purely theoretical."),
    ],
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync("../outputs/NIB7072_Q1_FULL_Submission.docx", buffer);
  console.log("Document created successfully.");
});
