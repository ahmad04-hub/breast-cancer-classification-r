packages <- c("ggplot2", "dplyr", "tidyr", "class")

for (p in packages) {
  if (!require(p, character.only = TRUE)) {
    install.packages(p, dependencies = TRUE)
    library(p, character.only = TRUE)
  }
}

set.seed(2026)
dir.create("outputs", showWarnings = FALSE)

cancer <- read.csv("data/breast_cancer_wisconsin_diagnostic.csv", stringsAsFactors = FALSE)

missing_values <- colSums(is.na(cancer))
write.csv(data.frame(variable = names(missing_values), missing = as.numeric(missing_values)),
          "outputs/missing_values.csv", row.names = FALSE)

cancer_clean <- cancer %>%
  select(-id) %>%
  mutate(
    diagnosis = as.factor(diagnosis),
    diagnosis_binary = ifelse(diagnosis == "malignant", 1, 0)
  )

write.csv(cancer_clean, "outputs/cleaned_breast_cancer_data.csv", row.names = FALSE)

class_summary <- cancer_clean %>%
  count(diagnosis) %>%
  mutate(percentage = round(n / sum(n) * 100, 2))

write.csv(class_summary, "outputs/class_summary.csv", row.names = FALSE)

p1 <- ggplot(class_summary, aes(x = diagnosis, y = n, fill = diagnosis)) +
  geom_col() +
  labs(
    title = "Diagnosis Class Distribution",
    x = "Diagnosis",
    y = "Number of Cases"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave("outputs/plot_class_distribution.png", p1, width = 7, height = 5)

diagnosis_summary <- cancer_clean %>%
  group_by(diagnosis) %>%
  summarise(
    avg_mean_radius = mean(mean_radius),
    avg_mean_texture = mean(mean_texture),
    avg_mean_area = mean(mean_area),
    avg_mean_smoothness = mean(mean_smoothness),
    avg_worst_radius = mean(worst_radius),
    avg_worst_area = mean(worst_area),
    .groups = "drop"
  )

write.csv(diagnosis_summary, "outputs/diagnosis_feature_summary.csv", row.names = FALSE)

p2 <- ggplot(cancer_clean, aes(x = mean_radius, fill = diagnosis)) +
  geom_histogram(bins = 30, alpha = 0.7, position = "identity") +
  labs(
    title = "Distribution of Mean Radius by Diagnosis",
    x = "Mean Radius",
    y = "Number of Cases"
  ) +
  theme_minimal()

ggsave("outputs/plot_mean_radius_histogram.png", p2, width = 8, height = 5)

p3 <- ggplot(cancer_clean, aes(x = diagnosis, y = worst_area, fill = diagnosis)) +
  geom_boxplot() +
  labs(
    title = "Worst Area by Diagnosis",
    x = "Diagnosis",
    y = "Worst Area"
  ) +
  theme_minimal() +
  theme(legend.position = "none")

ggsave("outputs/plot_worst_area_boxplot.png", p3, width = 7, height = 5)

p4 <- ggplot(cancer_clean, aes(x = mean_radius, y = mean_texture, color = diagnosis)) +
  geom_point(alpha = 0.75) +
  labs(
    title = "Mean Radius vs Mean Texture",
    x = "Mean Radius",
    y = "Mean Texture"
  ) +
  theme_minimal()

ggsave("outputs/plot_radius_texture_scatter.png", p4, width = 8, height = 5)

selected_features <- cancer_clean %>%
  select(
    diagnosis_binary,
    mean_radius, mean_texture, mean_perimeter, mean_area,
    mean_smoothness, mean_compactness, mean_concavity,
    mean_concave_points, worst_radius, worst_texture,
    worst_area, worst_concave_points
  )

cor_matrix <- round(cor(selected_features), 3)
write.csv(cor_matrix, "outputs/correlation_matrix.csv")

cor_df <- as.data.frame(as.table(cor_matrix))
colnames(cor_df) <- c("Variable1", "Variable2", "Correlation")

p5 <- ggplot(cor_df, aes(x = Variable1, y = Variable2, fill = Correlation)) +
  geom_tile() +
  geom_text(aes(label = Correlation), size = 2.5) +
  labs(
    title = "Correlation Matrix Heatmap",
    x = "",
    y = ""
  ) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("outputs/plot_correlation_heatmap.png", p5, width = 10, height = 8)

n <- nrow(cancer_clean)
train_index <- sample(1:n, size = 0.70 * n)

train_data <- cancer_clean[train_index, ]
test_data <- cancer_clean[-train_index, ]

model_features <- c(
  "mean_radius", "mean_texture", "mean_perimeter", "mean_area",
  "mean_smoothness", "mean_compactness", "mean_concavity",
  "mean_concave_points", "worst_radius", "worst_texture",
  "worst_area", "worst_concave_points"
)

evaluate_model <- function(actual, predicted, model_name) {
  actual <- factor(actual, levels = c("benign", "malignant"))
  predicted <- factor(predicted, levels = c("benign", "malignant"))

  cm <- table(Actual = actual, Predicted = predicted)

  tp <- cm["malignant", "malignant"]
  tn <- cm["benign", "benign"]
  fp <- cm["benign", "malignant"]
  fn <- cm["malignant", "benign"]

  accuracy <- (tp + tn) / sum(cm)
  precision <- tp / (tp + fp)
  recall <- tp / (tp + fn)
  f1 <- 2 * precision * recall / (precision + recall)

  data.frame(
    Model = model_name,
    TP = as.numeric(tp),
    TN = as.numeric(tn),
    FP = as.numeric(fp),
    FN = as.numeric(fn),
    Accuracy = accuracy,
    Precision = precision,
    Recall = recall,
    F1_Score = f1
  )
}

formula_text <- paste("diagnosis_binary ~", paste(model_features, collapse = " + "))

log_model <- glm(
  as.formula(formula_text),
  data = train_data,
  family = binomial
)

log_prob <- predict(log_model, newdata = test_data, type = "response")
log_pred <- ifelse(log_prob >= 0.5, "malignant", "benign")

log_results <- evaluate_model(test_data$diagnosis, log_pred, "Logistic Regression")

train_x <- train_data[, model_features]
test_x <- test_data[, model_features]

train_means <- sapply(train_x, mean)
train_sds <- sapply(train_x, sd)

train_scaled <- scale(train_x, center = train_means, scale = train_sds)
test_scaled <- scale(test_x, center = train_means, scale = train_sds)

k_values <- seq(3, 25, by = 2)

knn_tuning <- data.frame(k = k_values, accuracy = NA)

for (i in seq_along(k_values)) {
  k <- k_values[i]

  prediction <- knn(
    train = train_scaled,
    test = test_scaled,
    cl = train_data$diagnosis,
    k = k
  )

  knn_tuning$accuracy[i] <- mean(prediction == test_data$diagnosis)
}

write.csv(knn_tuning, "outputs/knn_tuning_results.csv", row.names = FALSE)

best_k <- knn_tuning$k[which.max(knn_tuning$accuracy)]

knn_pred <- knn(
  train = train_scaled,
  test = test_scaled,
  cl = train_data$diagnosis,
  k = best_k
)

knn_results <- evaluate_model(
  test_data$diagnosis,
  knn_pred,
  paste("KNN Classification (k =", best_k, ")")
)

p6 <- ggplot(knn_tuning, aes(x = k, y = accuracy)) +
  geom_point() +
  geom_line() +
  labs(
    title = "KNN Accuracy for Different K Values",
    x = "K value",
    y = "Accuracy"
  ) +
  theme_minimal()

ggsave("outputs/plot_knn_tuning.png", p6, width = 8, height = 5)

model_results <- rbind(log_results, knn_results)

model_comparison <- model_results %>%
  select(Model, Accuracy, Precision, Recall, F1_Score)

confusion_summary <- model_results %>%
  select(Model, TP, TN, FP, FN)

write.csv(model_comparison, "outputs/model_comparison.csv", row.names = FALSE)
write.csv(confusion_summary, "outputs/confusion_summary.csv", row.names = FALSE)

p7 <- ggplot(model_comparison, aes(x = Model, y = Accuracy)) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Model Accuracy Comparison",
    x = "Model",
    y = "Accuracy"
  ) +
  theme_minimal()

ggsave("outputs/plot_model_accuracy_comparison.png", p7, width = 8, height = 5)

print(model_comparison)
print(confusion_summary)
