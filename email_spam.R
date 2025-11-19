library(caret)
library(e1071)
library(MLmetrics)
library(ggplot2)

set.seed(123)

# ============================================
# ⭐ 1. Generate Synthetic Email Spam Dataset
# ============================================

n <- 10000   # number of rows

data <- data.frame(
  word_free = rpois(n, lambda = 2),
  word_win = rpois(n, lambda = 1),
  word_money = rpois(n, lambda = 3),
  num_links = rpois(n, lambda = 4),
  num_images = rpois(n, lambda = 1),
  contains_html = sample(c(0, 1), n, replace = TRUE),
  sender_reputation = runif(n, 0, 1),
  email_length = rnorm(n, mean = 500, sd = 120),
  num_special_chars = rpois(n, lambda = 5),
  has_attachment = sample(c(0, 1), n, replace = TRUE),
  time_sent_hour = sample(0:23, n, replace = TRUE)
)

# Generate label (spam or ham)
data$label <- ifelse(
  0.4 * data$word_free +
    0.8 * data$word_money +
    0.5 * data$num_links +
    0.7 * data$num_special_chars +
    (1 - data$sender_reputation) * 2 +
    0.6 * data$contains_html > 6,
  "spam", "ham"
)

data$label <- as.factor(data$label)

# Save dataset
write.csv(data, "synthetic_email_spam_10000.csv", row.names = FALSE)
cat("📁 Synthetic 10,000-record dataset saved as synthetic_email_spam_10000.csv\n")

# ============================================
# ⭐ 2. Load Dataset
# ============================================

data <- read.csv("synthetic_email_spam_10000.csv")
data$label <- as.factor(data$label)

cat("\nDataset Loaded Successfully!\n")
cat("Number of records:", nrow(data), "\n")
print(head(data, 5))

# ============================================
# ⭐ 3. Train/Test Split
# ============================================

set.seed(123)
trainIndex <- createDataPartition(data$label, p = 0.8, list = FALSE)
trainData <- data[trainIndex, ]
testData  <- data[-trainIndex, ]

cat("\nTraining records:", nrow(trainData), "\nTesting records:", nrow(testData), "\n")

# ============================================
# ⭐ 4. Train Naive Bayes
# ============================================

cat("\nTraining Naive Bayes Model...\n")
model <- naiveBayes(label ~ ., data = trainData)

pred <- predict(model, testData)

# ============================================
# ⭐ 5. Evaluation Metrics
# ============================================

cat("\nModel Evaluation:\n")
confMat <- confusionMatrix(pred, testData$label)
print(confMat)

accuracy  <- confMat$overall['Accuracy']
precision <- posPredValue(pred, testData$label, positive = "spam")
recall    <- sensitivity(pred, testData$label, positive = "spam")
f1        <- (2 * precision * recall) / (precision + recall)

metrics <- data.frame(
  Metric = c("Accuracy", "Precision", "Recall", "F1-Score"),
  Value = c(accuracy, precision, recall, f1)
)
print(metrics)

# ============================================
# ⭐ 6. Plot Performance
# ============================================

ggplot(metrics, aes(x = Metric, y = Value, fill = Metric)) +
  geom_bar(stat = "identity", width = 0.6, alpha = 0.8) +
  geom_text(aes(label = sprintf("%.3f", Value)), 
            vjust = -0.5, size = 5, fontface = "bold") +
  scale_fill_manual(values = c("#0073C2FF", "#EFC000FF", "#868686FF", "#CD534CFF")) +
  labs(
    title = "📧 Email Spam Detection Performance Metrics",
    subtitle = "Naive Bayes Model Evaluation",
    x = "",
    y = "Score"
  ) +
  ylim(0, 1) +
  theme_minimal(base_size = 14) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    plot.subtitle = element_text(hjust = 0.5),
    legend.position = "none"
  )
