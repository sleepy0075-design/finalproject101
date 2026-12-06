library(pROC) # 繪製 ROC 與計算 AUC 用
train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# ㄧ、建立並挑選最適合的模型
# 1. 建立羅吉斯回歸模型
glm_log1 <- glm(Reached.on.Time_Y.N ~ ., 
               data = train_data, family = binomial)
summary(glm_log1)

# 2. 計算勝算比 (Odds Ratio)
exp(coef(glm_log1))
# 這代表「當 X_{j} 每增加一單位時，包裹延遲的勝算（Odds）會變為原來的 e^{\beta _{j}} 倍」

# 3. 剔除 4 個無關變數： Warehouse_block、Mode_of_Shipment、Customer_rating 與 Gender（p-value 皆遠大於 0.05）
glm_log2 <- update(glm_log1, . ~ . - Warehouse_block - Mode_of_Shipment - Customer_rating - Gender)

summary(glm_log2)

# 4. 計算勝算比 (Odds Ratio)
exp(coef(glm_log2))


# 二、用最適合的模型進行預測，並檢視績效


# 1. 使用精簡模型 glm_log2 在測試集預測延遲機率
prob_test <- predict(glm_log2, newdata = test_data, type = "response")
actual <- test_data$Reached.on.Time_Y.N


# 2. 計算閾值 0.5 與 0.4 的混淆矩陣與指標
# 計算 Prior Benchmark (若全部猜多數類別的錯誤率)
prior_table <- table(actual)
benchmark_err <- min(prior_table) / sum(prior_table)
cat(sprintf("=== Prior Benchmark (全猜會延遲，實際上沒延遲的錯誤率): %.2f%% ===\n", benchmark_err * 100))

# 建立混淆矩陣 (加上 Total 邊際總和) 與兩類錯誤率
Confusion_Matrix <- function(thresh) {
  pred <- ifelse(prob_test >= thresh, 1, 0) 
  
  # 加上標籤 (0 = OnTime, 1 = Delayed)
  pred_fac <- factor(pred, levels = c(0, 1), labels = c("OnTime(0)", "Delayed(1)"))
  act_fac  <- factor(actual, levels = c(0, 1), labels = c("OnTime(0)", "Delayed(1)"))
  
  cm <- table(Predicted = pred_fac, True_Status = act_fac)
  cm_with_total <- addmargins(cm) # 加上 Total 欄與列
  
  TN <- cm[1, 1]; FN <- cm[1, 2]
  FP <- cm[2, 1]; TP <- cm[2, 2]
  
  overall_err <- (FP + FN) / sum(cm)
  FPR <- FP / (TN + FP) # Type 1 Error (False Positive Rate)
  FNR <- FN / (TP + FN) # Type 2 Error (False Negative Rate)
  TPR <- TP / (TP + FN) # Sensitivity (True Positive Rate = 1 - FNR)
  TNR <- TN / (TN + FP) # Specificity (True Negative Rate = 1 - FPR)
  
  cat(sprintf("\n================ Threshold = %.1f ================\n", thresh))
  print(cm_with_total)
  cat(sprintf("Overall Misclassification Rate : %.2f%% (vs Benchmark %.2f%%)\n", overall_err * 100, benchmark_err * 100))
  cat(sprintf("False Positive Rate (Type 1)   : %.2f%% (Specificity = %.2f%%)\n", FPR * 100, TNR * 100))
  cat(sprintf("False Negative Rate (Type 2)   : %.2f%% (Sensitivity = %.2f%%)\n", FNR * 100, TPR * 100))
}

Confusion_Matrix(0.5)
Confusion_Matrix(0.4)


# 3. 繪製「Varying the threshold」與「ROC Curve」

# par(mfrow = c(1, 2)) # 並排顯示兩張圖表

# 圖ㄧ：Varying the threshold 錯誤率變化圖 
thresholds <- seq(0.05, 0.95, by = 0.01)
overall_vec <- numeric(length(thresholds))
fpr_vec     <- numeric(length(thresholds))
fnr_vec     <- numeric(length(thresholds))

for (i in seq_along(thresholds)) {
  t <- thresholds[i]
  p <- ifelse(prob_test >= t, 1, 0)
  overall_vec[i] <- mean(p != actual)  # overall error
  fpr_vec[i]     <- sum(p == 1 & actual == 0) / sum(actual == 0) # False Positive Rate
  fnr_vec[i]     <- sum(p == 0 & actual == 1) / sum(actual == 1) # False Negative Rate
}

# 儲存第一張圖：Varying the threshold
png("image/02_logistic_regression_p1_varying_threshold.png", width = 2000, height = 1600, res = 300)

plot(x = thresholds, y = overall_vec, type = "l", lwd = 2, col = "black", ylim = c(0, 1),
     xlab = "Threshold", ylab = "Error Rate", main = "Varying the threshold")
lines(thresholds, fpr_vec, lwd = 2, col = "#d95f02", lty = 2) # 橘色虛線：False Positive
lines(thresholds, fnr_vec, lwd = 2, col = "#1f78b4")          # 藍色實線：False Negative
abline(v = c(0.4, 0.5), col = "gray60", lty = 3)              # 標示 0.4 與 0.5 的位置
legend("topright", legend = c("Overall Error", "False Positive (Type 1)", "False Negative (Type 2)"),
       col = c("black", "#d95f02", "#1f78b4"), lty = c(1, 2, 1), lwd = 2, cex = 0.8)

dev.off() # 關閉畫布並完成存檔

# 圖二：ROC Curve (橫軸 FPR 0->1, 縱軸 TPR 0->1)
roc_obj <- roc(actual, prob_test, quiet = TRUE)
## 利用真實結果與模型預測機率，計算出 ROC 曲線的所有座標點與 AUC 數值，並在計算過程中保持安靜、不在 Console 印出多餘的提示文字。
auc_val <- auc(roc_obj)
## 從剛剛算好的 ROC 物件中，單獨提取出「曲線下面積（AUC）」的具體數值，並存進名為 auc_val 的變數裡方便後續使用。

# 注意：pROC 預設橫軸是 Specificity (1->0)，設定 legacy.axes = TRUE 才會變成 FPR (0->1)！
# 儲存第二張圖：ROC Curve
png("image/02_logistic_regression_p2_roc_curve.png", width = 2000, height = 1600, res = 300)

plot(roc_obj, legacy.axes = TRUE, col = "#1f78b4", lwd = 2.5,
     identity.col = "#33a02c", identity.lty = 2, identity.lwd = 2, # 直接設定內建基準線為綠色虛線
     xlab = "False positive rate", ylab = "True positive rate",
     main = paste0("ROC Curve (AUC = ", round(auc_val, 3), ")"))

legend("bottomright", legend = c(paste0("Logistic Model (AUC=", round(auc_val, 3), ")"), "Random model"),
       col = c("#1f78b4", "#33a02c"), lty = c(1, 2), lwd = 2, cex = 0.8)

dev.off() # 關閉畫布並完成存檔