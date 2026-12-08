# ==============================================================================
# 02_logistic_regression.R
# 目標：預測訂單延遲風險 (Reached.on.Time_Y.N: 1 = 延遲, 0 = 準時)
# ==============================================================================
library(pROC) # 繪製 ROC 與計算 AUC 用
library(car)  # 用於計算 VIF 檢查共線性
library(tidyverse)

train_data <- readRDS("train_data.rds")
test_data  <- readRDS("test_data.rds")

# ==============================================================================
# 一、 建立基礎模型與變數篩選 (ISLR Ch4.3)
# ==============================================================================
# 1. 全變數模型 (Full Model)
LogR1 <- glm(Reached.on.Time_Y.N ~ ., data = train_data, family = binomial)
summary(LogR1)

# 2. 剔除 4 個不顯著變數 (p-value 皆遠大於 0.05)：Warehouse_block, Mode_of_Shipment, Customer_rating, Gender
LogR2<- update(LogR1, . ~ . - Warehouse_block - Mode_of_Shipment - Customer_rating - Gender)
summary(LogR2)

# 3. 檢查精簡模型 (LogR2) 的多重共線性 (VIF < 5 代表無共線性問題)
cat("\n=== LogR2VIF 檢定 ===\n")
print(vif(LogR2))

# 4. 商業單位勝算比 (Odds Ratio) 換算 (以精簡模型主效果為例)
exp(coef(LogR2))
cat("\n=== 商業單位勝算比換算 (LogR2) ===\n")
or_weight_1kg <- exp(coef(LogR2)["Weight_in_gms"] * 1000)
or_cost_100   <- exp(coef(LogR2)["Cost_of_the_Product"] * 100)
cat(sprintf("重量每增加 1 公斤 (1000g)，延遲勝算變為原來的: %.4f 倍\n", or_weight_1kg))
cat(sprintf("商品成本每增加 100 元，延遲勝算變為原來的: %.4f 倍\n", or_cost_100))

# ==============================================================================
# 二、 進階探索：加入交互作用項 (Interaction Terms)
# ==============================================================================
# 模型 3a：檢驗「折扣 × 重量」加乘效應 (輕量商品給高折扣是否更容易延遲？)
LogR3a <- update(LogR2, . ~ . + Discount_offered:Weight_in_gms)
summary(LogR3a)

# 模型 3b：檢驗「折扣 × 運輸方式」加乘效應 (依據階層原則保留 Mode_of_Shipment 主效果)
LogR3b <- update(LogR2, . ~ . + Discount_offered * Mode_of_Shipment)
summary(LogR3b)

# ==============================================================================
# 三、 多模型績效比較表 (選出最終最佳模型)
# ==============================================================================
actual <- test_data$Reached.on.Time_Y.N

eval_model <- function(model, model_name) {
  aic_val <- AIC(model)
  dev_val <- deviance(model)
  df_res  <- df.residual(model)
  
  probs   <- predict(model, newdata = test_data, type = "response")
  auc_val <- as.numeric(auc(roc(actual, probs, quiet = TRUE)))
  
  pred_05 <- ifelse(probs >= 0.5, 1, 0)
  err_05  <- mean(pred_05 != actual)
  
  pred_04 <- ifelse(probs >= 0.4, 1, 0)
  err_04  <- mean(pred_04 != actual)
  sens_05 <- sum(pred_05 == 1 & actual == 1) / sum(actual == 1)
  sens_04 <- sum(pred_04 == 1 & actual == 1) / sum(actual == 1)
  
  return(data.frame(
    Model             = model_name,
    Residual_Deviance = round(dev_val, 1),
    DF                = df_res,
    AIC               = round(aic_val, 1),
    Test_AUC          = round(auc_val, 4),
    Test_Err_0.5      = sprintf("%.2f%%", err_05 * 100),
    Test_Err_0.4      = sprintf("%.2f%%", err_04 * 100),
    Sensitivity_0.5   = sprintf("%.2f%%", sens_05 * 100),
    Sensitivity_0.4   = sprintf("%.2f%%", sens_04 * 100)
  ))
}

model_comparison <- rbind(
  eval_model(LogR1,  "1. 全變數模型 (Full)"),
  eval_model(LogR2,  "2. 精簡模型 (Reduced)"),
  eval_model(LogR3a, "3a. 交互作用 (折扣x重量)"),
  eval_model(LogR3b, "3b. 交互作用 (折扣x運輸)")
)

cat("\n================ 多模型績效比較表 ================\n")
print(model_comparison, row.names = FALSE)

# ==============================================================================
# 四、 使用最終選定模型 (LogR3a) 進行測試集預測與混淆矩陣評估 (ISLR Ch4.4.3)
# ==============================================================================
# 根據比較表，LogR3a 具有最低 AIC (8444.4) 與最低測試集誤判率 (34.45%)，選為最終模型
best_model <- LogR3a
prob_test  <- predict(best_model, newdata = test_data, type = "response")

# 計算 Prior Benchmark (全猜多數類別的錯誤率)
prior_table   <- table(actual)
benchmark_err <- min(prior_table) / sum(prior_table)
cat(sprintf("\n=== Prior Benchmark (全猜會延遲的錯誤率): %.2f%% ===\n", benchmark_err * 100))

# 建立混淆矩陣與兩類錯誤率計算函數
Confusion_Matrix <- function(thresh) {
  pred <- ifelse(prob_test >= thresh, 1, 0) 
  
  pred_fac <- factor(pred, levels = c(0, 1), labels = c("OnTime(0)", "Delayed(1)"))
  act_fac  <- factor(actual, levels = c(0, 1), labels = c("OnTime(0)", "Delayed(1)"))
  
  cm <- table(Predicted = pred_fac, True_Status = act_fac)
  cm_with_total <- addmargins(cm)
  
  TN <- cm[1, 1]; FN <- cm[1, 2]
  FP <- cm[2, 1]; TP <- cm[2, 2]
  
  overall_err <- (FP + FN) / sum(cm)
  FPR <- FP / (TN + FP) # Type 1 Error
  FNR <- FN / (TP + FN) # Type 2 Error
  TPR <- TP / (TP + FN) # Sensitivity
  TNR <- TN / (TN + FP) # Specificity
  
  cat(sprintf("\n================ Final Model (LogR3a) | Threshold = %.1f ================\n", thresh))
  print(cm_with_total)
  cat(sprintf("Overall Misclassification Rate : %.2f%% (vs Benchmark %.2f%%)\n", overall_err * 100, benchmark_err * 100))
  cat(sprintf("False Positive Rate (Type 1) : %.2f%% (Specificity = %.2f%%)\n", FPR * 100, TNR * 100))
  cat(sprintf("False Negative Rate (Type 2) : %.2f%% (Sensitivity = %.2f%%)\n", FNR * 100, TPR * 100))
}

Confusion_Matrix(0.5)
Confusion_Matrix(0.4)

# ==============================================================================
# 五、 繪製「Varying the threshold」與「ROC Curve」 (基於最佳模型 LogR3a)
# ==============================================================================
# 圖一：Varying the threshold 錯誤率變化圖
actual_log  <- test_data$Reached.on.Time_Y.N
prob_log3a  <- predict(LogR3a, newdata = test_data, type = "response")

thresholds  <- seq(0.05, 0.95, by = 0.01)
overall_vec <- numeric(length(thresholds))
fpr_vec     <- numeric(length(thresholds))
fnr_vec     <- numeric(length(thresholds))

for (i in seq_along(thresholds)) {
  t <- thresholds[i]
  p <- ifelse(prob_log3a >= t, 1, 0)
  overall_vec[i] <- mean(p != actual_log)
  fpr_vec[i]     <- sum(p == 1 & actual_log == 0) / sum(actual_log == 0)
  fnr_vec[i]     <- sum(p == 0 & actual_log == 1) / sum(actual_log == 1)
}

df_thresh <- data.frame(
  Threshold = rep(thresholds, 3),
  ErrorRate = c(overall_vec, fpr_vec, fnr_vec),
  Type = factor(
    rep(c("Overall Error", "False Positive (Type 1)", "False Negative (Type 2)"),
        each = length(thresholds)),
    levels = c("Overall Error", "False Positive (Type 1)", "False Negative (Type 2)")
  )
)

logR_p1 <- ggplot(df_thresh, aes(x = Threshold, y = ErrorRate, color = Type, linetype = Type)) +
  geom_line(linewidth = 0.9) +
  geom_vline(xintercept = c(0.4, 0.5), linetype = "dotted", color = "gray50", linewidth = 0.6) +
  scale_color_manual(values = c("black", "#d95f02", "#1f78b4")) +
  scale_linetype_manual(values = c("solid", "dashed", "solid")) +
  scale_x_continuous(breaks = c(0.2, 0.4, 0.6, 0.8), limits = c(0, 1)) +
  scale_y_continuous(breaks = seq(0, 1, by = 0.2), limits = c(0, 1)) +
  labs(title = "Varying the threshold (LogR3a)", x = "Threshold", y = "Error Rate") +
  theme_bw() +
  theme(
    panel.border = element_rect(color = "black", linewidth = 0.8),     # 保留外框，且保留 theme_bw 網格線
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 11, color = "black"),
    axis.text = element_text(size = 10, color = "black"),
    legend.position = c(0.80, 0.85),
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title = element_blank(),
    legend.text = element_text(size = 9),
    legend.key.width = unit(1.2, "cm")
  )

logR_p1

ggsave("02_logistic_regression_p1_varying_threshold.png", plot = logR_p1, width = 6.67, height = 5.33, dpi = 300)

# 圖二存成變數 p2：單一最終模型 ROC Curve 
# 1. 重新抓取 LogR3a 的真實值與預測機率 
roc_obj <- roc(actual_log, prob_log3a, quiet = TRUE)
auc_val <- as.numeric(auc(roc_obj))

# 2. 整理座標資料 (geom_path 會嚴格按照列順序連線，完美保留左側垂直上升線段)
label_model <- paste0("Logistic Model (AUC = ", round(auc_val, 3), ")")

df_roc_p2 <- rbind(
  data.frame(
    FPR = 1 - roc_obj$specificities,
    TPR = roc_obj$sensitivities,
    Model = label_model
  ),
  data.frame(
    FPR = c(0, 1),
    TPR = c(0, 1),
    Model = "Random model"
  )
)

df_roc_p2$Model <- factor(df_roc_p2$Model, levels = c(label_model, "Random model"))

# 3. 繪製單一圖例、保留網格線的 ROC 圖
logR_p2 <- ggplot(df_roc_p2, aes(x = FPR, y = TPR, color = Model, linetype = Model)) +
  geom_path(linewidth = 0.9) +
  scale_color_manual(values = c("#1f78b4", "#33a02c")) +
  scale_linetype_manual(values = c("solid", "dashed")) +
  scale_x_continuous(breaks = seq(0, 1, by = 0.2), limits = c(0, 1)) +
  scale_y_continuous(breaks = seq(0, 1, by = 0.2), limits = c(0, 1)) +
  labs(
    title = paste0("ROC Curve - LogR3a (AUC = ", round(auc_val, 3), ")"),
    x = "False positive rate",
    y = "True positive rate"
  ) +
  theme_bw() +
  theme(
    panel.border = element_rect(color = "black", linewidth = 0.8),
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 11, color = "black"),
    axis.text = element_text(size = 10, color = "black"),
    legend.position = c(0.76, 0.16),
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title = element_blank(),
    legend.text = element_text(size = 9),
    legend.key.width = unit(1.2, "cm")
  )

logR_p2

ggsave("02_logistic_regression_p2_roc_curve.png", plot = logR_p2, width = 6.67, height = 5.33, dpi = 300)

# ==============================================================================
# 六、 進階視覺化：多模型 ROC Curve 比較圖 (呼應講義 Ch4 p.35)
# ==============================================================================

# 1. 計算各模型的 ROC 物件
roc_logR1  <- roc(actual, predict(LogR1,  newdata = test_data, type = "response"), quiet = TRUE)
roc_logR2  <- roc(actual, predict(LogR2,  newdata = test_data, type = "response"), quiet = TRUE)
roc_logR3a <- roc(actual, predict(LogR3a, newdata = test_data, type = "response"), quiet = TRUE)

# 建立「不含折扣因素」的對照模型，突顯促銷策略對延遲的影響力
glm_no_disc <- update(LogR2, . ~ . - Discount_offered)
roc_no_disc <- roc(actual, predict(glm_no_disc, newdata = test_data, type = "response"), quiet = TRUE)

# 2. 繪製多模型 ROC 比較圖 (疊加 4 條模型曲線 + 隨機基準線)
# 圖二（多模型 ROC）存成變數 p2
roc_list <- list(
  "Final (LogR3a): AUC = 0.731"    = roc_logR3a,
  "Full (LogR1): AUC = 0.734"      = roc_logR1,
  "Reduced (LogR2): AUC = 0.734"   = roc_logR2,
  "Without Discount: AUC = 0.697"  = roc_no_disc
)

logR_p3 <- ggroc(roc_list, legacy.axes = TRUE, linewidth = 0.9) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", color = "#33a02c", linewidth = 0.7) +
  scale_color_manual(values = c("#1f78b4", "#7570b3", "#d95f02", "gray40")) +
  scale_linetype_manual(values = c("solid", "longdash", "dashed", "solid")) +
  labs(title = "ROC Curve Comparison Across Models",
       x = "False positive rate", y = "True positive rate") +
  theme_bw() +
  theme(
    panel.border = element_rect(color = "black", linewidth = 0.8),     # 保留外框，且保留 theme_bw 網格線
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 11, color = "black"),
    axis.text = element_text(size = 10, color = "black"),
    legend.position = c(0.75, 0.22),
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title = element_blank(),
    legend.text = element_text(size = 8.5),
    legend.key.width = unit(1.0, "cm")
  )
logR_p3

ggsave("02_logistic_regression_p3_roc_comparison.png", plot = logR_p3, width = 6.67, height = 5.33, dpi = 300)
# ==============================================================================
# 七、 進階嚴謹度驗證：訓練集內部 10-Fold Cross-Validation (ISLR Ch5.1.3)
# ==============================================================================
# 目的：在訓練集內部透過 k=10 交叉驗證客觀比較四個模型，避免直接依賴測試集挑模型造成過度配適
library(boot)

set.seed(123) # 固定隨機種子，確保每次跑出的 10-Fold CV 結果完全一致

# 1. 定義羅吉斯回歸的誤判率成本函數 (Cost Function)
# 課本 Ch5 說明：對於二元分類的 cv.glm()，預設 cost 是均方誤差，必須自訂為「分類錯誤率」
cost_05 <- function(r, pi = 0) mean((pi >= 0.5) != r)   # 閾值 0.5 的分類錯誤率
cost_04 <- function(r, pi = 0) mean((pi >= 0.4) != r)    # 閾值 0.4 的分類錯誤率
## 1. pi >= 0.4（轉成預測類別）：把預測機率跟門檻 0.4 比大小。大於等於 0.4 變成 TRUE（代表預測為 1 延遲），小於 0.4 變成 FALSE（代表預測為 0 準時）。
## 2. != r（比對有沒有猜錯）：把預測結果跟真實答案 r 比對。「不一樣（猜錯）」會得到 TRUE（在 R 裡等於數字 1），「一樣（猜對）」會得到 FALSE（等於數字 0）。
## 3. mean(...)（算出錯誤率）：把整串 1（猜錯）和 0（猜對）取平均值，就是「猜錯的筆數 ÷ 總筆數」＝ 分類錯誤率。

# 2. 對四個候選模型執行 10-Fold CV (K = 10)
cv_res <- data.frame(
  Model = c("1. 全變數模型 (LogR1)", 
            "2. 精簡模型 (LogR2)", 
            "3a. 交互作用: 折扣x重量 (LogR3a)", 
            "3b. 交互作用: 折扣x運輸 (LogR3b)"),
  CV_Err_0.5 = sprintf("%.2f%%", c(
    cv.glm(train_data, LogR1,  cost = cost_05, K = 10)$delta[1],
    cv.glm(train_data, LogR2,  cost = cost_05, K = 10)$delta[1],
    cv.glm(train_data, LogR3a, cost = cost_05, K = 10)$delta[1],
    cv.glm(train_data, LogR3b, cost = cost_05, K = 10)$delta[1]
  ) * 100),
  CV_Err_0.4 = sprintf("%.2f%%", c(
    cv.glm(train_data, LogR1,  cost = cost_04, K = 10)$delta[1],
    cv.glm(train_data, LogR2,  cost = cost_04, K = 10)$delta[1],
    cv.glm(train_data, LogR3a, cost = cost_04, K = 10)$delta[1],
    cv.glm(train_data, LogR3b, cost = cost_04, K = 10)$delta[1]
  ) * 100)
)

cat("\n================ 訓練集 10-Fold CV 錯誤率比較 ================\n")
print(cv_res, row.names = FALSE)
