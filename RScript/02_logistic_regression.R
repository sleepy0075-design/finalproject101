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
cat("\n=== LogR2 VIF 檢定 ===\n")
vif_logR2 <- vif(LogR2)
print(vif_logR2)

# 【整合進 QMD 表格 2-2】直接沿用 vif_logR2 整理成表格物件
vif_tbl <- data.frame(
  Variable      = rownames(vif_logR2),
  GVIF          = round(vif_logR2[, 1], 4),
  Df            = vif_logR2[, 2],
  Adjusted_GVIF = round(vif_logR2[, 3], 4),
  row.names     = NULL
)
vif_tbl

# 4. 商業單位勝算比 (Odds Ratio) 換算 (以精簡模型主效果為例)
exp(coef(LogR2))
or_weight_1kg <- exp(coef(LogR2)["Weight_in_gms"] * 1000)
or_cost_100   <- exp(coef(LogR2)["Cost_of_the_Product"] * 100)
cat("\n=== 商業單位勝算比換算 (LogR2) ===\n")
cat(sprintf("重量每增加 1 公斤 (1000g)，延遲勝算變為原來的: %.4f 倍\n", or_weight_1kg))
cat(sprintf("商品成本每增加 100 元，延遲勝算變為原來的: %.4f 倍\n", or_cost_100))

# ==============================================================================
# 二、 進階探索：加入交互作用項 (Interaction Terms)
# ==============================================================================
# 模型 3a：檢驗「折扣 × 重量」加乘效應 (輕量商品給高折扣是否更容易延遲？)
LogR3a <- update(LogR2, . ~ . + Discount_offered:Weight_in_gms)
summary(LogR3a)
print(vif(LogR3a))
exp(coef(LogR3a))

# 【整合進 QMD 表格 2-4】直接沿用 LogR3a 結果計算條件勝算比與係數總表
b_disc      <- coef(LogR3a)["Discount_offered"]
b_int       <- coef(LogR3a)["Discount_offered:Weight_in_gms"]
or_disc_1kg <- exp(b_disc + b_int * 1000)
or_disc_5kg <- exp(b_disc + b_int * 5000)
or_cost_100 <- exp(coef(LogR3a)["Cost_of_the_Product"] * 100)

cat("\n=== 商業單位勝算比換算 (LogR3a) ===\n")
cat(sprintf("1kg 輕量商品折扣每增 1%%，延遲勝算變為原來的: %.4f 倍 (+19.8%%)\n", or_disc_1kg))
cat(sprintf("5kg 重量商品折扣每增 1%%，延遲勝算變為原來的: %.4f 倍 (+6.3%%)\n", or_disc_5kg))
cat(sprintf("商品成本每增加 100 元，延遲勝算變為原來的: %.4f 倍 (-15.3%%)\n", or_cost_100))

# 模型 3b：檢驗「折扣 × 運輸方式」加乘效應 (依據階層原則保留 Mode_of_Shipment 主效果)
LogR3b <- update(LogR2, . ~ . + Discount_offered * Mode_of_Shipment)
summary(LogR3b)
print(vif(LogR3b))
exp(coef(LogR3b))
or_weight_1kg <- exp(coef(LogR3b)["Weight_in_gms"] * 1000)
or_cost_100   <- exp(coef(LogR3b)["Cost_of_the_Product"] * 100)
cat("\n=== 商業單位勝算比換算 (LogR3b) ===\n")
cat(sprintf("重量每增加 1 公斤 (1000g)，延遲勝算變為原來的: %.4f 倍\n", or_weight_1kg))
cat(sprintf("商品成本每增加 100 元，延遲勝算變為原來的: %.4f 倍\n", or_cost_100))

# 【QMD 表格物件】整理四大候選模型係數與 p-value 並排比較表 (2-2)
fmt_coef <- function(mod) {
  s <- summary(mod)$coefficients
  est <- ifelse(abs(s[, 1]) < 0.001, sprintf("%.2e", s[, 1]), sprintf("%.4f", s[, 1]))
  pval <- s[, 4]
  stars <- ifelse(pval < 0.001, "***",
                  ifelse(pval < 0.01,  "**",
                         ifelse(pval < 0.05,  "*", "")))
  p_str <- ifelse(pval < 0.001, "<0.001", sprintf("%.3f", pval))
  res <- sprintf("%s (p=%s %s)", est, p_str, stars)
  res <- gsub(" \\)", ")", res)
  names(res) <- rownames(s)
  return(res)
}

c1 <- fmt_coef(LogR1); c2 <- fmt_coef(LogR2); c3a <- fmt_coef(LogR3a); c3b <- fmt_coef(LogR3b)
all_terms <- unique(c(names(c1), names(c3a), names(c3b)))

comp_tbl <- data.frame(
  Variable         = all_terms,
  LogR1_Full       = ifelse(all_terms %in% names(c1),  c1[all_terms],  "—"),
  LogR2_Reduced    = ifelse(all_terms %in% names(c2),  c2[all_terms],  "—"),
  LogR3a_Disc_Wt   = ifelse(all_terms %in% names(c3a), c3a[all_terms], "—"),
  LogR3b_Disc_Mode = ifelse(all_terms %in% names(c3b), c3b[all_terms], "—"),
  row.names        = NULL
)
comp_tbl

# 【QMD 表格物件】整理最終模型 LogR3a 統計檢定表與商業情境條件勝算比表 (2-4)
s3a <- summary(LogR3a)$coefficients
or3a <- exp(coef(LogR3a))
tbl_3a <- data.frame(
  Variable   = rownames(s3a),
  Estimate   = ifelse(abs(s3a[, 1]) < 0.001, sprintf("%.3e", s3a[, 1]), sprintf("%.4f", s3a[, 1])),
  Std_Error  = ifelse(abs(s3a[, 2]) < 0.001, sprintf("%.3e", s3a[, 2]), sprintf("%.4f", s3a[, 2])),
  z_value    = sprintf("%.3f", s3a[, 3]),
  p_value    = ifelse(s3a[, 4] < 0.001, sprintf("%.2e ***", s3a[, 4]),
                      ifelse(s3a[, 4] < 0.05,  sprintf("%.4f *", s3a[, 4]), sprintf("%.4f (ns)", s3a[, 4]))),
  Odds_Ratio = sprintf("%.4f", or3a),
  row.names  = NULL
)

cond_tbl <- data.frame(
  Scenario = c(
    "Discount (+1%) at Lightweight 1kg (1,000g)",
    "Discount (+1%) at Heavyweight 5kg (5,000g)",
    "Product Cost (+$100)"
  ),
  Conditional_OR = sprintf("%.4f", c(
    exp(b_disc + b_int * 1000),
    exp(b_disc + b_int * 5000),
    exp(coef(LogR3a)["Cost_of_the_Product"] * 100)
  )),
  Odds_Change = c(
    "+19.8% (36.9x at 20% discount)",
    "+6.3% (buffered by weight)",
    "-15.3% (higher priority)"
  ),
  row.names = NULL
)
cond_tbl

# ==============================================================================
# 三、 階段一（選模）：訓練集配適度與 10-Fold Cross-Validation 比較表
# ==============================================================================
library(boot)
set.seed(123)

cost_05 <- function(r, pi = 0) mean((pi >= 0.5) != r)
cost_04 <- function(r, pi = 0) mean((pi >= 0.4) != r)

eval_train <- function(model, model_name) {
  cv_05 <- cv.glm(train_data, model, cost = cost_05, K = 10)$delta[1]
  cv_04 <- cv.glm(train_data, model, cost = cost_04, K = 10)$delta[1]
  
  return(data.frame(
    Model          = model_name,
    Train_Deviance = round(deviance(model), 1),
    Train_DF       = df.residual(model),
    Train_AIC      = round(AIC(model), 1),
    CV_Err_0.5     = sprintf("%.2f%%", cv_05 * 100),
    CV_Err_0.4     = sprintf("%.2f%%", cv_04 * 100)
  ))
}

train_comparison <- rbind(
  eval_train(LogR1,  "1. Full model (LogR1)"),
  eval_train(LogR2,  "2. Reduced model (LogR2)"),
  eval_train(LogR3a, "3a. Interaction model: discount x weight (LogR3a)"),
  eval_train(LogR3b, "3b. Interaction model: discount x mode of shipment (LogR3b)")
)

cat("\n================ 階段一：訓練集選模比較表 (AIC & 10-Fold CV) ================\n")
print(train_comparison, row.names = FALSE)

# ==============================================================================
# 四、 階段二（驗證）：獨立測試集泛化表現比較表
# ==============================================================================
actual <- test_data$Reached.on.Time_Y.N

eval_test <- function(model, model_name) {
  probs   <- predict(model, newdata = test_data, type = "response")
  auc_val <- as.numeric(auc(roc(actual, probs, quiet = TRUE)))
  
  pred_05 <- ifelse(probs >= 0.5, 1, 0)
  err_05  <- mean(pred_05 != actual)
  sens_05 <- sum(pred_05 == 1 & actual == 1) / sum(actual == 1)
  
  pred_04 <- ifelse(probs >= 0.4, 1, 0)
  err_04  <- mean(pred_04 != actual)
  sens_04 <- sum(pred_04 == 1 & actual == 1) / sum(actual == 1)
  
  return(data.frame(
    Model                = model_name,
    Test_AUC             = round(auc_val, 4),
    Test_Err_0.5         = sprintf("%.2f%%", err_05 * 100),
    Test_Err_0.4         = sprintf("%.2f%%", err_04 * 100),
    Test_Sensitivity_0.5 = sprintf("%.2f%%", sens_05 * 100),
    Test_Sensitivity_0.4 = sprintf("%.2f%%", sens_04 * 100)
  ))
}

test_comparison <- rbind(
  eval_test(LogR1,  "1. Full model (LogR1)"),
  eval_test(LogR2,  "2. Reduced model (LogR2)"),
  eval_test(LogR3a, "3a. Interaction model: discount x weight (LogR3a)"),
  eval_test(LogR3b, "3b. Interaction model: discount x mode of shipment (LogR3b)")
)

cat("\n================ 階段二：獨立測試集驗證比較表 ================\n")
print(test_comparison, row.names = FALSE)

# ==============================================================================
# 五、 使用最終選定模型 (LogR3a) 進行測試集預測與混淆矩陣評估 (ISLR Ch4.4.3)
# ==============================================================================
# 根據比較表，LogR3a 具有最低 AIC (8444.4) 與最低測試集誤判率 (34.45%)，選為最終模型
best_model <- LogR3a
prob_test  <- predict(best_model, newdata = test_data, type = "response")

# 計算 Prior Benchmark (全猜多數類別的錯誤率)
prior_table   <- table(actual)
benchmark_err <- min(prior_table) / sum(prior_table)
cat(sprintf("\n=== Prior Benchmark (全猜會延遲的錯誤率): %.2f%% ===\n", benchmark_err * 100))


# 【整合進 QMD 表格 2-6】改寫 Confusion_Matrix() 使其同時印出報表並回傳表格物件
Confusion_Matrix <- function(thresh) {
  pred <- ifelse(prob_test >= thresh, 1, 0) 
  
  pred_fac <- factor(pred, levels = c(0, 1), labels = c("Pred: OnTime(0)", "Pred: Delayed(1)"))
  act_fac  <- factor(actual, levels = c(0, 1), labels = c("True: OnTime(0)", "True: Delayed(1)"))
  
  cm <- table(pred_fac, act_fac)
  cm_with_total <- addmargins(cm)
  rownames(cm_with_total)[3] <- "Total"
  colnames(cm_with_total)[3] <- "Total"
  
  TN <- cm[1, 1]; FN <- cm[1, 2]
  FP <- cm[2, 1]; TP <- cm[2, 2]
  
  overall_err <- (FP + FN) / sum(cm)
  FPR <- FP / (TN + FP) # Type 1 Error
  FNR <- FN / (TP + FN) # Type 2 Error
  TPR <- TP / (TP + FN) # Sensitivity
  TNR <- TN / (TN + FP) # Specificity
  
  cat(sprintf("\n====== Final Model (LogR3a) | Threshold = %.1f ======\n", thresh))
  print(cm_with_total)
  cat(sprintf("Overall Misclassification Rate : %.2f%% (vs Benchmark %.2f%%)\n", overall_err * 100, benchmark_err * 100))
  cat(sprintf("False Positive Rate (Type 1) : %.2f%% (Specificity = %.2f%%)\n", FPR * 100, TNR * 100))
  cat(sprintf("False Negative Rate (Type 2) : %.2f%% (Sensitivity = %.2f%%)\n", FNR * 100, TPR * 100))
  
  invisible(list(
    cm      = cm_with_total,
    metrics = sprintf("%.2f%%", c(overall_err, TPR, TNR, FPR, FNR) * 100)
  ))
}

res_05 <- Confusion_Matrix(0.5)
res_04 <- Confusion_Matrix(0.4)

cm_05_tbl   <- res_05$cm
cm_04_tbl   <- res_04$cm
metrics_tbl <- data.frame(
  Metric = c(
    "Overall Error (vs 39.79% Benchmark)",
    "Sensitivity / TPR (Delayed Caught)",
    "Specificity / TNR (On-Time Caught)",
    "False Positive Rate (Type 1)",
    "False Negative Rate (Type 2)"
  ),
  `Threshold = 0.5` = res_05$metrics,
  `Threshold = 0.4` = res_04$metrics,
  check.names = FALSE
)
metrics_tbl
# ==============================================================================
# 六、 繪製「Varying the threshold」與「ROC Curve」 (基於最佳模型 LogR3a)
# ==============================================================================
# 圖一：Varying the threshold 錯誤率變化圖
actual  <- test_data$Reached.on.Time_Y.N
prob_log3a  <- predict(LogR3a, newdata = test_data, type = "response")

thresholds  <- seq(0.05, 0.95, by = 0.01)
overall_vec <- numeric(length(thresholds))
fpr_vec     <- numeric(length(thresholds))
fnr_vec     <- numeric(length(thresholds))

for (i in seq_along(thresholds)) {
  t <- thresholds[i]
  p <- ifelse(prob_log3a >= t, 1, 0)
  overall_vec[i] <- mean(p != actual)
  fpr_vec[i]     <- sum(p == 1 & actual == 0) / sum(actual == 0)
  fnr_vec[i]     <- sum(p == 0 & actual == 1) / sum(actual == 1)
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

# 圖二：單一最終模型 ROC Curve 
# 1. 抓取 LogR3a 的真實值與預測機率 
roc_obj <- roc(actual, prob_log3a, quiet = TRUE)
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

# 3. 繪製 ROC 圖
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
# 七、 進階視覺化：多模型 ROC Curve 比較圖 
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
  "Full (LogR1): AUC = 0.7341"      = roc_logR1,
  "Reduced (LogR2): AUC = 0.7336"   = roc_logR2,
  "Without Discount: AUC = 0.6974"  = roc_no_disc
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
# 八、交互作用視覺化：不同商品重量下的「折扣 vs. 延遲機率」預測曲線 (含 95% CI)
# ==============================================================================

# 1. 建立模擬預測資料網格 (固定其他控制變數為中位數或基準類別)
grid_interaction <- expand.grid(
  Discount_offered    = seq(min(train_data$Discount_offered), max(train_data$Discount_offered), by = 1),
  Weight_in_gms       = c(1000, 3000, 5000), # 比較三種典型重量：1kg(輕量)、3kg(中等)、5kg(重量級)
  Customer_care_calls = median(train_data$Customer_care_calls),
  Cost_of_the_Product = median(train_data$Cost_of_the_Product),
  Prior_purchases     = median(train_data$Prior_purchases),
  Product_importance  = factor("low", levels = levels(train_data$Product_importance))
)

# 2. 使用最終模型 LogR3a 計算預測值與 95% 信賴區間
# 嚴謹做法：先在 link (log-odds) 尺度計算 fit ± 1.96*se.fit，再用 plogis() 轉回 [0, 1] 機率
pred_link <- predict(LogR3a, newdata = grid_interaction, type = "link", se.fit = TRUE)

grid_interaction$Pred_Prob <- plogis(pred_link$fit)
grid_interaction$CI_Lower  <- plogis(pred_link$fit - 1.96 * pred_link$se.fit)
grid_interaction$CI_Upper  <- plogis(pred_link$fit + 1.96 * pred_link$se.fit)

# 3. 將重量轉為易讀標籤因子 
grid_interaction$Weight_Label <- factor(
  grid_interaction$Weight_in_gms,
  levels = c(1000, 3000, 5000),
  labels = c("Light (1,000g / 1kg)", "Medium (3,000g / 3kg)", "Heavy (5,000g / 5kg)")
)

# 4. 繪製交互作用曲線與 95% 信賴區間陰影圖
logR_p4 <- ggplot(grid_interaction, aes(x = Discount_offered, y = Pred_Prob, 
                                        color = Weight_Label, fill = Weight_Label, linetype = Weight_Label)) +
  geom_ribbon(aes(ymin = CI_Lower, ymax = CI_Upper), alpha = 0.15, color = NA) +
  geom_line(linewidth = 1.0) +
  geom_hline(yintercept = c(0.4, 0.5), linetype = "dotted", color = "gray50", linewidth = 0.6) +
  # 稍微調整文字標籤 x 座標至 38 左右，避開左側密集的曲線交會區，畫面更乾淨
  annotate("text", x = 38, y = 0.42, 
           label = "Alert Threshold = 0.4", color = "gray35", size = 3.2, hjust = 0) +
  annotate("text", x = 38, y = 0.52, 
           label = "Standard Threshold = 0.5", color = "gray35", size = 3.2, hjust = 0) +
  scale_color_manual(values = c("#d95f02", "#7570b3", "#1f78b4")) +
  scale_fill_manual(values = c("#d95f02", "#7570b3", "#1f78b4")) +
  scale_linetype_manual(values = c("solid", "longdash", "dashed")) +
  
  # 將 X 軸切分為每 5% 一個主刻度 (0, 5, 10, ..., 65)
  scale_x_continuous(breaks = seq(0, 65, by = 5)) +
  
  scale_y_continuous(breaks = seq(0, 1, by = 0.2), limits = c(0, 1)) +
  labs(
    title = "Interaction Effect: Discount vs. Weight on Delay Probability (LogR3a)",
    x = "Discount Offered (%)",
    y = "Predicted Probability of Delay (95% CI)"
  ) +
  theme_bw() +
  theme(
    panel.border      = element_rect(color = "black", linewidth = 0.8),
    plot.title        = element_text(hjust = 0.5, face = "bold", size = 12.5),
    axis.title        = element_text(size = 11, color = "black"),
    axis.text         = element_text(size = 10, color = "black"),
    legend.position   = c(0.78, 0.20),
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title      = element_blank(),
    legend.text       = element_text(size = 9),
    legend.key.width  = unit(1.2, "cm")
  )

logR_p4

# 5. 匯出高解析度圖片
ggsave("02_logistic_regression_p4_interaction.png", plot = logR_p4, width = 6.67, height = 5.33, dpi = 300)
