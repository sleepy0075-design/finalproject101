# ==============================================================================
# 01_linear_regression.R
# 目標：找出促銷源頭，探討哪些商品與訂單屬性決定折扣金額 (Discount_offered)
# ==============================================================================
library(MASS)      # 用於 studres() 計算學生化殘差
library(tidyverse)

train_data <- readRDS("train_data.rds")
test_data  <- readRDS("test_data.rds")

# 將資料集中的類別變數統一轉為 factor（並對齊 train / test levels）
cat_cols <- intersect(
  c("Product_importance", "Mode_of_Shipment", "Warehouse_block", "Gender"),
  names(train_data)
)

for (col in cat_cols) {
  train_data[[col]] <- factor(train_data[[col]])
  if (col %in% names(test_data)) {
    test_data[[col]] <- factor(test_data[[col]], levels = levels(train_data[[col]]))
  }
}

if ("Reached.on.Time_Y.N" %in% names(train_data)) {
  train_data$Reached.on.Time_Y.N <- factor(train_data$Reached.on.Time_Y.N, levels = c(0, 1))
}
if ("Reached.on.Time_Y.N" %in% names(test_data)) {
  test_data$Reached.on.Time_Y.N <- factor(test_data$Reached.on.Time_Y.N, levels = c(0, 1))
}

# ==============================================================================
# 一、 目標變數轉換與線性回歸模型（含全部變數除應變數模型檢驗遺漏變數）
# ==============================================================================
summary(train_data$Discount_offered)

# Discount_offered 呈右偏分布；若含 <= 0 則改用 log1p() 避免 log(0) 產生 -Inf
use_log1p <- min(train_data$Discount_offered, na.rm = TRUE) <= 0
lhs_expr  <- if (use_log1p) "log1p(Discount_offered)" else "log(Discount_offered)"

# 0. 全部變數模型（排除應變數 Discount_offered 與識別欄 ID）— 檢驗遺漏變數問題
all_predictors <- setdiff(names(train_data), c("Discount_offered", "ID"))
f_all <- as.formula(paste(lhs_expr, "~", paste(all_predictors, collapse = " + ")))
LinR_all <- lm(f_all, data = train_data)

cat("\n================ 0. 全部變數模型（排除應變數 Discount_offered） ================\n")
print(summary(LinR_all))

# 1. 原先選定之 5 變數模型 (LinR1)
f_part1 <- as.formula(
  paste(lhs_expr, "~ Weight_in_gms + Cost_of_the_Product + Prior_purchases + Customer_rating + Product_importance")
)
LinR1 <- lm(f_part1, data = train_data)
summary(LinR1)

# ==============================================================================
# 二、 反向逐步變數篩選 (Backward Selection - ISLR Ch3.2.2)
# ==============================================================================
# 1. 在 LinR1 基礎上剔除不顯著變數 (Customer_rating) 建立精簡模型 LinR2
LinR2 <- update(LinR1, . ~ . - Customer_rating)
summary(LinR2)

# 2. 從全變數模型 LinR_all 出發進行 Backward Selection 建立 LinR_step
LinR_step <- step(LinR_all, direction = "backward", trace = FALSE)
cat("\n================ 3. 全變數起點之反向逐步篩選模型 (LinR_step) ================\n")
print(summary(LinR_step))

# 3. 多模型篩選比較表 (Adjusted R^2、RSE、F-statistic)
eval_linear <- function(model, model_name) {
  s <- summary(model)
  data.frame(
    Model  = model_name,
    Adj_R2 = round(s$adj.r.squared, 4),
    RSE    = round(s$sigma, 4),
    F_stat = round(s$fstatistic[1], 1)
  )
}

model_comparison_lin <- rbind(
  eval_linear(LinR_all,  "0. 全部變數除應變數 (LinR_all)"),
  eval_linear(LinR1,     "1. 原 5 變數模型 (LinR1)"),
  eval_linear(LinR2,     "2. 剔除 Customer_rating (LinR2)"),
  eval_linear(LinR_step, "3. 全變數反向逐步篩選 (LinR_step)")
)

cat("\n================ 線性回歸模型篩選比較表 ================\n")
print(model_comparison_lin, row.names = FALSE)

# 4. 依最高 Adjusted R^2 選定最終模型並檢視係數
best_idx <- which.max(model_comparison_lin$Adj_R2)
best_lin <- list(LinR_all, LinR1, LinR2, LinR_step)[[best_idx]]

cat(sprintf("\n=== 最終選定線性回歸模型: %s ===\n", model_comparison_lin$Model[best_idx]))
print(coef(best_lin))

b_coef <- coef(best_lin)
if ("Weight_in_gms" %in% names(b_coef)) {
  cat(sprintf("重量係數 (Weight_in_gms): %.6f（負值代表較輕商品傾向獲得較高折扣）\n", b_coef["Weight_in_gms"]))
}
if ("Cost_of_the_Product" %in% names(b_coef)) {
  cat(sprintf("商品成本係數 (Cost_of_the_Product): %.6f\n", b_coef["Cost_of_the_Product"]))
}
if ("Prior_purchases" %in% names(b_coef)) {
  cat(sprintf("過往購買次數係數 (Prior_purchases): %.6f\n", b_coef["Prior_purchases"]))
}

# ==============================================================================
# 三、 繪製 ISLR Ch3.3.3 診斷圖 (Residuals vs. Fitted & Leverage vs. StudRes)
# ==============================================================================
# 圖一：Residuals vs. Fitted（檢驗非線性關係 Non-linearity 與變異數不齊一 Heteroscedasticity）
df_resid <- data.frame(
  Fitted = fitted(best_lin),
  Resid  = resid(best_lin)
)

linR_p1 <- ggplot(df_resid, aes(x = Fitted, y = Resid)) +
  geom_point(alpha = 0.25, color = "gray35", size = 1.2) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "black", linewidth = 0.7) +
  geom_smooth(method = "loess", se = FALSE, color = "#d95f02", linewidth = 1.0) +
  labs(
    title = "Residuals vs. Fitted (Non-linearity & Heteroscedasticity)",
    x = "Fitted Values",
    y = "Residuals"
  ) +
  theme_bw() +
  theme(
    panel.border = element_rect(color = "black", linewidth = 0.8),
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 11, color = "black"),
    axis.text = element_text(size = 10, color = "black")
  )

linR_p1

ggsave("RScript/01_linear_regression_p1_resid_fitted.png", plot = linR_p1, width = 6.67, height = 5.33, dpi = 300)

# 圖二：Studentized Residuals vs. Leverage（檢驗離群值 |r_i| > 3 與高槓桿點 h_i）
stud_res <- studres(best_lin)
lev_vals <- hatvalues(best_lin)
p_num    <- length(coef(best_lin)) - 1
n_obs    <- nrow(model.frame(best_lin))
lev_ref  <- (p_num + 1) / n_obs

n_outliers <- sum(abs(stud_res) > 3, na.rm = TRUE)
n_high_lev <- sum(lev_vals > 2 * lev_ref, na.rm = TRUE)

cat("\n================ 離群值與高槓桿點診斷 ================\n")
cat(sprintf("學生化殘差 |r_i| > 3 的筆數: %d 筆\n", n_outliers))
cat(sprintf("槓桿統計量基準值 (p+1)/n: %.5f | 超過 2*(p+1)/n 的筆數: %d 筆\n", lev_ref, n_high_lev))

df_lev <- data.frame(
  Leverage = lev_vals,
  StudRes  = stud_res
)

linR_p2 <- ggplot(df_lev, aes(x = Leverage, y = StudRes)) +
  geom_point(alpha = 0.25, color = "#1f78b4", size = 1.2) +
  geom_hline(yintercept = c(-3, 3), linetype = "dashed", color = "#d95f02", linewidth = 0.8) +
  geom_vline(xintercept = lev_ref, linetype = "dotted", color = "black", linewidth = 0.8) +
  labs(
    title = "Studentized Residuals vs. Leverage",
    x = "Leverage Statistic (h_i)",
    y = "Studentized Residuals"
  ) +
  theme_bw() +
  theme(
    panel.border = element_rect(color = "black", linewidth = 0.8),
    plot.title = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title = element_text(size = 11, color = "black"),
    axis.text = element_text(size = 10, color = "black")
  )

linR_p2

ggsave("RScript/01_linear_regression_p2_leverage_outliers.png", plot = linR_p2, width = 6.67, height = 5.33, dpi = 300)

# ==============================================================================
# 四、 多重共線性檢定 (VIF < 5 代表無嚴重共線性問題)
# ==============================================================================
calc_vif_manual <- function(model) {
  mm <- model.matrix(model)
  if ("(Intercept)" %in% colnames(mm)) {
    mm <- mm[, colnames(mm) != "(Intercept)", drop = FALSE]
  }
  if (ncol(mm) < 2) return(rep(1, ncol(mm)))
  vifs <- sapply(seq_len(ncol(mm)), function(j) {
    y_j <- mm[, j]
    x_other <- mm[, -j, drop = FALSE]
    1 / (1 - summary(lm(y_j ~ x_other))$r.squared)
  })
  names(vifs) <- colnames(mm)
  round(vifs, 3)
}

cat("\n================ 最終模型 VIF 檢定 ================\n")
print(calc_vif_manual(best_lin))