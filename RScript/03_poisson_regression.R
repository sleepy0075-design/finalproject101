#   PR1: 全部
#   PR2: 顯著變數
#   PR3: PR1與交互作用
#   (本版本: PR1-PR3 皆加入 Reached.on.Time_Y.N (轉為因子 Delayed) 與 Customer_rating)

# Poisson Regression (ISLR Ch4.6): Predicting Customer_care_calls----
#   PR1: all candidate variables
#   PR2: variables kept after significance screening of PR1
#   PR3: PR1 + interaction  Cost_of_the_Product * Product_importance
# THIS VERSION: all three models also include the delivery outcome
#   Reached.on.Time_Y.N, coded as factor `Delayed` (OnTime = reference, Delayed),
#   and the customer rating `Customer_rating` (numeric score, one coefficient per +1 point).
# Run the whole script top to bottom in ONE R session.
# =====================================================================
#| warning: false
#| message: false
library(tidyverse)
library(ggplot2)

y_name <- "Customer_care_calls"
alpha  <- 0.05   # significance level used to screen variables for PR2


# 0. Helper functions----

# Poisson deviance on new data (lower is better)
pois_dev <- function(y, mu) {
  2 * sum(ifelse(y == 0, 0, y * log(y / mu)) - (y - mu))
}

# % change in expected calls for a `by`-unit increase in a numeric variable
pct_change <- function(model, var = "Cost_of_the_Product", by = 100) {
  b <- coef(model)
  if (!var %in% names(b)) return(NA_real_)
  unname((exp(b[var] * by) - 1) * 100)
}

# Summary, IRR, and Poisson vs quasi-Poisson standard errors
report_model <- function(model, name) {
  cat("\n==================== ", name, " ====================\n", sep = "")
  print(summary(model))
  
  cat("\nIncidence Rate Ratios (IRR) with 95% CI:\n")
  print(round(exp(cbind(IRR = coef(model), confint.default(model))), 3))
  
  cat("\nPoisson vs quasi-Poisson standard errors:\n")
  q <- glm(formula(model), data = train_data, family = quasipoisson)
  print(round(cbind(Poisson_SE = summary(model)$coefficients[, "Std. Error"],
                    Quasi_SE   = summary(q)$coefficients[, "Std. Error"]), 5))
  
  cat("\nExpected change in customer care calls for every 100-unit (NT$100)",
      "increase in product cost:", round(pct_change(model), 2), "%\n")
}

# Training fit + test-set performance of one model
evaluate_model <- function(model, name) {
  pred   <- predict(model, newdata = test_data, type = "response")
  actual <- test_data[[y_name]]
  data.frame(
    Model                  = name,
    AIC                    = AIC(model),
    Null_Deviance          = model$null.deviance,
    Resid_Deviance         = model$deviance,
    Deviance_Reduction_Pct = (model$null.deviance - model$deviance) /
      model$null.deviance * 100,
    Dispersion             = sum(residuals(model, type = "pearson")^2) /
      model$df.residual,
    Test_MSE               = mean((actual - pred)^2),
    Test_RMSE              = sqrt(mean((actual - pred)^2)),
    Test_MAE               = mean(abs(actual - pred)),
    Test_Deviance          = pois_dev(actual, pred)
  )
}





# 1. Read data and sanity checks----
find_rds <- function(f) {
  cand <- c(f, file.path("RScript", f), file.path("..", f),
            file.path("data", f), file.path("..", "data", f))
  hit <- cand[file.exists(cand)]
  if (length(hit) == 0) {
    stop("Cannot find ", f, ". Current directory: ", getwd(),
         ". Run 00_data_prep.R first.")
  }
  hit[1]
}
train_data <- readRDS(find_rds("train_data.rds"))
test_data  <- readRDS(find_rds("test_data.rds"))

# Customer_rating must be a numeric score without missing values in both sets
for (d in list(train_data, test_data)) {
  stopifnot("Customer_rating" %in% names(d),
            is.numeric(d$Customer_rating),
            !anyNA(d$Customer_rating))
}

# Delivery outcome as a factor: 0 = on time (reference level), 1 = delayed
stopifnot(all(train_data$Reached.on.Time_Y.N %in% c(0, 1)),
          all(test_data$Reached.on.Time_Y.N  %in% c(0, 1)))
add_delay <- function(d) {
  d$Delayed <- factor(d$Reached.on.Time_Y.N,
                      levels = c(0, 1), labels = c("OnTime", "Delayed"))
  d
}
train_data <- add_delay(train_data)
test_data  <- add_delay(test_data)
full_data  <- bind_rows(train_data, test_data)

## 1-1. Confirm the 70/30 split----
print(data.frame(
  Dataset = c("Train", "Test", "Full"),
  N       = c(nrow(train_data), nrow(test_data), nrow(full_data)),
  Pct     = round(c(nrow(train_data), nrow(test_data), nrow(full_data)) /
                    nrow(full_data) * 100, 1)
))

## 1-2. Categorical variables must have the same levels in train and test----
for (v in c("Product_importance", "Mode_of_Shipment", "Delayed")) {
  stopifnot(identical(levels(factor(train_data[[v]])),
                      levels(factor(test_data[[v]]))))
}
# The FIRST level is the reference group in every model below
cat("Levels of Product_importance (first = reference):",
    levels(factor(train_data$Product_importance)), "\n")
cat("Levels of Delayed (first = reference):", levels(train_data$Delayed), "\n")

## 1-3. Delivery status in train and test----
print(rbind(Train = table(train_data$Delayed),
            Test  = table(test_data$Delayed)))





# 2. Mean vs variance of the dependent variable (Poisson: Var = Mean)----

print(data.frame(
  Dataset  = c("Train", "Test", "Full"),
  Mean     = c(mean(train_data[[y_name]]), mean(test_data[[y_name]]),
               mean(full_data[[y_name]])),
  Variance = c(var(train_data[[y_name]]), var(test_data[[y_name]]),
               var(full_data[[y_name]]))
))
# Variance < Mean  ->  under-dispersion (Poisson standard errors are too large)

## 2-1. Customer_care_calls by delivery status (train)----
print(train_data %>%
        group_by(Delayed) %>%
        summarise(N        = n(),
                  Mean     = mean(.data[[y_name]]),
                  Variance = var(.data[[y_name]]),
                  .groups  = "drop"))





## 2-2. Customer_care_calls by Customer_rating (train)----
print(train_data %>%
        group_by(Customer_rating) %>%
        summarise(N        = n(),
                  Mean     = mean(.data[[y_name]]),
                  Variance = var(.data[[y_name]]),
                  .groups  = "drop"))





# 3. PR1: all candidate variables ----

PR1 <- glm(Customer_care_calls ~ Cost_of_the_Product +
             Prior_purchases +
             Weight_in_gms +
             Discount_offered +
             Product_importance +
             Mode_of_Shipment +
             Customer_rating +
             Delayed,
           data = train_data,
           family = poisson(link = "log"))

## 3-1. Coefficient-level table (z value and p value of each coefficient)----
coef_PR1 <- as.data.frame(coef(summary(PR1)))
significance_PR1 <- data.frame(
  Variable    = rownames(coef_PR1),
  Estimate    = round(coef_PR1[, "Estimate"], 4),
  Z_value     = round(coef_PR1[, "z value"], 3),
  P_value     = round(coef_PR1[, "Pr(>|z|)"], 4),
  Significant = ifelse(coef_PR1[, "Pr(>|z|)"] < alpha, "Yes", "No"),
  row.names   = NULL
)
print(significance_PR1)

## 3-2. Variable-level table----
# (likelihood-ratio test; a multi-level factor is tested as ONE variable instead of level by level)
d1 <- drop1(PR1, test = "Chisq")
variable_test <- data.frame(
  Variable = rownames(d1),
  Df       = d1$Df,
  LRT      = round(d1$LRT, 3),
  P_value  = round(d1$`Pr(>Chi)`, 4),
  row.names = NULL
)[-1, ]                                   # drop the "<none>" row
variable_test$Selected <- ifelse(variable_test$P_value < alpha, "Yes", "No")
print(variable_test)

## 3-3. Sensitivity check: the same screening under quasi-Poisson (F test).----
#      Because of under-dispersion, Poisson p-values are conservative.
print(drop1(glm(formula(PR1), data = train_data, family = quasipoisson),
            test = "F"))





# 4. PR2: keep only the variables that pass the screening in 3-2----

selected_vars <- variable_test$Variable[variable_test$P_value < alpha]
stopifnot(length(selected_vars) > 0)
cat("Variables kept for PR2:", selected_vars, "\n")

PR2 <- glm(reformulate(selected_vars, response = y_name),
           data = train_data,
           family = poisson(link = "log"))





# 5. PR3: PR1 + interaction Cost_of_the_Product * Product_importance----

PR3 <- glm(Customer_care_calls ~ Cost_of_the_Product * Product_importance +
             Prior_purchases +
             Weight_in_gms +
             Discount_offered +
             Mode_of_Shipment +
             Customer_rating +
             Delayed,
           data = train_data,
           family = poisson(link = "log"))

## 5-1. Is the interaction significant? (PR1 = PR3 without the interaction)----
print(anova(PR1, PR3, test = "Chisq"))

## 5-2. Effect of +100 in cost within EACH importance level----
#      (works whichever level is the reference group)
b          <- coef(PR3)
imp_levels <- levels(factor(train_data$Product_importance))
effect_by_level <- sapply(imp_levels, function(lv) {
  inter_name <- paste0("Cost_of_the_Product:Product_importance", lv)
  slope <- unname(b["Cost_of_the_Product"]) +
    if (inter_name %in% names(b)) unname(b[inter_name]) else 0
  (exp(100 * slope) - 1) * 100
})
print(data.frame(Product_importance = imp_levels,
                 Pct_change_per_100_cost = round(effect_by_level, 2),
                 row.names = NULL))





## 5-3. Effect of delivery delay (Delayed vs OnTime) in each model----
#      IRR = ratio of expected calls, delayed vs on-time, other variables held fixed.
#      LRT_p tests the Delayed term alone (drop1); if PR2 dropped Delayed in the
#      screening step it is reported as "not in model".
delay_effect <- function(model, name) {
  if (!"DelayedDelayed" %in% names(coef(model))) {
    return(data.frame(Model = name, Note = "Delayed not in model"))
  }
  b   <- unname(coef(model)["DelayedDelayed"])
  ci  <- confint.default(model)["DelayedDelayed", ]
  lrt <- drop1(model, scope = "Delayed", test = "Chisq")
  data.frame(
    Model       = name,
    Coefficient = b,
    IRR         = exp(b),
    IRR_CI_low  = unname(exp(ci[1])),
    IRR_CI_high = unname(exp(ci[2])),
    Pct_change  = (exp(b) - 1) * 100,
    Wald_p      = coef(summary(model))["DelayedDelayed", "Pr(>|z|)"],
    LRT_p       = lrt$`Pr(>Chi)`[2]
  )
}
print(bind_rows(delay_effect(PR1, "PR1"),
                delay_effect(PR2, "PR2"),
                delay_effect(PR3, "PR3")) %>%
        mutate(across(where(is.numeric), ~ round(.x, 4))),
      row.names = FALSE)





## 5-4. Effect of Customer_rating (+1 point) in each model----
#      IRR = ratio of expected calls for a 1-point higher rating, other variables fixed.
#      LRT_p tests the Customer_rating term alone (drop1); if PR2 dropped it in the
#      screening step it is reported as "not in model".
rating_effect <- function(model, name) {
  if (!"Customer_rating" %in% names(coef(model))) {
    return(data.frame(Model = name, Note = "Customer_rating not in model"))
  }
  b   <- unname(coef(model)["Customer_rating"])
  ci  <- confint.default(model)["Customer_rating", ]
  lrt <- drop1(model, scope = "Customer_rating", test = "Chisq")
  data.frame(
    Model       = name,
    Coefficient = b,
    IRR         = exp(b),
    IRR_CI_low  = unname(exp(ci[1])),
    IRR_CI_high = unname(exp(ci[2])),
    Pct_change  = (exp(b) - 1) * 100,
    Wald_p      = coef(summary(model))["Customer_rating", "Pr(>|z|)"],
    LRT_p       = lrt$`Pr(>Chi)`[2]
  )
}
print(bind_rows(rating_effect(PR1, "PR1"),
                rating_effect(PR2, "PR2"),
                rating_effect(PR3, "PR3")) %>%
        mutate(across(where(is.numeric), ~ round(.x, 4))),
      row.names = FALSE)





# 6. Model reports (summary, IRR, quasi-Poisson SE, +100 cost effect)----

report_model(PR1, "PR1: All Candidate Variables")
report_model(PR2, "PR2: Significant Variables")
report_model(PR3, "PR3: Interaction Model")





# 7. Model comparison on the TEST set (plus a null baseline)----

actual        <- test_data[[y_name]]
baseline_pred <- mean(train_data[[y_name]])

baseline_row <- data.frame(
  Model = "Null (train mean)",
  AIC = NA, Null_Deviance = NA, Resid_Deviance = NA,
  Deviance_Reduction_Pct = NA, Dispersion = NA,
  Test_MSE      = mean((actual - baseline_pred)^2),
  Test_RMSE     = sqrt(mean((actual - baseline_pred)^2)),
  Test_MAE      = mean(abs(actual - baseline_pred)),
  Test_Deviance = pois_dev(actual, rep(baseline_pred, length(actual)))
)

comparison <- bind_rows(evaluate_model(PR1, "PR1"),
                        evaluate_model(PR2, "PR2"),
                        evaluate_model(PR3, "PR3"),
                        baseline_row)
print(comparison %>% mutate(across(where(is.numeric), ~ round(.x, 4))),
      row.names = FALSE)





# 8. Visualization: actual vs predicted----

pred_wide <- tibble(
  Actual = actual,
  PR1 = predict(PR1, newdata = test_data, type = "response"),
  PR2 = predict(PR2, newdata = test_data, type = "response"),
  PR3 = predict(PR3, newdata = test_data, type = "response")
)

plot_titles <- c(PR1 = "Poisson Regression1 (with Delay): All Candidate Variables",
                 PR2 = "Poisson Regression2 (with Delay): Significant Independent Variables",
                 PR3 = "Poisson Regression 3 (with Delay): Model with Interaction Term")

## Same y-axis range for every model, so the plots are directly comparable----
pred_range <- range(unlist(pred_wide[c("PR1", "PR2", "PR3")])) + c(-0.05, 0.05)

base_theme <- theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank())

plot_box <- function(id) {
  df <- tibble(Actual = pred_wide$Actual, Predicted = pred_wide[[id]])
  ggplot(df, aes(x = factor(Actual), y = Predicted, fill = factor(Actual))) +
    geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.6) +
    stat_summary(fun = mean, geom = "point", shape = 23,
                 size = 3, fill = "white") +
    geom_hline(yintercept = baseline_pred, linetype = "dashed",
               color = "grey40") +
    scale_fill_brewer(palette = "Set2", guide = "none") +
    coord_cartesian(ylim = pred_range) +
    labs(title = plot_titles[[id]],
         subtitle = paste0("Predicting the Number of Customer Care Calls\n",
                           "(dashed line = training mean; same y-axis for PR1-PR3)"),
         x = "Actual Number", y = "Predicted Number") +
    base_theme
}

plot_scatter <- function(id) {
  df <- tibble(Actual = pred_wide$Actual, Predicted = pred_wide[[id]])
  ggplot(df, aes(x = Actual, y = Predicted)) +
    geom_jitter(width = 0.15, height = 0, alpha = 0.3) +
    geom_smooth(method = "lm", formula = y ~ x, se = FALSE) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
    coord_cartesian(ylim = range(actual)) +   # full range of actual values
    labs(title = paste0(id, " Actual vs Predicted"),
         subtitle = "Dashed line = perfect prediction (y = x)",
         x = "Actual Customer Care Calls",
         y = "Predicted Customer Care Calls") +
    theme_minimal(base_size = 14)
}

for (id in c("PR1", "PR2", "PR3")) {
  p_box <- plot_box(id)
  print(p_box)
  ggsave(paste0(id, "_delay.png"), plot = p_box, width = 8, height = 5, dpi = 300)
  
  p_sc <- plot_scatter(id)
  print(p_sc)
  ggsave(paste0(id, "vs_delay.png"), plot = p_sc, width = 8, height = 5, dpi = 300)
}

## Side-by-side comparison of the three models----
pred_long <- pred_wide %>%
  pivot_longer(c(PR1, PR2, PR3), names_to = "Model", values_to = "Predicted") %>%
  mutate(Model = factor(Model, levels = c("PR1", "PR2", "PR3"),
                        labels = c("PR1: All variables",
                                   "PR2: Significant variables",
                                   "PR3: With interaction")))

p_all <- ggplot(pred_long, aes(x = factor(Actual), y = Predicted,
                               fill = factor(Actual))) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 23,
               size = 2.5, fill = "white") +
  geom_hline(yintercept = baseline_pred, linetype = "dashed", color = "grey40") +
  facet_wrap(~ Model) +
  scale_fill_brewer(palette = "Set2", guide = "none") +
  coord_cartesian(ylim = pred_range) +
  labs(title = "Poisson Regression: PR1 vs PR2 vs PR3",
       subtitle = "Predicted number of customer care calls by actual number (test set)",
       x = "Actual Number", y = "Predicted Number") +
  base_theme
print(p_all)
ggsave("PR_compare_delay.png", plot = p_all, width = 12, height = 5, dpi = 300)





# 9. Why do the three plots look alike? (diagnostics)----

# If the predictors carry little information, every prediction stays close to
# the overall mean, so PR1/PR2/PR3 produce almost the same picture.
print(pred_long %>%
        group_by(Model) %>%
        summarise(Pred_Min = min(Predicted), Pred_Max = max(Predicted),
                  Pred_SD = sd(Predicted), .groups = "drop") %>%
        mutate(Actual_SD = sd(actual)) %>%
        mutate(across(where(is.numeric), ~ round(.x, 4))))

## Correlation between the predictions of the three models----
print(round(cor(pred_wide[c("PR1", "PR2", "PR3")]), 4))