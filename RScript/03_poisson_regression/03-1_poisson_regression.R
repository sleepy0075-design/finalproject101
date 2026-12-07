
# PR1：All Candidate Variables

library(tidyverse)
library(ggplot2)

# 1. read RDS -------------------------------------------------
train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# 2.Examine the sample mean and sample variance of the dependent variable.----

# Training Data
PR1mean <- mean(
  train_data$Customer_care_calls,
  na.rm = TRUE
)

PR1var <- var(
  train_data$Customer_care_calls,
  na.rm = TRUE
)

# Testing Data
PR1test_mean <- mean(
  test_data$Customer_care_calls,
  na.rm = TRUE
)

PR1test_var <- var(
  test_data$Customer_care_calls,
  na.rm = TRUE
)

# Full Data
full_data <- bind_rows(train_data, test_data)

PR1full_mean <- mean(
  full_data$Customer_care_calls,
  na.rm = TRUE
)

PR1full_var <- var(
  full_data$Customer_care_calls,
  na.rm = TRUE
)

# Display Results
data.frame(
  Dataset = c("Train", "Test", "Full"),
  Mean = c(PR1mean, PR1test_mean, PR1full_mean),
  Variance = c(PR1var, PR1test_var, PR1full_var)
)
# Variance < Mean，Under dispersion

# 3. Build Poisson regression by train_data-------------------------
PR1 <- glm(Customer_care_calls ~ Cost_of_the_Product + 
             Prior_purchases + 
             Weight_in_gms + 
             Discount_offered + 
             Product_importance + 
             Mode_of_Shipment,
           data = train_data,
           family = poisson(link = "log"))

summary(PR1)

# 4.Interpreting the coefficient:Exp--->"Incidence Rate Ratio" (IRR). ----------
irr1 <- exp(cbind(IRR = coef(PR1), confint.default(PR1)))
round(irr1, 3)

# 5.Log Link Functions and the Interpretation of Multiplicative Effects
cost_100_PR1 <- (exp(coef(PR1)["Cost_of_the_Product"] * 100) - 1) * 100
paste0("Expected change in customer service call for every NT$100 increase in product cost：", 
       round(cost_100_PR1, 2), "%")

# 6. Check for over dispersion/under dispersion -------------------------
# 6-1. Test for the Dispersion of Residuals
dispersion1 <- sum(residuals(PR1, type = "pearson")^2) / PR1$df.residual
dispersion1 
PR1_q <- glm(formula(PR1), data = train_data, family = quasipoisson)
cbind(Poisson_SE = summary(PR1)$coefficients[, "Std. Error"],
      Quasi_SE   = summary(PR1_q)$coefficients[, "Std. Error"])
# ≈1: Suitable ; >1: Over dispersion; <1: Under dispersion

# 6-2. Null Deviance v.s Residual Deviance
dev_reduction_PR1 <- (PR1$null.deviance - PR1$deviance) / PR1$null.deviance * 100
c(Null_Deviance = PR1$null.deviance, 
  Residual_Deviance = PR1$deviance, 
  Deviance_Reduction_Pct = round(dev_reduction_PR1, 2))

# 7. test -----------------------------------------
test_data$Predict <- predict(PR1, newdata = test_data, type = "response")

# Test MSE
PR1mse  <- mean((test_data$Customer_care_calls - test_data$Predict)^2)
PR1rmse <- sqrt(PR1mse)
PR1mae  <- mean(abs(test_data$Customer_care_calls - test_data$Predict))

# Null Model
PR1_base_predict <- mean(train_data$Customer_care_calls)
PR1_base_mse     <- mean((test_data$Customer_care_calls - PR1_base_predict)^2)
PR1_base_rmse    <- sqrt(PR1_base_mse)

# Comparison Table of Evaluation Indicators
c(MSE_model = PR1mse, MSE_baseline = PR1_base_mse,
  RMSE_model = PR1rmse, RMSE_baseline = PR1_base_rmse, 
  MAE = PR1mae)

# Comparison of Poisson Deviance on the Test Set (Lower is Better)
pois_dev <- function(y, mu) {
  2 * sum(ifelse(y == 0, 0, y * log(y / mu)) - (y - mu))
}
c(Test_Deviance_Model = pois_dev(test_data$Customer_care_calls, test_data$Predict),
  Test_Deviance_Baseline = pois_dev(test_data$Customer_care_calls, rep(PR1_base_predict, nrow(test_data))))


# 8. Visualization: Actual vs. Predicted -----------------------------------

ggplot(test_data, aes(x = factor(Customer_care_calls),
                 y = Predict,
                 fill = factor(Customer_care_calls))) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 23,
               size = 3, fill = "white") +
  scale_fill_brewer(palette = "Set2", guide = "none") +
  labs(title = "Poisson Regression1: All Candidate Variables",
       subtitle = "Predicting the Number of Customer Care Calls",
       x = "Actual Number",
       y = "Predicted Number") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank())

ggsave("PR1.png", width = 8, height = 5, dpi = 300)

#plot2
ggplot(test_data,
       aes(x = Customer_care_calls,
           y = Predict)) +
  
  geom_point(alpha = 0.4) +
  
  geom_smooth(method = "lm",
              se = FALSE) +
  
  geom_abline(slope = 1,
              intercept = 0,
              linetype = "dashed") +
  
  labs(
    title = "PR1 Actual vs Predicted",
    x = "Actual Customer Care Calls",
    y = "Predicted Customer Care Calls"
  ) +
  
  theme_minimal()
ggsave("PR1vs.png", width = 8, height = 5, dpi = 300)