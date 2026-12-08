
# PR2：Compare Significant Independent Variables

library(tidyverse)
library(ggplot2)

# 1. read RDS -------------------------------------------------
train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# 2.Examine the sample mean and sample variance of the dependent variable.----
PR2mean <- mean(train_data$Customer_care_calls)
PR2var  <- var(train_data$Customer_care_calls)
c(Sample_Mean = PR2mean, Sample_Variance = PR2var)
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
# table 1: coef
coef_PR1 <- as.data.frame(coef(summary(PR1)))
significance_PR1 <- data.frame(
  Variable = rownames(coef_PR1),
  Estimate = round(coef_PR1[, "Estimate"], 4),
  Z_value  = round(coef_PR1[, "z value"], 3),
  P_value  = round(coef_PR1[, "Pr(>|z|)"], 4),
  Significant = ifelse(coef_PR1[, "Pr(>|z|)"] < 0.05, "Yes", "No")
)
significance_PR1

# table 2: variable
drop1(PR1, test = "Chisq")

# PR2
PR2 <- glm(Customer_care_calls ~ Cost_of_the_Product + 
             Prior_purchases + 
             Weight_in_gms + 
             Discount_offered,
           data = train_data,
           family = poisson(link = "log"))
summary(PR2)

# 4.Interpreting the coefficient:Exp--->"Incidence Rate Ratio" (IRR). ----------
irr2 <- exp(cbind(IRR = coef(PR2), confint.default(PR2)))
round(irr2, 3)

# 5.Log Link Functions and the Interpretation of Multiplicative Effects
cost_100_PR2 <- (exp(coef(PR2)["Cost_of_the_Product"] * 100) - 1) * 100
paste0("Expected change in customer service call for every NT$100 increase in product cost：", 
       round(cost_100_PR2, 2), "%")

# 6. Check for over dispersion/under dispersion -------------------------
# 6-1. Test for the Dispersion of Residuals
dispersion2 <- sum(residuals(PR2, type = "pearson")^2) / PR2$df.residual
dispersion2  
PR2_q <- glm(formula(PR2), data = train_data, family = quasipoisson)
cbind(Poisson_SE = summary(PR2)$coefficients[, "Std. Error"],
      Quasi_SE   = summary(PR2_q)$coefficients[, "Std. Error"])
# ≈1: Suitable ; >1: Over dispersion; <1: Under dispersion

# 6-2. Null Deviance v.s Residual Deviance
dev_reduction_PR2 <- (PR2$null.deviance - PR2$deviance) / PR2$null.deviance * 100
c(Null_Deviance = PR2$null.deviance, 
  Residual_Deviance = PR2$deviance, 
  Deviance_Reduction_Pct = round(dev_reduction_PR2, 2))

# 7. test -----------------------------------------
test_data$Predict <- predict(PR2, newdata = test_data, type = "response")

# Test MSE
PR2mse  <- mean((test_data$Customer_care_calls - test_data$Predict)^2)
PR2rmse <- sqrt(PR2mse)
PR2mae  <- mean(abs(test_data$Customer_care_calls - test_data$Predict))

# Null Model
PR2_base_predict <- mean(train_data$Customer_care_calls)
PR2_base_mse     <- mean((test_data$Customer_care_calls - PR2_base_predict)^2)
PR2_base_rmse    <- sqrt(PR2_base_mse)

# Comparison Table of Evaluation Indicators
c(MSE_model = PR2mse, MSE_baseline = PR2_base_mse,
  RMSE_model = PR2rmse, RMSE_baseline = PR2_base_rmse, 
  MAE = PR2mae)

# Comparison of Poisson Deviance on the Test Set (Lower is Better)
pois_dev <- function(y, mu) {
  2 * sum(ifelse(y == 0, 0, y * log(y / mu)) - (y - mu))
}
c(Test_Deviance_Model = pois_dev(test_data$Customer_care_calls, test_data$Predict),
  Test_Deviance_Baseline = pois_dev(test_data$Customer_care_calls, rep(PR2_base_predict, nrow(test_data))))


# 8. Visualization: Actual vs. Predicted -----------------------------------

ggplot(test_data, aes(x = factor(Customer_care_calls),
                      y = Predict,
                      fill = factor(Customer_care_calls))) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 23,
               size = 3, fill = "white") +
  scale_fill_brewer(palette = "Set2", guide = "none") +
  labs(title = "Poisson Regression2: Compare Significant Independent Variables",
       subtitle = "Predicting the Number of Customer Care Calls",
       x = "Actual Number",
       y = "Predicted Number") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank())

ggsave("PR2.png", width = 8, height = 5, dpi = 300)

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
    title = "PR2 Actual vs Predicted",
    x = "Actual Customer Care Calls",
    y = "Predicted Customer Care Calls"
  ) +
  
  theme_minimal()
ggsave("PR2vs.png", width = 8, height = 5, dpi = 300)
