# PR3：Poisson Regression with Interaction Term (Cost * Product_importance)

library(tidyverse)
library(ggplot2)

# 1. read RDS -------------------------------------------------
train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# 2. Examine the sample mean and sample variance of the dependent variable. ----
PR3mean <- mean(train_data$Customer_care_calls)
PR3var  <- var(train_data$Customer_care_calls)
c(Sample_Mean = PR3mean, Sample_Variance = PR3var)
# Variance < Mean，Under dispersion

# 3. Build Poisson regression by train_data -------------------------
PR3 <- glm(Customer_care_calls ~ Cost_of_the_Product * Product_importance + 
             Prior_purchases + 
             Weight_in_gms + 
             Discount_offered + 
             Mode_of_Shipment,
           data = train_data,
           family = poisson(link = "log"))
summary(PR3)

# 4. Interpreting the coefficient: Exp ---> "Incidence Rate Ratio" (IRR). ----------
irr3 <- exp(cbind(IRR = coef(PR3), confint.default(PR3)))
round(irr3, 3)

# 5. Log Link Functions and the Interpretation of Multiplicative Effects
# Baseline group (Reference level of Product_importance) effect per NT$100 increase
cost_100_PR3 <- (exp(coef(PR3)["Cost_of_the_Product"] * 100) - 1) * 100
paste0("Expected change in customer service call for every NT$100 increase in product cost (Baseline Importance)：", 
       round(cost_100_PR3, 2), "%")

# Interaction effects：Assume the model is:
#log(lambda)= beta_0 + beta_1*Cost + beta_2*Importance + beta_3*(Cost times*Importance)

levels(train_data$Product_importance)
coef(PR3)
b <- coef(PR3)
effect_low <- (exp(100 * b["Cost_of_the_Product"]) - 1) * 100
effect_high <- (exp(100 * ( b["Cost_of_the_Product"] + b["Cost_of_the_Product:Product_importancehigh"])) - 1) * 100


# 6. Check for over dispersion/under dispersion -------------------------
# 6-1. Test for the Dispersion of Residuals
dispersion3 <- sum(residuals(PR3, type = "pearson")^2) / PR3$df.residual
dispersion3   
PR3_q <- glm(formula(PR3), data = train_data, family = quasipoisson)
cbind(Poisson_SE = summary(PR3)$coefficients[, "Std. Error"],
      Quasi_SE   = summary(PR3_q)$coefficients[, "Std. Error"])
# ≈1: Suitable ; >1: Over dispersion; <1: Under dispersion

# 6-2. Null Deviance v.s Residual Deviance
dev_reduction_PR3 <- (PR3$null.deviance - PR3$deviance) / PR3$null.deviance * 100
c(Null_Deviance = PR3$null.deviance, 
  Residual_Deviance = PR3$deviance, 
  Deviance_Reduction_Pct = round(dev_reduction_PR3, 2))

# 7. test -----------------------------------------
test_data$Predict <- predict(PR3, newdata = test_data, type = "response")

# Test MSE
PR3mse  <- mean((test_data$Customer_care_calls - test_data$Predict)^2)
PR3rmse <- sqrt(PR3mse)
PR3mae  <- mean(abs(test_data$Customer_care_calls - test_data$Predict))

# Null Model
PR3_base_predict <- mean(train_data$Customer_care_calls)
PR3_base_mse     <- mean((test_data$Customer_care_calls - PR3_base_predict)^2)
PR3_base_rmse    <- sqrt(PR3_base_mse)

# Comparison Table of Evaluation Indicators
c(MSE_model = PR3mse, MSE_baseline = PR3_base_mse,
  RMSE_model = PR3rmse, RMSE_baseline = PR3_base_rmse, 
  MAE = PR3mae)

# Comparison of Poisson Deviance on the Test Set (Lower is Better)
pois_dev <- function(y, mu) {
  2 * sum(ifelse(y == 0, 0, y * log(y / mu)) - (y - mu))
}
c(Test_Deviance_Model = pois_dev(test_data$Customer_care_calls, test_data$Predict),
  Test_Deviance_Baseline = pois_dev(test_data$Customer_care_calls, rep(PR3_base_predict, nrow(test_data))))


# 8. Visualization: Actual vs. Predicted -----------------------------------

ggplot(test_data, aes(x = factor(Customer_care_calls),
                      y = Predict,
                      fill = factor(Customer_care_calls))) +
  geom_boxplot(alpha = 0.7, outlier.shape = NA, width = 0.6) +
  stat_summary(fun = mean, geom = "point", shape = 23,
               size = 3, fill = "white") +
  scale_fill_brewer(palette = "Set2", guide = "none") +
  labs(title = "Poisson Regression 3: Model with Interaction Term",
       subtitle = "Predicting the Number of Customer Care Calls (Cost * Product Importance)",
       x = "Actual Number",
       y = "Predicted Number") +
  theme_minimal(base_size = 14) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        panel.grid.major.x = element_blank())

ggsave("PR3.png", width = 8, height = 5, dpi = 300)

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
    title = "PR3 Actual vs Predicted",
    x = "Actual Customer Care Calls",
    y = "Predicted Customer Care Calls"
  ) +
  
  theme_minimal()
ggsave("PR3vs.png", width = 8, height = 5, dpi = 300)