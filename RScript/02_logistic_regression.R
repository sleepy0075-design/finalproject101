library(pROC) # 繪製 ROC 與計算 AUC 用
train_data <- readRDS("data/train_data.rds")
test_data  <- readRDS("data/test_data.rds")

# 建立羅吉斯回歸模型
glm_log <- glm(Reached.on.Time_Y.N ~ Discount_offered + Weight_in_gms + 
                 Customer_care_calls + Cost_of_the_Product + Mode_of_Shipment + 
                 Product_importance + Warehouse_block + Gender, 
               data = train_data, family = binomial)
summary(glm_log)

# 計算勝算比 (Odds Ratio)
exp(coef(glm_log))

# 測試集預測與混淆矩陣 (閾值 0.5 vs 0.4)
prob_test <- predict(glm_log, newdata = test_data, type = "response")
table(Predicted = ifelse(prob_test > 0.5, 1, 0), Actual = test_data$Reached.on.Time_Y.N)
table(Predicted = ifelse(prob_test > 0.4, 1, 0), Actual = test_data$Reached.on.Time_Y.N)
