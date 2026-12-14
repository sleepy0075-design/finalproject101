---
title: "Final Project"
subtitle: "The Hidden Cost of Promotions: Supply Chain Risk Diagnosis via Linear, Logistic, and Poisson Regression"
author: "Group 4: Annie (阮垂玲), Claire (蔡孟君), Winnie (黃宛琪)"
format:
  revealjs:
    theme: simple  
    width: 1450
    height: 850
    margin: 0.04
    scrollable: true
    smaller: true
    slide-number: true
---



# 0. Introduction

## 0-1. The Project Topic and Why It Is Important

- **Topic**: **The Hidden Cost of Promotions** — How e-commerce discount strategies **are linked to** a chain reaction across logistics delays and customer service workloads.
- **Why It Matters**:
  - Heavy discounts boost sales, but unplanned promotions can **slow down warehouse operations and increase delivery delays**.
  - Delivery delays hurt customer satisfaction, while **different order types** also affect customer support workloads.
  - Diagnosing these end-to-end **associations** enables data-driven promotion targeting, proactive delay alerts, and optimal staffing.

## 0-2. Data and Methods

- **Dataset**: [Kaggle *E-Commerce Shipping Data*](https://www.kaggle.com/code/khaledsherif22/e-commerce-shipping-data/input) (`10,999` orders, `11` variables after removing `ID`), split into **70% Train (`7,699`)** and **30% Test (`3,300`)**.


::: {.cell}

```{.r .cell-code}
# Data Preprocessing & Train/Test Split (00_data_prep.R)
raw_data <- read.csv("Train.csv", stringsAsFactors = FALSE)
raw_data$ID <- NULL

# Standardize factors and set the reference level
raw_data$Warehouse_block <- factor(raw_data$Warehouse_block)
raw_data$Mode_of_Shipment <- factor(raw_data$Mode_of_Shipment)
raw_data$Gender <- factor(raw_data$Gender)
raw_data$Product_importance <- factor(raw_data$Product_importance, levels = c("low", "medium", "high"))
raw_data$Reached.on.Time_Y.N <- as.integer(raw_data$Reached.on.Time_Y.N)

# Reproducible 70% Train / 30% Test Split
set.seed(2026)
n <- nrow(raw_data)
train_idx <- sample(1:n, size = floor(0.7 * n)) 
train_data <- raw_data[train_idx, ]
test_data  <- raw_data[-train_idx, ]
```
:::


<br>

- **Data Preview (Variables, First 3 & Last 3 Rows of `train_data`)**:


::: {.cell}
::: {.cell-output .cell-output-stdout}

```
Variables (11): Warehouse_block, Mode_of_Shipment, Customer_care_calls, Customer_rating, Cost_of_the_Product, Prior_purchases, Product_importance, Gender, Discount_offered, Weight_in_gms, Reached.on.Time_Y.N 
```


:::

::: {.cell-output-display}


|      |Warehouse_block |Mode_of_Shipment | Customer_care_calls| Customer_rating| Cost_of_the_Product| Prior_purchases|Product_importance |Gender | Discount_offered| Weight_in_gms| Reached.on.Time_Y.N|
|:-----|:---------------|:----------------|-------------------:|---------------:|-------------------:|---------------:|:------------------|:------|----------------:|-------------:|-------------------:|
|3705  |A               |Flight           |                   5|               2|                 184|               4|low                |M      |                6|          4155|                   1|
|9185  |C               |Flight           |                   4|               3|                 219|               5|low                |F      |                8|          1702|                   1|
|2342  |F               |Flight           |                   3|               5|                 186|               2|low                |F      |               39|          2197|                   1|
|9729  |A               |Flight           |                   4|               2|                 257|               3|medium             |M      |                8|          5772|                   0|
|10208 |F               |Ship             |                   5|               1|                 259|               6|low                |F      |                2|          1876|                   0|
|6020  |F               |Road             |                   6|               5|                 282|               4|medium             |M      |                3|          1385|                   0|


:::
:::


<br>

- **Three-Stage Analytical Framework**:
  1.  **Linear Regression**: Predict `log(Discount_offered)` to uncover which product attributes receive heavy discounts.
  2.  **Logistic Regression**: Predict delivery delay risk (`Reached.on.Time_Y.N`: `1 = Delayed`) and optimize alert thresholds.
  3.  **Poisson Regression**: Predict `Customer_care_calls` to quantify downstream customer service costs.

# 1.Linear Regression

## 1-1. Question

Which product, customer, and order attributes determine the discount amount (`Discount_offered`)?

## 1-2. Log Transformation & Candidate Models

- Right-Skewed Target: `Discount_offered` is heavily right-skewed (median = 7%, mean = 13.13%, max = 65%), so we apply `log(Discount_offered)` to stabilize variance and interpret multiplicative effects.

- Candidate Models: - `LinR_all`: Full model with all predictors except `Discount_offered` and `ID` (omitted-variable check)

- `LinR1`: Baseline 5-variable product/customer model (`Weight_in_gms`, `Cost_of_the_Product`, `Prior_purchases`, `Customer_rating`, `Product_importance`)

- `LinR2`: Reduced 4-variable model after dropping insignificant `Customer_rating` ($p = 0.783$)

- `LinR_step`: Backward stepwise selection from `LinR_all` (retains `Customer_care_calls`, `Cost_of_the_Product`, `Prior_purchases`, `Product_importance`, `Weight_in_gms`, `Reached.on.Time_Y.N`)

**Candidate Linear & Stepwise Models:**


::: {.cell}

```{.r .cell-code}
LinR_all  <- lm(log(Discount_offered) ~ ., data = train_data)
LinR1     <- lm(log(Discount_offered) ~ Weight_in_gms + Cost_of_the_Product +
                  Prior_purchases + Customer_rating + Product_importance, data = train_data)
LinR2     <- update(LinR1, . ~ . - Customer_rating)
LinR_step <- step(LinR_all, direction = "backward", trace = FALSE)
```
:::


## 1-3. Model Selection & Multicollinearity Check

- Backward Selection Winner (`LinR_step`): Achieves the highest Adjusted $R^2$ (`0.2412`), lowest RSE (`0.9335`), and highest $F$-statistic (`350.5`, $p < 2.2 \times 10^{-16}$), outperforming the 5-variable baseline `LinR1` (`Adjusted R² = 0.1633`).

- Multicollinearity Check (VIF): All VIF values in the selected model range between `1.067` and `1.228` ($< 5$), confirming no multicollinearity.

Candidate Models Comparison (Adj. R², RSE & F-statistic):


::: {.cell}
::: {.cell-output-display}


|Model                             | Adj_R2|    RSE| F_stat|
|:---------------------------------|------:|------:|------:|
|0. 全部變數除應變數 (LinR_all)    | 0.2406| 0.9339|  163.6|
|1. 原 5 變數模型 (LinR1)          | 0.1633| 0.9803|  251.4|
|2. 剔除 Customer_rating (LinR2)   | 0.1634| 0.9802|  301.7|
|3. 全變數反向逐步篩選 (LinR_step) | 0.2412| 0.9335|  350.5|


:::
:::


<br>

Multicollinearity Check (VIF):


::: {.cell}
::: {.cell-output-display}


|Variable                 |   VIF|
|:------------------------|-----:|
|Customer_care_calls      | 1.227|
|Cost_of_the_Product      | 1.127|
|Prior_purchases          | 1.067|
|Product_importancemedium | 1.082|
|Product_importancehigh   | 1.090|
|Weight_in_gms            | 1.228|
|Reached.on.Time_Y.N1     | 1.114|


:::
:::


## 1-4. Interpretation of Log-Linear Coefficients (`LinR_step` & `LinR2`)

$$\log(\text{Discount_offered}) = \beta_0 + \beta_1 X_1 + \dots + \beta_p X_p + \varepsilon$$

- Weight & Product Cost (Negative): Lighter items ($\hat{\beta} = -0.000233$, $p < 2 \times 10^{-16}$) and lower-cost products ($\hat{\beta} = -0.002042$, $p < 0.001$) receive steeper discounts — promotions target lightweight, low-cost traffic drivers.

- Prior Purchases (Negative): Repeat buyers receive smaller discounts ($\hat{\beta} = -0.059055$, $p < 0.001$), showing discounts are concentrated on newer or low-frequency customers rather than loyal repeat buyers.

- Product Importance (Positive): High-importance products receive significantly larger discounts than low-importance items ($\hat{\beta} = +0.112084$, $p = 0.00497$; `medium`: $+0.038302$, $p = 0.0866$).

- Operational Controls (`LinR_step`): Delayed status (`Reached.on.Time_Y.N = 1`, $\hat{\beta} = +0.523814$, $p < 2 \times 10^{-16}$) correlates positively with steep discounts, while `Customer_care_calls` correlates negatively ($\hat{\beta} = -0.139768$).

Selected Model Coefficients & Multiplicative Effects:


::: {.cell}
::: {.cell-output-display}


|Variable                 | Estimate (β)| Std. Error| t value|p-value  |Mult. Effect (e^β - 1) |
|:------------------------|------------:|----------:|-------:|:--------|:----------------------|
|(Intercept)              |     3.708645|   0.076216|   48.66|< 2e-16  |+3979.85%              |
|Customer_care_calls      |    -0.139768|   0.010331|  -13.53|< 2e-16  |-13.04%                |
|Cost_of_the_Product      |    -0.002042|   0.000235|   -8.67|< 2e-16  |-0.20%                 |
|Prior_purchases          |    -0.059055|   0.007260|   -8.13|4.77e-16 |-5.73%                 |
|Product_importancemedium |     0.038302|   0.022351|    1.71|0.0866   |+3.90%                 |
|Product_importancehigh   |     0.112084|   0.039890|    2.81|0.00497  |+11.86%                |
|Weight_in_gms            |    -0.000233|   0.000007|  -32.19|< 2e-16  |-0.02%                 |
|Reached.on.Time_Y.N1     |     0.523814|   0.022874|   22.90|< 2e-16  |+68.85%                |


:::
:::


## 1-5. Regression Diagnostics (ISLR Ch. 3.3.3)

- Residuals vs. Fitted: The LOESS curve stays close to zero with mild curvature and diagonal banding caused by discrete integer values of `Discount_offered`.

- Outliers & High Leverage: Only `12` observations exceed $|r_i| > 3$ (studentized residuals) out of `7,699` training orders (`0.16%`), and `454` exceed $2(p+1)/n = 0.00104$ without distorting coefficient stability.

Diagnostic Plots (Residuals vs. Fitted & Leverage vs. Studentized Residuals):


::: {.cell layout-ncol="2"}
::: {.cell-output-display}
![](slides_files/figure-revealjs/unnamed-chunk-7-1.png){width=960}
:::

::: {.cell-output-display}
![](slides_files/figure-revealjs/unnamed-chunk-7-2.png){width=960}
:::
:::


# 2.Logistic Regression

## 2-1. Question

Which factors drive order delivery delays (`Reached.on.Time_Y.N`: `1 = Delayed`, `0 = On Time`) ?

## 2-2. Candidate Models & Multicollinearity Check

- **LogR1**: Full model (10 variables)

- **LogR2**: Reduced model (6 variables; dropped `Warehouse_block`, `Mode_of_Shipment`, `Customer_rating`, `Gender` with $p > 0.05$)

- **LogR3a**: `LogR2` + `Discount_offered:Weight_in_gms` ($p = 3.77 \times 10^{-12}$ \*\*\*)

- **LogR3b**: `LogR2` + `Discount_offered * Mode_of_Shipment` ($p > 0.52$, ns)

**Candidate Models Regression Comparison (`Estimate` & `p-value`)**:


::: {.cell}

```{.r .cell-code}
LogR1  <- glm(Reached.on.Time_Y.N ~ ., data = train_data, family = binomial)
LogR2  <- update(LogR1, . ~ . - Warehouse_block - Mode_of_Shipment - Customer_rating - Gender)
LogR3a <- update(LogR2, . ~ . + Discount_offered:Weight_in_gms)
LogR3b <- update(LogR2, . ~ . + Discount_offered * Mode_of_Shipment)
```
:::



::: {.cell}
::: {.cell-output-display}


|Variable                              |LogR1 (Full)             |LogR2 (Reduced)          |LogR3a (Disc × Wt)       |LogR3b (Disc × Mode)     |
|:-------------------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
|(Intercept)                           |1.3536 (p=<0.001 ***)    |1.4322 (p=<0.001 ***)    |0.6700 (p=0.005 **)      |1.3920 (p=<0.001 ***)    |
|Warehouse_blockB                      |0.1037 (p=0.250)         |—                        |—                        |—                        |
|Warehouse_blockC                      |0.0655 (p=0.467)         |—                        |—                        |—                        |
|Warehouse_blockD                      |0.0648 (p=0.467)         |—                        |—                        |—                        |
|Warehouse_blockF                      |0.0143 (p=0.855)         |—                        |—                        |—                        |
|Mode_of_ShipmentRoad                  |0.0019 (p=0.983)         |—                        |—                        |0.0759 (p=0.609)         |
|Mode_of_ShipmentShip                  |-0.0045 (p=0.950)        |—                        |—                        |0.0420 (p=0.725)         |
|Customer_care_calls                   |-0.1199 (p=<0.001 ***)   |-0.1202 (p=<0.001 ***)   |-0.1144 (p=<0.001 ***)   |-0.1206 (p=<0.001 ***)   |
|Customer_rating                       |0.0127 (p=0.491)         |—                        |—                        |—                        |
|Cost_of_the_Product                   |-0.0021 (p=<0.001 ***)   |-0.0020 (p=<0.001 ***)   |-0.0017 (p=0.005 **)     |-0.0020 (p=<0.001 ***)   |
|Prior_purchases                       |-0.0727 (p=<0.001 ***)   |-0.0728 (p=<0.001 ***)   |-0.0668 (p=<0.001 ***)   |-0.0728 (p=<0.001 ***)   |
|Product_importancemedium              |0.0174 (p=0.749)         |0.0183 (p=0.736)         |0.0139 (p=0.799)         |0.0183 (p=0.737)         |
|Product_importancehigh                |0.2453 (p=0.014 *)       |0.2469 (p=0.013 *)       |0.2188 (p=0.028 *)       |0.2480 (p=0.013 *)       |
|GenderM                               |0.0119 (p=0.818)         |—                        |—                        |—                        |
|Discount_offered                      |0.1112 (p=<0.001 ***)    |0.1112 (p=<0.001 ***)    |0.2105 (p=<0.001 ***)    |0.1181 (p=<0.001 ***)    |
|Weight_in_gms                         |-2.33e-04 (p=<0.001 ***) |-2.32e-04 (p=<0.001 ***) |-4.50e-05 (p=0.168)      |-2.33e-04 (p=<0.001 ***) |
|Discount_offered:Weight_in_gms        |—                        |—                        |-2.99e-05 (p=<0.001 ***) |—                        |
|Discount_offered:Mode_of_ShipmentRoad |—                        |—                        |—                        |-0.0116 (p=0.523)        |
|Discount_offered:Mode_of_ShipmentShip |—                        |—                        |—                        |-0.0073 (p=0.624)        |


:::
:::


<br>

**Multicollinearity Check (VIF)**: All $\text{GVIF}^{1/(2\cdot Df)}$ in baseline `LogR2` are **1.006 – 1.189** ($< 2.24$), confirming no multicollinearity.


::: {.cell}

```{.r .cell-code}
vif(LogR2)
```
:::



::: {.cell}
::: {.cell-output-display}


|Variable            |   GVIF| Df | GVIF^(1/(2*Df))|
|:-------------------|------:|:--:|---------------:|
|Customer_care_calls | 1.3172| 1  |          1.1477|
|Cost_of_the_Product | 1.2031| 1  |          1.0968|
|Prior_purchases     | 1.0975| 1  |          1.0476|
|Product_importance  | 1.0254| 2  |          1.0063|
|Discount_offered    | 1.0320| 1  |          1.0159|
|Weight_in_gms       | 1.4133| 1  |          1.1888|


:::
:::


## 2-3. Model Selection & Final Validation

- **Step 1 — Training Selection (**$n = 7,699$): **`LogR3a` wins** with the lowest **Train AIC (`8444.4`)** and **10-Fold CV Error (`36.19%`)** at threshold `0.5`.

- **Step 2 — Test Validation (**$n = 3,300$): Confirmed on unseen test data with the lowest **Test Error (`34.45%`)** at threshold `0.5`.

**Step 1: Training Set Selection Table (`Train AIC` & `10-Fold CV`)**


::: {.cell}

```{.r .cell-code}
set.seed(123)
cost_05 <- function(r, pi = 0) mean((pi >= 0.5) != r)
cost_04 <- function(r, pi = 0) mean((pi >= 0.4) != r)

deviance(model); df.residual(model); AIC(model)
cv_05 <- cv.glm(train_data, model, cost = cost_05, K = 10)$delta[1] cv_04 <- cv.glm(train_data, model, cost = cost_04, K = 10)$delta[1]
```
:::



::: {.cell}
::: {.cell-output-display}


|Model                                                       | Train_Deviance| Train_DF| Train_AIC|CV_Err_0.5 |CV_Err_0.4 |
|:-----------------------------------------------------------|--------------:|--------:|---------:|:----------|:----------|
|1. Full model (LogR1)                                       |         8476.6|     7683|    8508.6|36.82%     |38.90%     |
|2. Reduced model (LogR2)                                    |         8479.2|     7691|    8495.2|36.46%     |38.98%     |
|3a. Interaction model: discount x weight (LogR3a)           |         8426.4|     7690|    8444.4|36.12%     |39.73%     |
|3b. Interaction model: discount x mode of shipment (LogR3b) |         8478.7|     7687|    8502.7|36.75%     |39.11%     |


:::
:::


<br>

**Step 2: Independent Test Set Validation Table**


::: {.cell}

```{.r .cell-code}
probs   <- predict(model, newdata = test_data, type = "response")
auc_val <- as.numeric(auc(roc(actual, probs, quiet = TRUE)))

pred_05 <- ifelse(probs >= 0.5, 1, 0)
err_05  <- mean(pred_05 != actual)
sens_05 <- sum(pred_05 == 1 & actual == 1) / sum(actual == 1)

pred_04 <- ifelse(probs >= 0.4, 1, 0)
err_04  <- mean(pred_04 != actual)
sens_04 <- sum(pred_04 == 1 & actual == 1) / sum(actual == 1)
```
:::



::: {.cell}
::: {.cell-output-display}


|Model                                                       | Test_AUC|Test_Err_0.5 |Test_Err_0.4 |Test_Sensitivity_0.5 |Test_Sensitivity_0.4 |
|:-----------------------------------------------------------|--------:|:------------|:------------|:--------------------|:--------------------|
|1. Full model (LogR1)                                       |   0.7341|35.18%       |36.64%       |67.79%               |87.87%               |
|2. Reduced model (LogR2)                                    |   0.7336|34.88%       |36.70%       |67.69%               |87.87%               |
|3a. Interaction model: discount x weight (LogR3a)           |   0.7310|34.45%       |37.97%       |63.31%               |89.03%               |
|3b. Interaction model: discount x mode of shipment (LogR3b) |   0.7337|34.94%       |36.88%       |67.79%               |87.82%               |


:::
:::


## 2-4. Interpretation of Log-Odds (`LogR3a`)

$$\log\left(\frac{p(X)}{1 - p(X)}\right) = \beta_0 + \beta_1 X_1 + \dots + \beta_6 X_6 + \beta_{\text{int}}(\text{Discount} \times \text{Weight})$$

**Statistical Evidence (`LogR3a` Coefficients,** $z$-values, $p$-values & Odds Ratios):


::: {.cell}

```{.r .cell-code}
summary(LogR3a)$coefficients
exp(coef(LogR3a))
```
:::



::: {.cell}
::: {.cell-output-display}


|Variable                       | Estimate (β)| Std. Error| z value|      p-value| Odds Ratio (e^β)|
|:------------------------------|------------:|----------:|-------:|------------:|----------------:|
|(Intercept)                    |       0.6700|     0.2402|   2.789|     0.0053 *|           1.9542|
|Customer_care_calls            |      -0.1144|     0.0258|  -4.442| 8.92e-06 ***|           0.8919|
|Cost_of_the_Product            |      -0.0017|  5.982e-04|  -2.782|     0.0054 *|           0.9983|
|Prior_purchases                |      -0.0668|     0.0182|  -3.664| 2.48e-04 ***|           0.9353|
|Product_importancemedium       |       0.0139|     0.0545|   0.255|  0.7990 (ns)|           1.0140|
|Product_importancehigh         |       0.2188|     0.0996|   2.196|     0.0281 *|           1.2445|
|Discount_offered               |       0.2105|     0.0161|  13.075| 4.59e-39 ***|           1.2343|
|Weight_in_gms                  |   -4.501e-05|  3.264e-05|  -1.379|  0.1680 (ns)|           1.0000|
|Discount_offered:Weight_in_gms |   -2.988e-05|  4.302e-06|  -6.945| 3.77e-12 ***|           1.0000|


:::
:::


<br>

**Conditional Odds Ratios (Business Units):**


::: {.cell}

```{.r .cell-code}
b_disc <- coef(LogR3a)["Discount_offered"]
b_int  <- coef(LogR3a)["Discount_offered:Weight_in_gms"]

exp(b_disc + b_int * 1000)                           # +1% discount at 1kg (1,000g)
exp(b_disc + b_int * 5000)                           # +1% discount at 5kg (5,000g)
exp(coef(LogR3a)["Cost_of_the_Product"] * 100)       # +$100 product cost
```
:::



::: {.cell}
::: {.cell-output-display}


|Business Unit Scenario                     | Odds Ratio|Impact on Delay Odds           |
|:------------------------------------------|----------:|:------------------------------|
|Discount (+1%) at Lightweight 1kg (1,000g) |     1.1979|+19.8% (36.9x at 20% discount) |
|Discount (+1%) at Heavyweight 5kg (5,000g) |     1.0630|+6.3% (buffered by weight)     |
|Product Cost (+$100)                       |     0.8467|-15.3% (higher priority)       |


:::
:::


<br>

- **Interaction (`Discount × Weight`)**: Significantly negative interaction ($p = 3.77 \times 10^{-12}$), while `Weight_in_gms` alone becomes insignificant ($p = 0.1680$). **Lightweight + high-discount** orders drive delays.
- **Conditional Discount (+1%)**: Delay odds surge **+19.8%** for **1kg** items (**36.9x** at 20% discount) vs. only **+6.3%** for **5kg** items.
- **Other Factors**: High importance (**+24.5%**) and discount_offered (+**23.4%**) increases delay odds; customer care calls ($\text{OR} = 0.8919$), repeat purchases ($\text{OR} = 0.9353$), and higher product cost ($\text{OR} = 0.8467$ per +\$100) reduce delay risk.

## 2-5. Interaction Visualization (`LogR3a`)

- **Divergence \> 5% Discount**: 95% confidence intervals separate completely once discount exceeds **5%**.
- **Risk Surge**: **1kg items** cross the `0.5` threshold at **2%–3% discount** and exceed **95% delay probability** at 20% discount; **5kg items** buffer the promotional surge.


::: {.cell}

```{.r .cell-code}
pred_link <- predict(LogR3a, newdata = grid_interaction, type = "link", se.fit = TRUE)
grid_interaction$Pred_Prob <- plogis(pred_link$fit)
grid_interaction$CI_Lower  <- plogis(pred_link$fit - 1.96 * pred_link$se.fit)
grid_interaction$CI_Upper  <- plogis(pred_link$fit + 1.96 * pred_link$se.fit)

ggplot(grid_interaction, aes(x = Discount_offered, y = Pred_Prob, color = Weight_Label, fill = Weight_Label)) +
  geom_ribbon(aes(ymin = CI_Lower, ymax = CI_Upper), alpha = 0.15) +
  geom_line() +
  geom_hline(yintercept = c(0.4, 0.5), linetype = "dotted")
```
:::



::: {.cell layout-align="center"}
::: {.cell-output-display}
![](slides_files/figure-revealjs/unnamed-chunk-21-1.png){fig-align='center' width=960}
:::
:::


## 2-6. Confusion Matrix, Threshold Optimization & ROC Curve


::: {.cell}

```{.r .cell-code}
prob_test <- predict(LogR3a, newdata = test_data, type = "response")
table(Predicted = ifelse(prob_test >= 0.5, 1, 0), Actual = actual)
table(Predicted = ifelse(prob_test >= 0.4, 1, 0), Actual = actual)
```
:::


::::: columns
::: {.column width="50%"}
**Standard Threshold = 0.5**


::: {.cell}
::: {.cell-output-display}


|                 | True: OnTime(0)| True: Delayed(1)| Total|
|:----------------|---------------:|----------------:|-----:|
|Pred: OnTime(0)  |             905|              729|  1634|
|Pred: Delayed(1) |             408|             1258|  1666|
|Total            |            1313|             1987|  3300|


:::
:::

:::

::: {.column width="50%"}
**Business Alert Threshold = 0.4**


::: {.cell}
::: {.cell-output-display}


|                 | True: OnTime(0)| True: Delayed(1)| Total|
|:----------------|---------------:|----------------:|-----:|
|Pred: OnTime(0)  |             278|              218|   496|
|Pred: Delayed(1) |            1035|             1769|  2804|
|Total            |            1313|             1987|  3300|


:::
:::

:::
:::::

<br>


::: {.cell}
::: {.cell-output-display}


|Metric                              | Threshold = 0.5| Threshold = 0.4|
|:-----------------------------------|---------------:|---------------:|
|Overall Error (vs 39.79% Benchmark) |          34.45%|          37.97%|
|Sensitivity / TPR (Delayed Caught)  |          63.31%|          89.03%|
|Specificity / TNR (On-Time Caught)  |          68.93%|          21.17%|
|False Positive Rate (Type 1)        |          31.07%|          78.83%|
|False Negative Rate (Type 2)        |          36.69%|          10.97%|


:::
:::


<br>

- **Threshold (`0.5`** $\rightarrow$ `0.4`): Boosts **Sensitivity from 63.31% to 89.03%** (**+511** delayed orders caught; FNR drops to `10.97%`) while keeping Test Error (`37.97%`) below the `39.79%` benchmark.
- **ROC Comparison**: Overlapping curves (`AUC = 0.731–0.734`) show variable reduction and interaction terms in logR3a achieve **parsimony** and **more accurate probability estimates** (supported by a **52.8 drop in Train Deviance** and **50.8 drop in AIC**) without losing ranking power.
- **Discount Impact**: Removing `Discount_offered` drops AUC to **`0.697`**; with discount, the curve jumps vertically to $\text{TPR} \approx 0.42$ at $\text{FPR} \approx 0$ (catching \>40% of delays with near-zero false alarms).


::: {.cell}

```{.r .cell-code}
# Left: Error rates across thresholds (0.05 ~ 0.95)
ggplot(df_thresh, aes(x = Threshold, y = ErrorRate, color = Type)) +
  geom_line() +
  geom_vline(xintercept = c(0.4, 0.5), linetype = "dotted")

# Right: Multi-model ROC comparison (including model without discount)
glm_no_disc <- update(LogR2, . ~ . - Discount_offered)
ggroc(list(LogR3a = roc_logR3a, LogR1 = roc_logR1, LogR2 = roc_logR2, No_Disc = roc_no_disc), legacy.axes = TRUE) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed")
```
:::



::: {.cell layout-ncol="2"}
::: {.cell-output-display}
![](slides_files/figure-revealjs/unnamed-chunk-27-1.png){width=960}
:::

::: {.cell-output-display}
![](slides_files/figure-revealjs/unnamed-chunk-27-2.png){width=960}
:::
:::


# 3.Poisson Regression

## 3-1.Question

What variables increase the number of Customer care calls?

(`Customer_care_calls` Predicting)

## 3-2.Assumption

**Core Theoretical Assumption：**$\text{Var}(Y) = E(Y) = \lambda$

**Data Check：**


::: {.cell}

```{.r .cell-code}
tbl <- with(env3, data.frame(
  Dataset  = c("Train", "Test", "Full"),
  Mean     = c(mean(train_data[[y_name]]), mean(test_data[[y_name]]), mean(full_data[[y_name]])),
  Variance = c(var(train_data[[y_name]]),  var(test_data[[y_name]]),  var(full_data[[y_name]]))
))
knitr::kable(tbl, digits = 3, align = c("l", "r", "r"))
```

::: {.cell-output-display}


|Dataset |  Mean| Variance|
|:-------|-----:|--------:|
|Train   | 4.056|    1.302|
|Test    | 4.052|    1.306|
|Full    | 4.054|    1.303|


:::
:::


- Sample Mean: ≈4.05 calls

- Sample Variance: ≈1.30 calls


::: {.cell}

```{.r .cell-code}
# Pearson dispersion statistic
with(env3, {pearson_dispersion <- sum(
  residuals(PR1, type = "pearson")^2
) / df.residual(PR1)

pearson_dispersion})
```

::: {.cell-output .cell-output-stdout}

```
[1] 0.2518931
```


:::
:::


- \~=1： Approximates the variance assumption of a Poisson distribution.
- \<1：Potential under dispersion.
- \>1：Potential over dispersion.

### 3-2-1.Under dispersion (Variance \< Mean)

**Standard Poisson：**

Variance = Mean → In this case, **Overestimate** the SEs

Overestimated SEs make it harder to achieve statistical significance (smaller z, larger p)

→ the results are considered more conservative.

Thus, we run **Quasi-Poisson：**

To **adjust the standard errors** using the estimated dispersion parameter. This provides a supplementary check of statistical inference.


::: {.cell}

```{.r .cell-code}
PR1_q <- glm(formula(PR1), data = train_data, family = quasipoisson)
drop1(PR1,   test = "Chisq")   # Standard Poisson: likelihood-ratio test
drop1(PR1_q, test = "F")       # Quasi-Poisson: F test
```
:::



::: {.cell}
::: {.cell-output-display}


|Variable            | Df | Standard Poisson (LRT)| Quasi-Poisson (F test)|
|:-------------------|:--:|----------------------:|----------------------:|
|Cost_of_the_Product | 1  |            < 1e-16 ***|            < 1e-16 ***|
|Prior_purchases     | 1  |           2.75e-05 ***|           1.15e-16 ***|
|Weight_in_gms       | 1  |            < 1e-16 ***|            < 1e-16 ***|
|Discount_offered    | 1  |           6.44e-13 ***|            < 1e-16 ***|
|Product_importance  | 2  |              0.6348 ns|              0.1680 ns|
|Mode_of_Shipment    | 2  |              0.4177 ns|               0.0326 *|
|Customer_rating     | 1  |              0.6981 ns|              0.4422 ns|
|Delayed             | 1  |               0.0142 *|           1.22e-06 ***|


:::
:::


**Result**: the significance of every variable is the same in both tests, except `Mode_of_Shipment` (Standard Poisson $p = 0.42$, ns; Quasi-Poisson $p = 0.03$, \*).

## 3-3.Model

![](PR_model.png){fig-align="center" fig-alt="Poisson model diagram"}

- **PR1：**all candidate variables

- **PR2：**variables kept after significance screening of PR1

- **PR3：**PR1 + interaction (Cost_of_the_Product \* Product_importance)

*Candidate Variables(X)：Cost_of_the_Product, Prior_purchases, Weight_in_gms, Discount_offered, Product_importance, Mode_of_Shipment, Customer_rating, Reached.on.Time_Y.N (coded as Delayed)*

*Selection Steps：*

- *Fit a GLM (family=poisson) model using MLE method.*

- *Examine the z-statistic and p-value for each variable, and retain features that is significant.(alpha = 0.05)*

- *PR2 was constructed based on the significance screening of the standard Poisson model. Quasi-Poisson results were used as supplementary inference checks.*

## 3-4.Interpretation of the Log Link

**Formula：** $$\log(\lambda(X)) = \beta_0 + \beta_1 X_1 + \dots + \beta_p X_p$$

**Multiplicative Effect：**A 1-unit increase in X multiplies expected calls by exp(Beta)

**IRR：**Interpreting the percentage change in calls per \$100 increase in product cost.


::: {.cell}

```{.r .cell-code}
exp(cbind(IRR = coef(model), confint.default(model)))   # IRR with 95% CI
(exp(coef(model)["Cost_of_the_Product"] * 100) - 1) * 100
```
:::


**Expected Change in Calls per +\$100 in Product Cost**:


::: {.cell}
::: {.cell-output-display}


|Model                   | Change in Expected Calls|
|:-----------------------|------------------------:|
|PR1                     |                  +14.81%|
|PR2                     |                  +14.82%|
|PR3 (low importance)    |                  +16.94%|
|PR3 (medium importance) |                  +13.83%|
|PR3 (high importance)   |                   +7.48%|


:::
:::


Cost is per +\$100 and weight is per +1,000 g; other variables are per 1 unit (or vs the reference level). `—` = not in model, or not interpretable alone because of the interaction.


::: {.cell}
::: {.cell-output-display}


|Variable                        |           PR1 (Full)|    PR2 (Significant)|    PR3 (Interaction)|
|:-------------------------------|--------------------:|--------------------:|--------------------:|
|Cost_of_the_Product (per +$100) | 1.148 [1.121, 1.176]| 1.148 [1.121, 1.176]|                    —|
|Prior_purchases                 | 1.016 [1.009, 1.024]| 1.016 [1.009, 1.024]| 1.016 [1.009, 1.024]|
|Weight_in_gms (per +1,000 g)    | 0.951 [0.944, 0.958]| 0.951 [0.943, 0.958]| 0.952 [0.944, 0.959]|
|Discount_offered                | 0.997 [0.996, 0.998]| 0.997 [0.996, 0.998]| 0.997 [0.996, 0.998]|
|Product_importancemedium        | 0.995 [0.972, 1.019]|                    —|                    —|
|Product_importancehigh          | 0.980 [0.939, 1.022]|                    —|                    —|
|Mode_of_ShipmentRoad            | 0.991 [0.954, 1.030]|                    —| 0.992 [0.954, 1.031]|
|Mode_of_ShipmentShip            | 0.981 [0.951, 1.011]|                    —| 0.981 [0.951, 1.011]|
|Customer_rating                 | 1.002 [0.994, 1.009]|                    —| 1.001 [0.994, 1.009]|
|DelayedDelayed                  | 0.970 [0.946, 0.994]| 0.969 [0.946, 0.994]| 0.970 [0.946, 0.994]|


:::
:::


## 3-5.Model Fit

Compare

- the Reduction Deviance

- the Mean Squared Error (MSE)

- **AIC：**The trade-off between model fit and complexity for training data.

- **RMSE, MSE, MAE：**Prediction errors on test data.

- **Deviance Reduction：**The degree of improvement in model fit during training.

Test-set metrics of PR1–PR3 are shown below (Null = training mean).

- `PR2` has the **lowest AIC** (26,932.47) of the three Poisson models, and its **test RMSE** (1.0094) **is below** the null model's (1.1429).


::: {.cell}

```{.r .cell-code}
pred <- predict(model, newdata = test_data, type = "response")
rmse <- sqrt(mean((actual - pred)^2))
dev_reduction <- (model$null.deviance - model$deviance) / model$null.deviance * 100
```
:::



::: {.cell}
::: {.cell-output-display}


|Model             |      AIC| Deviance Reduction (%)| Test MSE| Test RMSE| Test MAE|
|:-----------------|--------:|----------------------:|--------:|---------:|--------:|
|PR1               | 26939.68|                  20.43|   1.0201|    1.0100|   0.8184|
|PR2               | 26932.47|                  20.32|   1.0188|    1.0094|   0.8185|
|PR3               | 26939.93|                  20.59|   1.0194|    1.0097|   0.8180|
|Null (train mean) |        —|                      —|   1.3061|    1.1429|   0.8855|


:::
:::


## 3-6. Predicted vs Actual (`PR2`)

::::: columns
::: {.column width="50%"}
![](PR2_delay.png)

- **X-axis：**the actual number of calls in the test set

- **Ｙ-axis：**the predicted number.

- **The thick line in box：**the median.

- **The white diamond：**the mean.
:::

::: {.column width="50%"}
![](PR2vs_delay.png)

- **The black dashed line：**y=x, indicating that the predictions are exactly equal to the actual values.

- **The blue line：**the performance of PR2.

- **The dots** correspond to the actual values.
:::
:::::

# 4.Result



## 4-1. Effect Sizes on a Common Scale

Core variables only.

Multiplicative effect with Wald 95% CI:

- Linear (LinR_step) = ratio of expected discount.

- Logistic (LogR3a) = odds ratio of delay.

- Poisson (PR2) = rate ratio of calls.


::: {.cell}
::: {.cell-output-display}


|Variable            |Unit                 |Linear: discount ratio |Logistic: odds ratio |Poisson: rate ratio  |
|:-------------------|:--------------------|:----------------------|:--------------------|:--------------------|
|Discount_offered    |per +1 discount unit |outcome                |1.234 [1.196, 1.274] |0.997 [0.996, 0.998] |
|Weight_in_gms       |per +1,000 g         |0.792 [0.781, 0.804]   |0.956 [0.897, 1.019] |0.951 [0.943, 0.958] |
|Cost_of_the_Product |per +$100            |0.815 [0.779, 0.854]   |0.847 [0.753, 0.952] |1.148 [1.121, 1.176] |
|Customer_care_calls |per +1 call          |0.870 [0.852, 0.887]   |0.892 [0.848, 0.938] |outcome              |
|DelayedDelayed      |delayed vs on-time   |1.688 [1.614, 1.766]   |outcome              |0.969 [0.946, 0.994] |


:::
:::


*Note: All reported estimates are based on the selected final models.*

*Exponentiated coefficients represent multiplicative associations on their respective model scales. Variables are identified as predictors or outcomes depending on their roles in each model. For Logistic Regression, conditional odds ratios are reported when interaction terms are present.*

## 4-2. What the Three Models Do and Do Not Connect

- `Discount_offered`: outcome in Stage 1, predictor in Stages 2 and 3.

- `Customer_care_calls`: predictor in Stage 2, outcome in Stage 3.

- `Reached.on.Time_Y.N`: outcome in Stage 2; predictor (coded as `Delayed`) in Stage 3 models `PR1`–`PR3`.

- `Delayed` in `PR1`–`PR3` is each order's observed delivery status, not the predicted delay probability from Stage 2.

**Data Limitations (Temporal & Causal Scope):**

- **Lack of Event Timestamps:** The dataset records post-order summary counts without timestamps, making it **impossible to distinguish** whether `Customer_care_calls` occurred *before* delivery (pre-shipment inquiries) or *after* a delay (post-delay complaints)—which explains why calls and delays exhibit a counterintuitive negative association across both Stage 2 (`OR = 0.8919`) and Stage 3 (`IRR = 0.969`).

- **Association vs. Causality:** Because this is **cross-sectional order data** rather than longitudinal event logs, the relationships identified across Stages 1–3 reflect **statistical associations** rather than strict temporal causality.

**Data Limitations (Temporal & Causal Scope):**

- **Lack of Event Timestamps:** The dataset records post-order summary counts without timestamps, making it **impossible to distinguish** whether `Customer_care_calls` occurred *before* delivery (pre-shipment inquiries) or *after* a delay (post-delay complaints).

- **Association vs. Causality:** Because this is **cross-sectional order data** rather than longitudinal event logs, the relationships identified across Stages 1–3 reflect **statistical associations** rather than strict temporal causality.

# 5. Conclusion

## 5-1. Key Findings: The Domino Effect of Promotions

Our three-stage analysis reveals how promotions **are linked to** a chain reaction across the supply chain:

- **Stage 1 — Where Discounts Go (`LinR_step`, Adj.** $R^2 = 0.2412$)
  - **Target Profile**: Lighter items, lower-cost products, and newer buyers receive steeper discounts.

  - **Key Associations**: High-importance products (`+11.9%`) and delayed orders (`+68.8%`) **show strong positive associations** with heavy discounting.
- **Stage 2 — Warehouse Bottlenecks (`LogR3a`, AUC** $= 0.731$)
  - **The Bottleneck**: **Lightweight + High-Discount** orders **carry severe delay risk** (`+19.8%` delay odds per `+1%` discount at **1kg** vs. only `+6.3%` at **5kg**).

  - **Potential Cause**: Shipping mode (`Flight`, `Road`, `Ship`) has no significant impact, **suggesting that** delays happen during **warehouse picking & packing**, not transit.
- **Stage 3 — Customer Service Pressure (`PR2`, Test RMSE** $= 1.0094$)
  - **Call Drivers**: High-priced items (**+14.82%** calls per `+$100`) and repeat buyers (**+1.6%** per prior purchase) are associated with more calls.

  - **Surprising Insight**: Delayed orders show slightly *fewer* calls (**−3.1%**) — proactive **pre-shipment inquiries** may help prevent delays, since the dataset lacks timestamps to isolate post-delay complaints.

## 5-2. Actionable Recommendations

| Department | Action Plan | Expected Impact (Model-Based) |
|:-----------------------|:-----------------------|:-----------------------|
| **Marketing & Pricing** | **Cap auto-discounts at 5%** for lightweight items ($\le$ 1kg); focus deep discounts on **new customer acquisition**. | **Mitigates high-risk orders** (`+19.8%` delay odds per `+1%` discount at 1kg) while preserving full-price revenue from repeat buyers. |
| **Warehouse Operations** | Deploy **`LogR3a` at checkout** with a **0.4 risk threshold** to route flagged orders into a **Priority Packing Lane**. | Based on **89.03% test sensitivity**, flags most high-risk orders early without paying extra for faster shipping modes. |
| **Customer Support** | Trigger **proactive SMS/email tracking** for high-cost & repeat-buyer orders; align staffing with high-value order volume. | **Aims to ease inquiry spikes** associated with high-cost items (`+14.82%` per `+$100`) and optimize agent scheduling. |
| **Data Infrastructure** | Log **event-level timestamps** (packing, carrier handoff, and support calls) alongside **call reason tags**. | Separates pre-shipment inquiries from post-delay complaints, enabling **true causal tracking** for future interventions. |

