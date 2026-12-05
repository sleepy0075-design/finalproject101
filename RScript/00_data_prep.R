# 00_data_prep.R
# 1. 讀取原始資料 
raw_data <- read.csv("data/Train.csv", stringsAsFactors = FALSE) 
library(skimr)
skim(raw_data)

# 2. 移除 ID 欄位 
raw_data$ID <- NULL

# 3. 統一設定類別變數 (Factor) 與基準組，避免三人電腦跑出不同的 Dummy 基準
raw_data$Warehouse_block <- factor(raw_data$Warehouse_block)
raw_data$Mode_of_Shipment <- factor(raw_data$Mode_of_Shipment)
raw_data$Gender <- factor(raw_data$Gender)
# Product_importance 有順序性，明確設定 low 為基準組 (Reference Level)
raw_data$Product_importance <- factor(raw_data$Product_importance, 
                                      levels = c("low", "medium", "high"))

# 確認目標變數格式 (1 = 未準時/延遲, 0 = 準時)
raw_data$Reached.on.Time_Y.N <- as.integer(raw_data$Reached.on.Time_Y.N)

# 4. 鎖定隨機種子並執行 70% 訓練集 / 30% 測試集切分 (ISLR Ch2.2)
set.seed(2026) # 全組統一使用同一組種子碼
n <- nrow(raw_data)
train_idx <- sample(1:n, size = floor(0.7 * n)) # floor()：無條件捨去小數點取整數

train_data <- raw_data[train_idx, ]
test_data  <- raw_data[-train_idx, ]

# 5. 輸出切分好的資料檔，傳給另外兩位組員
saveRDS(train_data, "data/train_data.rds")
saveRDS(test_data,  "data/test_data.rds")

cat("資料切分完成！訓練集筆數：", nrow(train_data), "，測試集筆數：", nrow(test_data), "\n")
