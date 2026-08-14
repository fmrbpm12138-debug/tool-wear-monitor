# PHM2010 真实数据来源

- 数据集：2010 PHM Society Conference Data Challenge，CNC 铣削刀具磨损任务。
- 原始结构：6 把刀具，每把 315 次切削；三轴切削力、三轴振动和 AE-RMS，采样率 50 kHz。
- 训练刀具：`c1`、`c4`、`c6`，具有逐刀次磨损测量。
- 当前文件：`train_features.csv`，共 945 行，是从原始高频传感器数据按每次切削提取的 12 个统计特征和最大磨损标签。
- 处理后数据镜像：https://github.com/TemilolaG/phm2010-tool-wear-monitoring
- 任务索引：https://ieee-dataport.org/documents/2010-phm-society-conference-data-challenge

当前系统不会把 `cut` 序号作为模型输入。模型仅使用力和振动特征，并采用留一刀具交叉验证，降低同一刀具时间序列随机拆分造成的数据泄漏。
