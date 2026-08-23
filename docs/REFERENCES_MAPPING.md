# 项目各环节 → 方法 → 参考文献 映射

> 用途：把本项目每一个环节用到的方法，与对应的经典文献/资料一一对应，供汇报引用与论文写作使用。
> 原则：① 只引用真实可查的文献（标注 [待核实] 的字段请引用前在数据库复核）；② 已实现环节给出"方法出处"，未实现环节给出"研究参考方向"；③ 本表与《TASK_COMPLIANCE.md》配套使用。
> 整理日期：2026-08-20（M5 部分待最终补全）

---

## 一、数据与数据来源

| 环节 | 用到的内容 | 参考文献/资料 |
|---|---|---|
| PHM2010 数据集 | CNC 铣削刀具磨损挑战赛数据（c1/c4/c6 训练刀，315 切/把） | 2010 PHM Society Conference Data Challenge（https://ieee-dataport.org/documents/2010-phm-society-conference-data-challenge ） |
| 12 维特征表 | 第三方镜像预计算特征 | TemilolaG/phm2010-tool-wear-monitoring（GitHub 镜像，本项目 `data/phm2010/SOURCE.md` 已注明） |
| 磨损标签 | max_wear（后刀面磨损 VB 类指标） | 同上（PHM2010 挑战赛官方磨损测量） |

## 二、M1 数据接入与预处理

| 方法 | 出处 |
|---|---|
| Butterworth 低通滤波（4 阶） | Butterworth, S. (1930). On the theory of filter amplifiers. *Experimental Wireless & the Wireless Engineer*, 7, 536–541. |
| Z-score 标准化 | 标准统计方法；实现见 scikit-learn 文档（Pedregosa et al., 2011） |
| 时间窗口切片 + 字段/类型/异常校验 | 数据校验属工程实践；TCM 数据预处理综述：王民等 (2025) 复杂工况条件下刀具磨损状态监测与剩余寿命预测研究进展[J]. 机械工程学报, 61(19)（任务书参考文献 [2]） |

## 三、M2 特征提取（27 维主口径 + 12 维兼容）

| 方法 | 出处 |
|---|---|
| 时域统计量（均值/标准差/RMS/峰值/峰峰值/偏度/峭度） | 刀具磨损特征提取常用统计特征，见：Zhou & Xue (2018)（Sensors，见 M3 节）；以及 TCM 特征综述 |
| 频域特征（FFT 主频、谱能量） | 基于快速傅里叶变换（Cooley & Tukey, 1965, *Math. Comput.*）；TCM 频域特征应用见 Sensors 2022 三阶段 Wiener 论文（见 M4 节） |
| 12 维 PHM2010 同款特征（兼容口径） | 镜像特征定义（同第一节）；**口径统一后 27 维为主、12 维仅作历史兼容** |

## 四、M3 特征融合（当前：特征级拼接；方向：数据级/决策级/注意力）

### 方法经典文献
| 文献 | 核心思想 | 与本项目 |
|---|---|---|
| Dempster, A. P. (1967). Upper and Lower Probabilities Induced by a Multivalued Mapping. *Annals of Mathematical Statistics*, 38(2), 325–339. | D-S 组合规则，多源证据合成数学基础 | M3 决策级/证据级融合源头 |
| Shafer, G. (1976). *A Mathematical Theory of Evidence*. Princeton University Press. | 基本概率分配/信度/似然与证据合成公理 | 证据融合标准方法学 |
| Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS 30. | 自注意力/多头注意力，自动学习信息权重 | M3"注意力特征融合"直接理论依据 |
| Khaleghi, B., et al. (2013). Multisensor Data Fusion: A Review of the State-of-the-Art. *Information Fusion*, 14(1), 28–44. | 数据级/特征级/决策级融合层次分类框架 | M3 融合层次定位依据 |
| Baltrusaitis, T., et al. (2019). Multimodal Machine Learning: A Survey and Taxonomy. *IEEE TPAMI*, 41(2), 423–443. | 多模态融合早期/中期/晚期划分 | 融合策略分类参考 |

### 刀具磨损融合应用文献
| 文献 | 核心思想 | 与本项目 |
|---|---|---|
| Zhou, Y., & Xue, W. (2018). A Multisensor Fusion Method for Tool Condition Monitoring in Milling. *Sensors*, 18(11), 3866. | 多传感器信号直接送 CNN 端到端数据级融合 | 数据级融合基线对比 |
| Chan, Y.-W., et al. (2022). Tool Wear Prediction Using Convolutional Bidirectional LSTM Networks. *J. Supercomputing*, 78(1), 688–710. | CNN+BiLSTM 特征级融合预测磨损 | 特征级融合架构参考 |
| Cheng, J., Bao, S., Zhang, C., Luo, M. (2024). Tool Wear Prediction Based on Multi-sensor Information Fusion Using Stacked LSTM with Attention Mechanism. *广东工业大学学报*, 41(3). | 堆叠 LSTM+注意力加权多传感器特征 | 与 M3"特征级+注意力"路线最贴近 |
| Xu, ..., Sun, Y., et al. (2022/2023). Cutting-state Identification of Machine Tools Based on Improved Dempster-Shafer Evidence Theory. *IJAMT*, 124(11–12). | 改进 D-S 证据融合识别切削状态 [作者全名待核实] | 决策级/证据级融合参照 |
| [作者待核实] (2025). Recognition of Tool Wear in Milling Using Kolmogorov-Arnold Networks and Multi-sensor Feature Fusion. *Chinese Journal of Aeronautics*. | KAN+高效通道注意力融合识别磨损 | 2025 年注意力融合最新方向 |
| 王民, 车昌家, 高相胜, 等 (2025). 复杂工况条件下刀具磨损状态监测与剩余寿命预测研究进展. *机械工程学报*, 61(19). | 复杂工况下多传感器融合与深度学习方法综述 | M3 立项背景/研究现状引用（任务书参考文献 [2]） |

## 五、M4 磨损回归与状态分类

### 回归模型（GBDT / 随机森林）
| 文献 | 核心思想 | 与本项目 |
|---|---|---|
| Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232. | 梯度提升机器（GBDT）原始论文 | M4 回归主模型出处 |
| Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. | 随机森林算法 | 与 GBDT 对比的候选模型 |
| Geurts, P., Ernst, D., Wehenkel, L. (2006). Extremely Randomized Trees. *Machine Learning*, 63(1), 3–42. | Extra-Trees 算法 | M4 学习型分类器出处 |
| Bagga, P. J., Patel, ... (2023). Machine vision-based gradient-boosted tree and support vector regression for tool life prediction in turning. *IJAMT*, 126(1/2). | GBDT 回归在刀具寿命预测上的强项 | 佐证 M4 选 GBDT 作回归器 |

### 状态分类（阈值规则 vs 学习型分类器）
| 文献 | 核心思想 | 与本项目 |
|---|---|---|
| Gutiérrez, P. A., et al. (2016). Ordinal Regression Methods: Survey and Experimental Study. *IEEE TKDE*, 28(1). | 序数回归方法权威综述（阈值/累积链接/代价敏感） | 解释"回归+阈值 80.6% > 扁平分类 73.1%" |
| Frank, E., & Hall, M. (2001). A Simple Approach to Ordinal Classification. *ECML 2001*, LNCS 2167. | k−1 个二元分类分解序数问题 | 序数化改进方向 |
| Rennie, J. D. M., & Srebro, N. (2005). Loss Functions for Preference Levels. *IJCAI-05 Workshop*. | 序数标签当等距实数回归+阈值量化 | "回归后取阈值"路线经典出处 |
| Vishnu, T. V., et al. (2019). Data-driven Prognostics with Predictive Uncertainty using Ensemble of Deep Ordinal Regression Models. *IJPHM*, 10(4). | 深度有序回归+不确定性，序数优于扁平分类 | 佐证 M4 结论 |
| Liu, ..., Yang, ... (2022). Three-Stage Wiener-Process-Based Model for RUL Prediction of a Cutting Tool. *Sensors*, 22(13), 4763. | 显式三阶段（初/正/急）退化建模 | 三阶段标签设定是领域共识 |
| [作者待核实] (2022). Effect of feature and sampling ratio on tool wear classification during boring operation using tree-based algorithms. *IJVICS*, 7(1), 51–63. | 采样比例（类别平衡）显著影响树分类精度 | ExtraTrees 73.1% 的改进方向 |
| Schueller, A., & Saldaña, C. (2022). Generalizability analysis of tool condition monitoring ensemble machine learning models. *J. Manufacturing Systems*. | 跨刀具泛化分析，同刀高精度≠跨刀高精度 | 解释分类器跨刀泛化短板 |
| Zhang, Y., Zhu, K., Duan, X., Li, S. (2021). Tool wear estimation and life prognostics in milling: Model extension and generalization. *MSSP*, 155, 107617. | 回归+寿命阈值 + 跨刀具泛化检验 | M4 对比实验最贴近的期刊文献 |

### 评估方法
| 方法 | 出处 |
|---|---|
| 留一刀具交叉验证（LOCO，防跨刀具泄漏） | Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *IJCAI*（交叉验证综述）；跨刀具划分见 Schueller & Saldaña (2022)（同上） |
| MAE / RMSE / R² / 准确率 | 标准回归/分类指标（scikit-learn, Pedregosa et al., 2011） |

## 六、M5 磨损趋势与剩余寿命（文献已定稿）

| 方法 | 文献 |
|---|---|
| 滚动中位数平滑 | 鲁棒平滑（标准信号处理方法） |
| 单调约束（Isotonic Regression） | Barlow, Bartholomew, Bremner & Brunk (1972). *Statistical Inference Under Order Restrictions*. Wiley.（保序回归专著） |
| 指数退化 + RUL 分布源头 | Gebraeel, N. Z., Lawley, M. A., Li, R., Ryan, J. K. (2005). Residual-life distributions from component degradation signals: A Bayesian approach. *IEEE Transactions on Reliability*（载体 [待核实] 为 IIE Transactions 37(6) 或 IEEE TR）. |
| 非线性扩散（Wiener）退化与 RUL | Si, X.-S., Wang, W., Hu, C.-H., Zhou, D.-H., Pecht, M. G. (2012). Remaining useful life estimation based on a nonlinear diffusion degradation process. *IEEE Transactions on Reliability*, 61(1). |
| 退化模型选择（M5 核心依据） | Nguyen, K. T. P., Fouladirad, M., Grall, A. (2018). Model selection for degradation modeling and prognosis with health monitoring data. *Reliability Engineering & System Safety*, 169, 105–116. DOI: 10.1016/j.ress.2017.08.004 |
| 三阶段刀具退化（与 M4/M5 同构） | Liu, W., Yang, J., et al. (2022). Three-Stage Wiener-Process-Based Model for Remaining Useful Life Prediction of a Cutting Tool in High-Speed Milling. *Sensors*, 22(13), 4763. |
| 贝叶斯模型平均降 RUL 不确定度 | Jia, Z., Zhang, ... (2019). RUL Prediction: Reducing Statistical Model Uncertainty Via Bayesian Model Aggregation. *CAA SAFEPROCESS 2019*. |
| RUL 统计方法综述 | Si, X.-S., Wang, W., Hu, C.-H., Zhou, D.-H. (2011). Remaining useful life estimation – A review on the statistical data driven approaches. *EJOR*, 213(1), 1–14. |
| 随机过程退化（Gamma 过程） | van Noortwijk, J. M. (2009). A survey of the application of gamma processes in maintenance. *RESS*, 94(1), 2–21. |
| 退化模型族地图 | Ye, Z.-S., & Xie, M. (2015). Stochastic modelling and analysis of degradation for highly reliable products. *ASMBI*, 31(1), 16–32. |
| 刀具 RUL 大数据综述 | Tool wear mechanism, monitoring and remaining useful life (RUL) technology based on big data: a review. *Discover Applied Sciences*, 2022, 4. DOI: 10.1007/s42452-022-05114-9 |
| 复杂工况综述 | 王民, 车昌家, 高相胜, 等 (2025). 复杂工况条件下刀具磨损状态监测与剩余寿命预测研究进展. *机械工程学报*, 61(19), 299–. DOI: 10.3901/JME.2025.19.299 |

> M5 改进已落地：`src/wear_curve.py` 增加 **BIC** 计算（Nguyen et al. 2018 依据）；`src/remaining_life.py` 增加 **BMA 加权停用点**（w ∝ exp(-BIC/2)，Jia & Zhang 2019 依据），与三模型区间一并输出。

## 七、M6 可视化系统

| 内容 | 资料 |
|---|---|
| Gradio 界面框架 | Gradio 官方文档（https://www.gradio.app/docs ） |
| Plotly 交互图表（趋势双图/特征重要性） | Plotly Python 官方文档（https://plotly.com/python/ ） |

## 八、M7 工程与测试

| 内容 | 资料 |
|---|---|
| 单元测试（unittest） | Python 标准库文档 |
| 实验配置可复现（experiment_config） | 可复现科研实践：Peng, R. D. (2011). Reproducible Research in Computational Science. *Science*, 334(6060), 1226–1227. |
| 依赖版本锁定 | Python 依赖管理实践（pip/requirements） |
| 模型持久化（joblib） | scikit-learn 持久化文档（Pedregosa et al., 2011） |

## 九、任务书自带参考文献（可直接引用）

任务书《项目介绍》第四节列出的 10 篇（含 王民等 2025 机械工程学报、滕洪钊等 多传感器信息融合的加工过程状态监测、Wang Q. 等 2026 旋转机械多源融合故障诊断综述、Lin T. 等 IEEE TIM 多传感器融合故障诊断综述 等）——作为研究背景与立项依据引用，本文档不再重复列出，引用时以任务书原文为准。

## 十、未实现环节的研究参考方向

| 未实现项 | 参考方向/文献 |
|---|---|
| 时频域特征（STFT/小波） | Wavelet-based hybrid CNN-BiLSTM approach in tool wear monitoring. *Digital Signal Processing*, 2025（DOI: 10.1016/j.dsp.2025.105529） |
| 数据级/图像化融合 | Luo, ..., Kuo, ... (2026). Integrating Multi-sensor Signal Data Imaging and CNN Regression Model for Tool Wear Monitoring. *IJAMT*（DOI: 10.1007/s00170-026-17504-z） |
| 跨工况域适应 | Physics-constrained domain-decoupled transfer method for cross-condition monitoring. *MSSP*, 2025 |
| 深度学习（CNN/LSTM/Transformer） | Chan et al. (2022)（见 M3）；Transformer 见 Vaswani et al. (2017)（见 M3） |
| 数字孪生 | 数字孪生综述：Tao, F., et al. (2019). Digital twin in industry: State-of-the-art. *IEEE Trans. Industrial Informatics*, 15(4), 2405–2415. |
| 实时采集 | MQTT/工业物联网数据流（工程实践）；参考任务书第四阶段"感知层"设计 |

---

> 说明：本文档 M3、M4、M5 已按子代理调研结果定稿；所有 [待核实] 条目正式引用前请在 Web of Science / Scopus / 知网 复核。

## 十一、M3/M4 改进实验结果（2026-08-20 实测，`reports/improvements_metrics.json`）

### M3 决策级融合（基于 12 维按通道拆分，留一刀具）
| 模型 | MAE (μm) | 结论 |
|---|---|---|
| 仅力（7 维） | 21.16 | 单通道基线 |
| 仅振动（5 维） | 17.71 | 单通道基线 |
| **力+振动 平均融合（决策级）** | **12.93** | ✅ 优于联合模型 |
| 12 维联合模型 | 14.20 | 原部署模型 |

**结论**：决策级融合（简单平均）比联合模型提升约 9%，且复杂度更低——符合 Khaleghi et al. (2013) 决策级融合框架与集成学习"平均抵消独立误差"的思想（Breiman 2001 集成思想）。

### M4 序数分类（Frank & Hall 2001 阈值分解 + ExtraTrees）
| 方法 | 阶段准确率 | 结论 |
|---|---|---|
| 阈值规则（GBDT 回归+100/200μm） | 80.6% | 部署 |
| 序数分类（Frank&Hall+ET） | 73.3% | 较扁平分类 +0.2pp，仍低于阈值 |
| 扁平分类（ExtraTrees） | 73.1% | 原实验 |

**结论**：序数分解仅带来微弱提升，验证了 Gutiérrez et al. (2016) 与 IJPHM 2019 的判断——当前 12 维特征下"回归+阈值"保留序数与量级信息，优于直接分类；序数分类可作为后续（27 维特征/更大数据）的候选。
