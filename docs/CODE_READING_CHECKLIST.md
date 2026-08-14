# 8月12日代码阅读清单

按下面顺序阅读，不要从 app.py 开始乱看：

1. `scripts/generate_demo_data.py`
   - 看懂时间轴 `t` 如何生成
   - 看懂采样率 `fs=2000` 意味着什么
   - 明白示例数据只是接口测试，不是物理实验数据

2. `src/data_loader.py`
   - 输入是什么？
   - 为什么检查四个必须字段？
   - 为什么要按 timestamp 排序和去重？

3. `src/preprocessing.py`
   - `slice_window` 为什么最重要？
   - Z-score 改变了什么、没改变什么？
   - Butterworth 滤波里的 Nyquist 频率是什么？（今天先知道概念，明天再系统学）

4. `src/feature_extraction.py`
   - RMS、STD、Peak、PTP、Skew、Kurtosis 分别是什么
   - 为什么每种传感器都会产生一组特征

5. `src/fusion.py`
   - 目前为什么只是拼接
   - 以后自适应融合、Cross-Attention 应该从这里扩展

6. `src/model.py`
   - 明确这是假的占位模型
   - 真正模型以后要怎样训练、保存、加载

7. `app.py`
   - 最后再看 GUI 是怎样把前面的函数串起来的

## 今天结束前自测

不用看代码，自己画出：

`CSV → load → window → preprocess → feature → fusion → model → visualization`

然后给每个箭头说出数据结构和作用。
