# 症状共现漂移加权的 LightGBM 与语义融合模型

五轮迭代后的最终模型对应代码中的 V5-Pair，输出为 `submission_v5_pair.csv`。多路召回后用 LightGBM 和经验统计保留 32 个基础候选，再从词表召回至多 18 个语义候选。模型根据训练集与目标批次的无标签症状共现变化，逐人调整语义分的权重。推荐目标是重建课程数据中的用药记录，不是指导临床用药。

## 输入与权限

请从已获授权的课程包取得输入。仓库不附带训练或测试病例、个人信息、榜单截图及提交预测。将 `data/` 和 `features/` 放在脚本同级；不要改动 ID、用户行顺序或预计算向量。

```text
data/{items,symptoms,user_features,train_interactions,test}.csv
features/{herb_bge,symptom_bge}.npz
```

`concepts.txt`、`topics.txt` 是随原实现提供的词表标注，包含模型判断。`geom.npy` 是随包药名首字的渲染统计量；使用它训练不需要另装字体。`raster.py` 仅用于可选的重建（原实现使用 Linux、Pillow 13.0.0、Noto Sans CJK SC Regular）。

## 运行

在仓库根目录、独立 Python 3.12 环境内执行：

```bash
python -m pip install -r requirements.txt
python train_v5.py
python baselines.py
python check_pair.py
```

`train_v5.py` 全量训练后输出 `submission_v5.csv`、`submission_v5_pair.csv`，并检查用户顺序、药材 ID 合法性以及每人五项且不重复。`check_pair.py` 在十个开发划分上比较热门 Top-5、V4、V5、关闭局部增权的 Pair、完整 Pair，输出 `validation_pair.csv`。原实现也支持 `python train_v5.py --validate`。运行会覆盖同名输出。

`baselines.py` 输出 `validation_baselines.csv`，包含 BGE 内容余弦检索、症状近邻（50 邻居，保留边界同分）和多输出岭回归（正则系数 10）。按 method、train_size、validation_size 与消融表对应，分组后在各组内等权平均。分布偏移划分依赖数值环境，请核对 shift 验证人数是否为 614，并核对热门基线分数。仓库保留两张实测汇总表。

## 如何解读结果

本次 Windows CPU、Python 3.12.16；原包记载 Linux CPU、Python 3.12.14。五个直接依赖见 `requirements.txt`。本机全量测试推荐与原包的前五项集合一致率为 6396/6753（94.71%）；不是字节级复现。

固定其余参数，把 `local_shift` 的输出置零，可隔离症状对额外共现增权的影响。十组开发验证中，开启增权后六升四降。详见 `reference_pair.csv` 和 `reference_baselines.csv`。各划分有重叠，离线宏平均 F1@5 不等于平台成绩。模型实现见 `train_v5.py`；基线与消融见 `baselines.py` 和 `check_pair.py`。仅在有权分发相应材料的范围内使用。
