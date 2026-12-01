# 并行聚合并行化：按可合并性决定热点键能否拆分

并行聚合算子若把热点键的全部行交给同一个工作者，该工作者就成为整条流水线
的长尾。本项目用一个**确定性模拟引擎**对比三种策略，并用真实聚合运算保证
语义可校验，用成本模型统计每个工作者实际收到的字节与模拟用时。

## 三种策略

| 策略 | 阶段 | 热点键处理 |
|---|---|---|
| `baseline` 原策略（哈希分区） | 单阶段 | 整键路由到哈希属主，不检测偏斜 |
| `salt` 临时加盐分段 | 预扫描 + 两阶段 | 可合并热点键固定切成 `2W` 个盐分片，分片本地聚合后把部分状态 shuffle 回属主合并 |
| `repartition` 重新分区 | 预扫描 + 两阶段 | 依据预扫描直方图，把可合并热点键负载感知地切成恰好 `W` 个均衡分片，属主不变，部分状态更少 |

## 可合并性规则（核心判定）

热点键**只有在聚合具备有界、可结合的部分状态时才允许拆分**：

- 可合并（可拆）：`sum`、`count`、`min`、`max`、`avg`（avg 保留 `(sum, count)`）。
- 不可合并（必须整键保留在一个工作者上）：
  - `median`：两组中位数无法由有界部分状态结合出精确全量中位数，需要完整多重集；
  - `first_value` / `last_value`：需要单一全局到达顺序，独立分片无法由有界状态结合。

规划器（`skew_agg/planner.py`）对不可合并热点键一律生成 `whole_hot` 计划，
即使在 salt / repartition 策略下也保持单工作者语义，并在输出中明确标注
`KEPT WHOLE ... (aggregate not mergeable)`。

## 成本模型

- 每条输入记录：`CPU_RECORD_COST + 记录字节数 × NET_BYTE_COST`
- 预扫描：半额 CPU/记录 + 一次屏障
- 部分状态 shuffle：`状态字节数 × NET_BYTE_COST` + 每次 combine 的 CPU
- 阶段时长 = 该阶段最慢工作者；makespan = 预扫描 + stage1 + stage2（见 `record.py`）

## 运行

```bash
python3 -m unittest tests.test_skew_agg -v          # 17 个测试
python3 -m experiments.run_experiments --workers 4 --records 80000
# 机器可读结果：experiments/results/summary.csv
```

## 主要观察（W=4，80k 行，热点键占 60%）

1. **可合并热点键（sum/avg）**：baseline 字节倾斜 2.80x、最慢工作者 87.7k 单位；
   salt 降到 1.06x（1.60x 加速），repartition 达到 1.00x 完美均衡（1.65x 加速），
   且 shuffle 字节只有 salt 的一半（W 个分片 vs 2W 个盐分片）。
2. **不可合并热点键（median/first_value/last_value）**：三种策略字节倾斜都保持
   2.80x——语义不允许拆分；salt/repart 仅多出预扫描与屏障开销，结果与单线程
   参照完全一致。
3. **偏斜突变（hot_a → hot_b）**：按 epoch 的字节视图显示 baseline 的长尾随热点
   从 w1 迁移到 w2；repartition 在两个 epoch 都保持近完美均衡，并同时拆分两个键。
4. **乱序输入**：所有策略结果一致（全部 correct=True）；`first_value/last_value`
   依据记录携带的原始 `seq` 判定全局首/末值，乱序到达不改变结果。
5. **无偏斜（uniform）**：没有键被拆，salt/repart 只剩预扫描净开销——偏斜处理
   只在真正检测到热点时才有收益。
