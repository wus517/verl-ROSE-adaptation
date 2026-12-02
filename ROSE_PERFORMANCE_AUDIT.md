# ROSE / Qwen3.5-9B / 16 NPU 性能排查

检查范围：`rose-optimization`，检查时 HEAD 为 `afaf1a3d`。入口包括原来的
`run_rose_4096.sh`，以及用户后补的 `run_grpo_4096.sh`、`run_rose_dynamic.sh`、
`run_rose_4096_nodynamic.sh`。没有切换或审计其他分支。`run_rose_4096.sh` 被
`.gitignore` 忽略，新提供的三个脚本目前也是未跟踪文件；部署时需要同步代码和脚本。

## 结论与证据边界

代码中存在可避免的调度和配置开销。不能仅根据 15/30/60 小时确定每项各占多少，
也不能承诺改完回到 15 小时：本机没有目标 NPU 或服务器 profiler。
用户已补充当前训练的聚合指标，下面据此更新优先级；这些近似值不一定来自同一步，不能要求严格相加。
用户说明 `log_part` 不属于本次运行证据，后续分析不使用它。

## 最新三份脚本对齐结果与可执行起点

以下表格记录**收到脚本时的原始值**，不是本次修改后的默认值。
动态与非动态 ROSE 的 diff 确实只有 `filter_groups.enable=True` 与 `metric=reward` 两行。
但 GRPO 与 ROSE 不是完全相同的后端/训练配置：

| 项目 | 原 GRPO | 原 ROSE（两份相同） | 影响 |
| --- | --- | --- | --- |
| enforce_eager | False | True | ROSE 禁用了图执行；首先对齐的生成配置 |
| agent.num_workers | 默认 8 | 4 | CPU 调度/打分并发，不能直接当成 NPU 卡数 |
| actor param/optimizer offload | False/False | True/True | 训练阶段拷贝和内存，不是 gen 的直接解释 |
| HCCL_BUFFSIZE | 64 | 未设置，继承环境/运行时默认 | Ascend 通信配置应保持一致，收益需实测 |
| actor KL coefficient | 0.01 | 0.001 | 训练目标不同，不应作为纯性能优化一起改 |
| actor loss_agg_mode | 默认 token-mean | seq-mean-token-sum-norm | 训练目标/归一化不同 |
| checkpoint 间隔 | 9 | 4 | 总墙钟开销；用户报告单次均约 95s |

共同配置：TP=2、n=8、train batch=128、mini batch=32、prompt=1024、response=4096、
max_model_len=5120、显存比例 0.7、prefix cache 关闭、chunked prefill 开启、micro batch=1。
GRPO 的 max_num_batched_tokens 在同一命令出现 4800 和后面的变量覆盖；最终预期是
变量默认的 5120，仍应看启动打印的 Hydra 配置确认。三份脚本原本都没有转发 `$@`。

本次已把三个 ROSE 入口的默认 eager 改成 False、workers 改成 8，HCCL_BUFFSIZE 默认对齐为 64；
保留 epsilon、top-K、n、长度、loss、offload、树内依赖和过滤语义。
三份新提供的脚本已支持末尾 Hydra 覆盖；原入口也保留其已有的参数入口。
max_num_seqs 明确为原配置默认 256，prefix cache 仍然关闭。

推荐先用非动态入口跑两个 step，保留服务器原来的多节点启动环境；每组用独立 EXP_NAME
及 default_local_dir，不恢复到旧实验：

```bash
EXP_NAME=rose_perf_graph8 SAVE_FREQ=-1 VAL_FREQ=-1 \
ROLLOUT_DISABLE_LOG_STATS=false \
bash run_rose_4096_nodynamic.sh \
  trainer.total_training_steps=2 trainer.resume_mode=disable \
  trainer.rollout_data_dir=null trainer.validation_data_dir=null
```

图捕获首次启动成本应单独记录；两步只用于快速筛选，最终配置再做多个稳定 step。
若要隔离 eager 与 worker 的贡献，在同一补丁下顺序做三组，其他参数相同：

| 组 | ROLLOUT_ENFORCE_EAGER | ROLLOUT_AGENT_WORKERS | 用途 |
| --- | --- | --- | --- |
| R0 | true | 4 | 保留原 eager/worker 值的补丁后控制组 |
| R1 | false | 4 | 隔离图执行收益 |
| R2 | false | 8 | 再隔离 CPU worker 数的收益；新默认 |

不是直接拿修改后的 R2 与历史 GRPO 225s 比较就能确定某一项贡献；历史环境、生成样本和预热可能不同。
目标后端如不支持当前模型/采样路径的图执行，可以用 `ROLLOUT_ENFORCE_EAGER=true` 回退。

在相同 ROSE 训练配置下隔离生成实现，可给上述命令追加以下覆盖得到 GRPO 路径控制组：

```bash
actor_rollout_ref.rollout.rose.enable=false \
actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl.trainer.ppo.v1.agent_loop_tq.AgentLoopManagerTQ \
algorithm.adv_estimator=grpo 'algorithm.advantage_extra_fields=[]' \
algorithm.norm_adv_by_std_in_grpo=true
```

这仅隔离 rollout/advantage 路径，仍沿用 ROSE 的 KL 与 loss 配置，不等同于完整复现原 GRPO 实验。

## 更新：依据用户提供的实测指标

| 指标（秒，除长度） | GRPO | ROSE 关闭动态采样 | ROSE 动态采样 |
| --- | ---: | ---: | ---: |
| gen | 225 | 2900 | 6500 |
| old_log_prob | 100 | 120 | 140 |
| ref | 100 | 110 | 130 |
| adv | 约 2 | 约 2 | 约 2 |
| update_actor | 850 | 950 | 1200 |
| update_weights | 10 | 9 | 9 |
| step | 1300 | 4200 | 8000 |
| testing（step 外单独计时） | 200 | 400 | 400 |
| response_length/mean | 1600 | 1600 | 2500 |
| 每 leaf 新生成 token | 约 1600（独立生成） | 1200 | 1800 |

**首要目标明确为 rollout，不再把 CPU scorer/offload 列为解释十倍差距的第一嫌疑。**

- 关闭动态采样后 gen 慢 12.9 倍；step 多出的约 2900 秒中，gen 多出 2675 秒，约占增量 92%。
- 恢复动态采样后再多出约 3800 秒/step，其中 gen 多出 3600 秒，约占增量 95%。
- gen 占 step：GRPO 约 17%，ROSE 无动态采样约 69%，动态采样约 81%。
- 即使把无动态 ROSE 的 old/ref/update_actor 全部恢复为 GRPO 时间，也只省约 130 秒，不能解决 rollout 差距。
- 无动态采样时回答总长度相同，而 ROSE 每 leaf 实际新生成 token 少约 25%，所以不是回答变长导致 12.9 倍慢。
  按 128 题×8 条估算，整个 gen 窗口的有效新 token/s 约从 7282 降到 424，下降约 17.2 倍。
  这是包含控制、prefill、reward、长尾等开销的有效吞吐，不是 vLLM 纯 decode kernel 吞吐。

CPU scorer 吞吐约 2250 token/s，无动态采样 128×8×1200 token 需要约 546 秒累计 score 调用时间，
理想均摊 4 个 actor 为约 137 秒。0.004 的原始 fraction 不是墙钟占比，但结合绝对 token 吞吐，
CPU scorer 很难独自解释 2900 秒；上一轮的线程调度补丁保留，后续不应优先花时间做 NPU scorer。
如果上述指标来自同一批次，sum(score)/sum(generate)=0.004 还能反推平均 generation RPC 约 133 秒、
整个窗口的平均在途请求约 47 个，提示长尾/并发降低值得重点采集；不同 step 的指标不能这样精确反推。

root_restart_ratio≈0.57 与 epsilon=0.5、n=8 的期望 `(1+7×0.5)/8=0.5625` 一致，
因为第一条必须从根生成，没有发现 epsilon 未生效的迹象。不能把 0.57 当成意外多重启。
prefix_reuse≈400/leaf 是 token 级复用，不是 cache hit；无动态采样仍须生成约 1200 token/leaf。

动态采样用户报告“128 能 rollout 出 200 多条”；用户随后提供的 running/finished 日志确认单位是题目组/树，
不是 leaf。finished 也不是历史累计生成树数，因为被过滤的全同 reward 树会从统计中移除。
如果总共提交 200 多题/树，
例如 220/128≈1.72 倍树数，再乘选中树新 token 长度约 1800/1200=1.5 倍，
就有约 2.58 倍工作量量级，与实测 6500/2900≈2.24 倍大体相符。
过滤树和训练选中树长度不同，因此这不是严格吞吐分解，不能反算精确保留率。

### 用户日志确认了“已够样本仍等长尾”的实际损失

按当前 ReplayBuffer 顺序，先同步 metadata、过滤并清理全同 reward 组，然后在等待分支打印状态。
因此在启用当前 reward filter 的前提下，打印的 finished 已经通过本轮过滤。

| 用户日志时刻 | running 树 | finished 有效树 | 相对 128 的盈余 |
| --- | ---: | ---: | ---: |
| 01:02:37.844 | 9 | 174 | 46 |
| 01:05:40.277 | 5 | 175 | 47 |
| 01:08:42.449 | 4 | 175 | 47 |
| 01:10:43.818 | 3 | 176 | 48 |
| 01:11:44.525 | 2 | 177 | 49 |
| 01:12:45.222 | 1 | 178 | 50 |

从第一行到最后一行，**至少 607 秒**处于“完成树已经超过训练所需，仍等待在途树”的状态。
最早凑够 128 的时刻可能更早，实际 drain 总时间也可能更长；不能把后续 01:38 的 TQ 日志当作仍在 gen，
它也可能发生在 old/ref/update_actor 阶段。
相对代表性 gen=6500 秒，607 秒约 9.3%，但这里跨日志/指标的比例只用于感受量级，不是同 step 的精确占比。

原因已经定位到 `ReplayBuffer.sample()`：

```python
can_select = has_enough_samples and (not dapo_enabled or inflight_count == 0)
```

达到目标后只停止 refill，仍等 running 全归零，之后再丢掉所有 surplus。
此时本来已有 46～50 棵有效盈余树（相当于 368～400 条完整 leaf），而剩余树还在继续消耗算力。
这正是 2k 补生成与全量 drain 组合造成的损失，不是 max_num_seqs 设得太小。

当前 ROSE 每棵树同时最多一个 continuation；running=4 时最多 4 个 TP=2 副本有生成请求，
即最多 8/16 张卡参与生成；running=1 时最多 2/16 张卡参与。
running 还包含 scorer/reward/postprocess，因此这只是活跃生成卡数的上限，不能当作真实利用率测量。
即便 running=9 能覆盖所有副本，每副本 1～2 条请求，也容易出现极低的 decode batch。

这应提升为动态采样的第一优化项：足够完整有效树后，按整棵树停止盈余任务，并等待停止确认，
再清理 TQ/切换权重。保守实现可以让当前 continuation 结束、跳过该树之后的 leaf；
更快实现需要引擎 request abort 与 worker task cancellation 协同。
**不能仅删除 inflight_count==0 条件**，否则后台树可能跨版本生成并在 TQ 清理后继续写入。
同时，提前停止并选取先完成树会改变相对当前“等所有树再选”的采样分布，可能偏向短/快题，
应做成独立可关闭的实验选项，并比较精度、回答长度、有效树/s 与 drain 时间。

TQ storage 的单次 GET/PUT 约 0.01～0.05 秒，controller 操作更短，当前日志请求频率也不高。
这些片段没有显示 TQ 本身能解释数百/数千秒等待，不应优先优化存储吞吐。

验证走 independent 模式，不做 ROSE 树和 scorer；testing 仍从 200→400 秒，
提示 GRPO 与当前脚本在后端配置、数据量、运行状态等方面可能还有差异。
优先做同一脚本的 GRPO 控制组，不能把整个差距都归因于树算法。

### 固定权重的低成本定位工具

新增 `scripts/benchmark_rose_vllm.py`：一个 TP 副本加载一次模型，使用等量、定长 token 工作量，
对照 parallel/sequential、sampled logprob/top-20、CUMULATIVE/FINAL_ONLY。
默认每副本 16 题×8 条，分别模拟约 128 条与 16 条活跃请求；输出新 token/s 和每请求输出事件数。
工具不做训练更新、reward、语义打分或分叉 prefix，故只能隔离 backend 调度/输出成本，不能替代端到端验证。

在目标机器空闲的两张 NPU 上运行，先确认可见设备设置只包含预期的两卡：

```bash
python3 -m scripts.benchmark_rose_vllm \
  --model-path /实际路径/Qwen3_5_9B --tp 2 \
  --trees 16 --trajectories 8 --prompt-tokens 256 --new-tokens 512
```

默认跑 8 个组合，保持 eager、prefix cache 关闭、processed_logprobs，与收到的原 ROSE 脚本一致。
再加 `--graph` 对照；修改后的 ROSE 脚本默认已启用图执行。
首次用 512 token 定位；若输出模式差异不明显，再用 --new-tokens 1536/4096 检查长响应放大效应。
工具会忽略 EOS，强制定长；prompt 是合成文本，不使用训练数据，也不衡量回答质量。
如目标安装版本 API 不兼容应报错，本机没有 vLLM/NPU，未声称完成真实后端运行验证。

判读：

1. sequential sampled 已显著慢于 parallel sampled：批量/依赖是主要因素，优先增大树间并发、缩短长尾。
2. 同一 schedule/output_kind 下 top-20 显著变慢：追查 Ascend sampler、top-K host 构造，不是 CPU SE。
3. FINAL_ONLY 显著变快：训练 server 应避免无用的累计输出；修改前必须校验 admission/abort 行为，不能全局盲改。
4. 加 --graph 对照明显变快：推理图执行应提前优化。
5. 再对最慢的 top-20 组合比较 `--detokenize false --skip-tokenizer-init`：
   当前 server 硬编码 skip_tokenizer_init=False，而 ROSE 本身只需要 token ID 和数值 logprob。
   top-K 候选还可能产生 decoded_token 文本开销，仅关闭 response detokenize 未必消除候选解码。
   如果显著提速，目标是 token-only 输出路径；需要确认同时提供的 OpenAI API/stop string 等功能不受影响。
6. 这些组合都快、只有真实 ROSE 慢：回到 Ray 路由、树长尾、重复 prefill、reward 和 CPU 调度的 trace。

再用同一个脚本做 GRPO 控制组，先只跑 1～2 个完整 step，避免每个实验都花 12 step：

```bash
FILTER_GROUPS=False SAVE_FREQ=-1 VAL_FREQ=-1 ROLLOUT_DISABLE_LOG_STATS=False \
bash run_rose_4096.sh \
  actor_rollout_ref.rollout.rose.enable=False \
  actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl.trainer.ppo.v1.agent_loop_tq.AgentLoopManagerTQ \
  algorithm.adv_estimator=grpo 'algorithm.advantage_extra_fields=[]' \
  algorithm.norm_adv_by_std_in_grpo=True \
  trainer.total_training_steps=2 \
  trainer.rollout_data_dir=null trainer.validation_data_dir=null
```

该控制组沿用当前训练损失配置来隔离生成路径，不一定等同于原 GRPO 实验。
应使用独立 EXP_NAME、保存目录，防止 resume 自动选中旧训练。首轮后只对最有收益的改动做多 step 验证。
后文训练实验命令也改为 2 step；短跑只用于排查，胜出配置再做稳定性与训练质量验证。

最值得优先检查的是：

1. 树内逐条生成，把可同时在途的请求数从 GRPO 的约 1024 降到 ROSE 的约 128。
2. 语义打分直接阻塞异步 worker，造成其他树的续写提交和完成回调延迟。
3. eager 推理、每卡 micro-batch=1、逐 micro-batch 梯度同步和 FSDP2 层级 CPU offload。
4. 动态采样在 ROSE 的相关轨迹上丢弃完整树，并且补生成后还要等待尾部和丢弃盈余树。
5. 分叉只复用 token/logprob/entropy；prefix cache 关闭时不复用模型 KV/线性注意力状态。

## 1. 卡数与请求并发

`LLMServerManager._initialize_llm_servers()` 用总卡数除以 TP × rollout-DP × PP 创建副本。
脚本默认总卡数 16、TP=2、rollout-DP=PP=1，因此应创建 **8 个双卡推理副本**。
训练则默认使用 16 卡 FSDP2。实际环境变量可以改变这些值，必须以启动打印的配置和 replica 日志为准。

`agent.num_workers=4` 是 4 个 CPU Ray actor，不是只用 4 张卡；manager 会将它们轮流放到两台机器。
每个 actor 对分配到的每个 prompt 创建协程，不是每个 actor 一次只生成一个 prompt。

| 默认配置 | GRPO | 当前 ROSE |
| --- | --- | --- |
| 每步 prompt | 128 | 128 |
| 每个 prompt 的 leaf | 8 | 8 |
| 初期理论最大在途请求 | 1024 | 128 |
| TP=2，8 副本的平均请求数 | 128/副本 | 16/副本 |
| 单题依赖 | 8 条独立 | 生成→打分→选择 pivot→下一条，重复 8 次 |

这里是提交并发上限，不是 vLLM 实际 running 数，也不意味着必然慢 8 倍。
实际还受 KV 容量、长度、prefill、top-K、抢占和 CPU 回调影响。
一旦某些树提前完成，剩余并发继续下降；最终只有一棵树时只剩一条请求，最多忙一个 TP 副本。

保留严格树算法时，主要办法是让更多不同题的树并行，以及缩短每条树的控制间隙。
不能简单把树内的 `for` 改为 `asyncio.gather`：后续 pivot 依赖先前的 entropy，提前选择会改变算法。
epsilon root restart 可以做有序预生成；这是保持树定义时最有潜力的进一步并发改造，当前补丁尚未实现：

1. 每树独立 RNG，第一条不抽签，预先为第 2～8 条按原顺序抽取 restart 标志。
2. 显式决定为 root 的请求可以预先提交。n=8、epsilon=0.5 时平均每树 4.5 条 root，
   128 树初期可暴露约 576 个 root 请求，而原实现只有 128 个；它们仍受后端 KV/admission 限制。
3. 按 trajectory_id 原顺序 commit。未来 root 即使已完成，也不能加入前面 leaf 的 pivot 候选；
   branch 仍等待此前全部轨迹的生成/entropy，再选原来的最大值。没有有限 pivot 的 fallback 另行处理。
4. 所有预取请求固定同一 policy version；失败时 settle/abort 全部请求后才能发布 terminal 状态。
   不能在训练切权重之后继续后台生成。

这保留 ROSE 的有序 pivot 依赖，但改变后端执行调度；如需逐 token 可复现，还必须稳定每请求 seed、
路由和 RNG，不能声称只是 gather 一下就完全逐位等价。新增同时在途请求会提高 KV/host 内存峰值。
相比直接把所有 branch 并行化，这个设计有清楚的算法等价条件；吞吐收益仍须实机验证。

此外，基础 AgentLoopManagerTQ 每次从 workers[0] 起分块发任务。动态补生成若频繁只补 1～2 棵，
可能反复落在前 1～2 个 CPU actor，8 个 worker 不一定均匀分担 scorer；这是 CPU 分配问题，
不等于这些 actor 只会使用对应 NPU。可进一步轮转分配小批次，或按 actor 活跃树数分发，
同时保留整树在一个 actor 上的状态和失败处理。本次没有修改共享 manager 的路由行为。

调优次序：先在 TP=2 下比较 `TRAIN_BATCH_SIZE=128/256`；如果 256 仍有明显吞吐增益再尝试 512。
保持 PPO_MINI_BATCH_SIZE=32 和 n=8，可保持每次优化器更新的样本数 256，但会改变每次权重同步前的更新次数、
每 epoch 的 global step 数和日志/保存频率，不能称为完全相同的训练配置。
固定训练步数比较速度时要同时报告处理的 prompt/token 数；完整训练比较需核对训练预算与学习率调度。

TP=1 会变成 16 个副本，TP=4 会变成 4 个副本。更多副本未必更快：
ROSE 的请求较少，TP=1 时每副本只有约 8 条活跃序列，可能让卡更空；
TP=4 有更多每副本并发但增加通信。比较 TP=1/2/4 的每步新生成 token/s 和墙钟时间，不能只追求副本数。
9B BF16 权重约 18 GB，但可用内存还包括 hybrid cache、logits、激活、图缓存和训练驻留部分，不能据此保证 TP=1 不 OOM。

## 2. CPU 语义打分阻塞：已修复

原 `_run_prompt()` 在 coroutine 中直接调用同步 NumPy `semantic_scorer.score()`。
该调用没有 await，即使 NumPy 释放 GIL，也不会让同一线程的 asyncio loop 自动处理其他协程。
原来每个 worker 管约 32 棵树，一条完成后的打分会延迟其他树接收结果、续写提交和 reward 回调；
改为 8 个 worker 后每个约 16 棵树，实际 refill 阶段分配可能不同。

本次改为 `await asyncio.to_thread(...)`，并用每 actor 一个 `asyncio.Lock` 限制同时进行的打分为 1。
这样可以在 CPU 打分时继续提交/处理其他树，且不会突然并发分配数十份 embedding gather。
没有改 semantic entropy 公式、epsilon、pivot tie-break 或树内依赖。

新增 `timing/rose_semantic_wait_mean/max`，区分实际 CPU 计算与排队/调度等待。
`timing/rose_semantic_score_mean/max` 继续表示真实 score 调用耗时。
原 `rose/semantic_score_fraction_of_generation` 是单请求延迟之和的比值，
generation 中含排队和 RPC，且请求相互重叠，不能解释成 rollout 墙钟中 CPU 占用比例。

`_select_branch()` 原来逐 token 用 Python 扫描，现改为 NumPy finite-mask + argmax，
保持先 trajectory、再 token 的稳定 tie-break，并跳过 NaN/±Inf 和空数组。
这是一项小优化，不能单独解释数十小时差距。

## 3. embedding 数据量与部署

设 response=4096，top-K=20，hidden size=H：

- embedding FP16 gather 读取约 `4096×20×H×2` 字节；H=4096 时为 640 MiB/完整 leaf。
- FP32 gather 数组累计约 1280 MiB/leaf；chunk=256 时单份 FP32 数组约 80 MiB。
- FP16 临时 gather、转换和新旧 chunk 生命周期还会增加实际内存峰值，不能仅按 80 MiB 估算 RSS。
- 返回 Ray 的 dense top-K 三数组只有 `4096×20×(4+4+1)`，约 0.703 MiB/leaf。
- 128×8 个满长新生成 leaf 的上界为约 640 GiB FP16 embedding 访问；实际因 prefix reuse 和短回答减少。

这是内存带宽/随机访问负载，不是仅几十 KB 的控制逻辑。
脚本默认 embedding 放在 `${BASE_PATH}/rose_embeddings`；如果 BASE_PATH 是共享存储，
建议提前把 `.f16/.json` 复制到两台机器同名本地路径，例如 `/cache/rose_embeddings/Qwen3_5_9B/`，
再设置 EMBEDDING_PATH/EMBEDDING_META_PATH。mmap 热页可能被操作系统缓存，因此不能声称每次 gather 都读取 NFS。
应检查 major page fault、CPU RSS、缓存命中和磁盘/网络读量。

可以在目标节点运行：

```bash
python3 -m scripts.benchmark_rose_semantic \
  --embedding-path /cache/rose_embeddings/Qwen3_5_9B/input_embeddings.f16 \
  --metadata-path /cache/rose_embeddings/Qwen3_5_9B/input_embeddings.json \
  --length 4096 --top-k 20 --chunk-sizes 64 128 256 --repeats 5
```

这是随机 token、单进程微基准；不模拟真实 top-K 分布、4/8/16 actor 内存竞争或 NPU 主机。
first_seconds 也不等于冷缓存磁盘时间：前面的 chunk 运行会加热页缓存。

本地 FP16 合成表、H=4096、K=20、L=4096 的三次中位数约 0.165 秒/leaf；chunk=64/128/256/512 的差异很小。
不能用它预测服务器，但能证明“把 chunk 改大一定大幅加速”没有依据。
原 pivot 扫描约 1.89 ms/7 条满长轨迹，向量化约 0.057 ms，约 33 倍；端到端收益会远小于该倍数。

增加 AGENT_NUM_WORKERS 可增加独立 CPU scorer 和事件循环，比如 4→8→16；
同时也增加内存带宽和临时内存需求，必须看 semantic wait 和 generation 延迟，不要直接改成 64。
`semantic_device=npu` 在当前配置和 worker 中明确拒绝，改 YAML 不能启用 NPU scorer。
如 CPU 确为主要瓶颈，下一步才是实现共享/分批 NPU scorer 或服务端计算，避免 16 卡各复制完整 embedding。

## 4. prefix cache 关闭，而且树内没有缓存路由亲和

`generate_from_prefix()` 将 `prompt_ids + prefix_ids` 作为新请求发给 vLLM。
`enable_prefix_caching=False` 时，这些 token 要重新 prefill；复用 prefix token 不等于复用 KV 或线性注意力状态。
所以 ROSE 即使少 decode 一部分 token，也可能增加 prefill 成本。

当前 request_id 为 `rose-{uid}-{trajectory_id}`。默认 router 用完整 request_id 做 sticky routing，
每个 leaf 都换 ID，可能落到不同副本。仅打开 prefix cache 不能保证命中 parent cache。
如后端支持，应使用 tree 级 routing key（例如对同一树复用 `rose-{uid}`）或 prefix-aware router；
LLMServerClient 默认会为送入 vLLM 的实际 request 另外生成 UUID，因此路由 ID 与引擎 request ID 可以区分。
但 tree pinning 也可能放大尾部负载不均，应比较命中率与每副本 running 数。

Qwen3.5 是 hybrid attention，所需缓存同时涉及线性状态；不能假设普通 Transformer 的 APC 方案完全适用。
仓库自己的 Qwen3.5 Ascend FSDP2 smoke 脚本同样关闭 prefix cache。
需要核对实际安装的 vllm-ascend commit（脚本注释仅写出短 commit，不代表运行环境一定一致），
确认支持该模型的状态缓存和 branching 后再打开，并校验生成正确性及 `num_cached_tokens`。
本次保留默认 False，没有未经目标后端验证就强制开启。

## 5. eager 与推理 batching

原 ROSE 脚本 `enforce_eager=True` 禁用图执行，是逐 token decode 的重要候选瓶颈。
仓库的 Qwen3.5 FSDP2 NPU smoke 脚本使用 False，因此值得优先 A/B：

```bash
FILTER_GROUPS=False ROLLOUT_ENFORCE_EAGER=False \
ROLLOUT_DISABLE_LOG_STATS=False \
bash run_rose_4096.sh trainer.total_training_steps=2
```

比较预热后的 step，记录图捕获额外启动时间、NPU 峰值内存、生成长度和奖励。
目标版本图模式的可用性仍需 NPU smoke test；出错回退 True。

`max_num_batched_tokens=5120` 是每引擎每次调度的 token budget，
并不是一条请求生成总共最多 5120 token，也不是请求并发数。
当前大约 16 条 decode 请求远低于 5120，所以单独把它调大不会自动创造更多 decode 并发。
有大量长 prefix prefill 时，再比较 8192/16384，观察 decode 是否被 prefill 挤占及是否 OOM。
`max_num_seqs` 原配置默认 256，远高于 ROSE 当前平均每副本在途数约 16；
这里没有发现设成 1/4 的人工并发上限。把它增为 1024 不会创造新的树间并发。

## 6. 训练端：CPU offload、micro-batch 与梯度同步

默认每步 128×8=1024 条 leaf，mini-batch=32×8=256 条；DP=16、SP=1 时每卡每次优化器更新 16 条。
micro-batch=1，因此每卡每次更新做 16 次 forward/backward，一步 4 次 optimizer update。
`grad_sync_every_micro_batch=True` 使每次 backward 都同步梯度，即每个 optimizer update 有 16 次同步。

但不能直接改 False：FSDP2 延迟同步会保留更大的未分片梯度，9B 的 BF16/FP32 全量梯度约 18/36 GB，
还要与激活、参数和通信缓冲共存；当前开启 CPUOffloadPolicy，累积行为也需要验证。
该选项是分支中之前专门加的修复，应先考虑：

1. 保持逐 micro-batch 同步，训练 micro-batch 1→2，推理 logprob/ref micro-batch 1→2。
   批量增加后看内存和 `timing_s/update_actor`、`timing_s/old_log_prob`、`timing_s/ref`。
2. 若 offload 开销明显，试 `ACTOR_OFFLOAD_POLICY=False`，同时保持阶段级 param/optimizer offload=True。
   当前 `transformer_impl.py` 中 CPUOffloadPolicy=True 会将内部 `_is_offload_param/_optimizer` 设为 False，
   走层级 CPUOffloadPolicy；关闭后才能转为现有阶段级 offload。两套机制不是简单叠加三倍搬运。
3. 只有显存和梯度正确性验证都通过，再试减少梯度同步频率、减少阶段级 optimizer/param offload。

初步实验命令（分别独立从原配置开始）：

```bash
FILTER_GROUPS=False PPO_MICRO_BATCH_SIZE_PER_GPU=2 \
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 REF_LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=2 \
bash run_rose_4096.sh trainer.total_training_steps=2

FILTER_GROUPS=False ACTOR_OFFLOAD_POLICY=False \
bash run_rose_4096.sh trainer.total_training_steps=2
```

Qwen3.5 的 NPU packed sequence 需要按当前 backend 验证；仓库已经有部分 packed 支持实现，
所以既不能断言完全不支持，也不能因为普通 Qwen3 可以就直接打开。
当前 micro-batch=1 时不会为了同一 micro-batch 其他样本而 padding 到最长长度，
因此仅从 `use_remove_padding=False` 推出大量 batch padding 浪费也不成立。
`PPO_MAX_TOKEN_LEN_PER_GPU=5120` 在 `use_dynamic_bsz=False` 时不是决定 micro-batch 大小的开关。

`actor.calculate_entropy=False` 只控制 actor update；trainer 的 `_compute_old_log_prob()` 仍设置
calculate_entropy=True 统计 entropy，而且 no-remove-padding 分支直接做全 logits entropy。
如果 old_log_prob 占比高，可进一步提供关闭该诊断计算的选项；本次没有全局改变 trainer 行为。
跳过 old logprob 重算的 bypass_mode 已有框架路径，但会改变训练/推理概率差异处理，属于算法/数值策略实验，
不能把简单复用 rollout logprob 当作零风险省时优化。关闭 KL、减少 n/top-K/response 长度同理。

## 7. 动态采样的额外放大

当前过滤是完整树的 8 条 reward 全相等就丢弃，包括全 0 和全 1。
ROSE 共享 prefix，leaf 的正确性可能比独立 GRPO 更相关，因此 mixed-reward 保留率可能更低；
这是推断，需要当前数据验证，不能用总训练时长反推为已测事实。

`ReplayBuffer.sample()` 在样本不足时每过滤 k 棵树积累 2k 个 refill credit，
同时用 max_inflight_gen_batches×128 限制 pending/running。达到 128 棵有效树后停止新增，
但仍要等已经在途的全部树完成，最后丢弃有效盈余树。
所以“关采样 30h、开启 60h”与额外生成/排队成本一致，但无法据此证明保留率恰好 50%。

要看 `training/filter_groups/evicted_samples`、`training/filter_groups/discarded_surplus_samples`、
`training/rollout_failure/evicted_samples`。
保留率最好按所有提交树统计，而当前 rose/* 指标只来自最终训练选择的 leaf，不能代表丢弃树。

增大 max_inflight_gen_batches 会扩大 refill 阶段并发容量，不会把初始提交自动从 128 改成 256；
并且可能增加最后的 drain 和盈余丢弃，不建议盲目设成 4/8。
更进一步的工程优化是逐棵 reward 完成就精确补缺口、减少 2k 过生成，
或支持按树原子取消盈余请求；后者必须保证没有 sibling 在清理后继续写 TQ、不能跨权重版本，不能简单删除等待逻辑。

全同 reward 的树在当前 binary reward/tree-value/calibration 实现里 advantage 为 0，
但是还可能参与 KL 和 batch normalization。关闭动态过滤改变训练样本分布，
应比较达到同一验证精度的总耗时，不能只比较每步速度。

## 8. top-K 后端开销与一个需要确认的输出模式

训练每条新 continuation 请求 logprobs=20，需要额外 top-K selection、host 结果构造和 Python packing。
GRPO 通常只要求 sampled logprob，不能把这个差异当作相同算力工作量。
当前 server 最后压成 ndarray，worker 消费后删除；没有发现把 dense top-K 长期存进训练 batch 的问题。

还有一项可进一步减少的冗余：最后一条 leaf 生成后不会再选择下一条 pivot，
但当前仍请求 top-20 并计算语义熵。如果只保留 sampled-token logprob、跳过最后一条的 top-K/score，
不会改变之前已经决定的树结构和 advantage，可减少至多 1/8 的此类工作（不是总训练时间的 1/8）。
实现时应调整 generate helper 对可选 top-K 的校验和指标含义；当前补丁没有静默省掉这些诊断字段。

另外，server 用 `SamplingParams(...)` 后遍历 `engine.generate()` 的所有输出，只保留 final_res，
没有显式指定 output_kind。应检查实际 vLLM 0.18.0 的默认值：如果是 CUMULATIVE，长响应的 token/logprob
累计结果可能被反复构造/传送，top-K 会放大 host 开销。可试 `RequestOutputKind.FINAL_ONLY` 和
token-in/token-out 场景的 `detokenize=False`，并验证 stop、abort/pause、logprobs 和 top-K 完整性。
这些改动不是消除设备侧 top-K 计算。

本地没有安装 vLLM，无法验证指定版本内部行为，因此这项列为候选，未贸然修改共享 server。
如后端性能仍差，建议测四组独立生成：sampled logprob、top-20、top-20+FINAL_ONLY、
top-20+FINAL_ONLY+CPU scorer，以新生成 token/s 比较，定位是 engine、输出构造还是 scorer。

## 8.1 reward 会造成整棵树后的同步尾部

当前 `_run_prompt()` 生成完 8 条 leaf、finalize_tree 后，才并发执行全部 leaf 的 reward/postprocess。
reward 本身不参与下一条 pivot 选择，可以进一步提前启动每条 leaf 的 `_compute_score()`，
让规则判题与后续 continuation 重叠；最终仍须等树全部完成并校验后再写入 metadata/TQ，
保持原来的失败处理和整棵树 terminal 状态。当前代码没有做到这部分流水化。

脚本指向外部 `${XYI_DIR}/verify_choice_answer_new_v4.py`，仓库没有同路径文件，
所以不能确认当前生产 reward 实现耗时。仓库 `verify_v4.py` 只是相关实现：
它每个 reward actor 创建最多 4 个 spawn 子进程，16 个 reward worker 可产生最多 64 个判题子进程，
若生产文件相同，应检查与 scorer 的 CPU 争用、SymPy 超时和进程冷启动，而不是再盲目增加 reward worker。
规则 reward 通过异步 worker 执行，耗时通常包含在 gen 等待里；`timing_s/reward` 缺失/很小不代表判题免费。

## 9. 验证、保存与日志

save_freq=4、test_freq=6，checkpoint 保存 model+optimizer+extra，且验证包含两个文件。
若训练共约 33 步，就大约 9 次 checkpoint 和 6 次验证（包括最后一步；实际步数取决于过滤后数据推进）。
这些操作可能对总墙钟有明显影响，先看 timing_s/save_checkpoint 和 timing_s/testing。
纯性能实验可用 `SAVE_FREQ=-1 VAL_FREQ=-1`，正式运行恢复所需的验证/容灾频率。

每步还 dump 全部 1024 条生成结果。当前 `_compute_metrics()` 在 `_log_rollout_data()` 前执行，
且 timing_s/step 在 dump 前结束，所以 dump 的取数和 decode 时间可能没有进入当步 timing_s 指标。
务必用实际 step 日志时间差/完整进程墙钟补充；性能实验可传 `trainer.rollout_data_dir=null`
和 `trainer.validation_data_dir=null`，避免拿隐藏的 dump 时间误判 NPU 性能。

脚本中 training failure 后还有 `sleep 3h`。失败任务的调度器总时长会多出三小时，
但这不能解释成功训练中稳定 step 变慢。环境安装、模型复制和 embedding 准备也应单独计入启动时间。
脚本复制到 `/cache/algorithm` 后未显式 cd 到该目录，最终 `python -m` 用哪个源码取决于启动 cwd/PYTHONPATH/安装方式，
部署时务必打印 `verl.__file__`、ROSE module 的 `__file__`，确认确实运行更新后的分支代码。

## 10. 建议实验顺序和判定标准

每组保持数据、种子、n、长度、reward、epsilon、alpha 一致；首先用固定权重微基准排查，
再用 1～2 个训练 step 验证主要改善，只有胜出配置才投入多个稳定 step 做中位数比较。用独立 experiment_name/default_local_dir，防止自动恢复到别的实验。
先关闭动态采样定位 30h 的底座开销，再恢复过滤定位 60h 的额外成本。

| 顺序 | 从基线单独改变 | 主要判据 |
| --- | --- | --- |
| A | 当前补丁；过滤关闭；开启引擎统计 | semantic score/wait、gen、实际每卡利用率 |
| B | enforce_eager=False | decode 新 token/s、图捕获成本和内存 |
| C | agent workers 4→8→16，embedding 本地化 | CPU queue 减少是否转为更快 rollout |
| D | train_batch 128→256；必要时 512 | 新 token/s、尾部比例、每 optimizer update 的时间 |
| E | TP=1/2/4 | 全 16 卡总吞吐、prefill/decode、显存、每副本并发 |
| F | micro-batch 1→2，再独立关闭层级 offload | old_log_prob/ref/update_actor、HCCL 与 host copy |
| G | 后端确认后 APC + tree affinity | cached tokens、branch prefill、尾部负载 |
| H | 恢复动态采样 | 有效树/s、保留率、失败/盈余丢弃、达到目标精度的时间 |

首轮采集建议：

```bash
FILTER_GROUPS=False ROLLOUT_DISABLE_LOG_STATS=False SAVE_FREQ=-1 VAL_FREQ=-1 \
bash run_rose_4096.sh \
  trainer.total_training_steps=2 \
  trainer.rollout_data_dir=null trainer.validation_data_dir=null
```

这会真实训练；沿用服务器已有数据、模型、Ray 环境变量。不要与另一个占用同一 16 卡的训练同时运行。
脚本现在支持末尾 Hydra 覆盖参数，原来没有转发 `$@`，直接在 bash 命令后追加配置不会生效。

需要保留的指标：timing_s/gen、old_log_prob、ref、adv、update_actor、update_weights、testing、save_checkpoint；
response_length/mean/max、rose/new_generated_tokens、prefix_reuse_tokens、root_restart_ratio；
semantic score/wait；每副本 running/waiting、generation/prompt token/s、cache 使用量/抢占/命中；
两台机器所有 16 张卡的利用率/内存和 CPU 负载。
当前 throughput 的全序列 token 数包含复用 prefix，不能替代真实 decode 新 token/s。

低开销 NPU trace 可按仓库 `docs/ascend_tutorial/zh/dev_guide/performance/ascend_profiling.rst`，
仅采集一个稳定 step（例如 global_profiler.steps=[5]）和两台节点各一个 rank（例如 [0,8]），
actor 与 rollout 开启 discrete，观察 HCCL、Host→Device copy、prefill/decode 和 kernel 间空隙。
观察到所有卡忙仅说明资源占用，仍需结合 token/s；观察到只有部分卡忙则检查 replica 创建/路由/尾部。

## 本次修改与本地验证

- ROSE scorer 脱离事件循环；每 actor 一个打分任务，新增队列等待指标。
- pivot 向量化，保持非有限值处理与稳定 tie-break。
- 启动脚本性能项环境变量化、转发 `$@`；ROSE 默认图执行、8 workers、HCCL_BUFFSIZE=64，
  其余训练/算法项保留原值。三个 ROSE 入口的 max_num_seqs 都是 256。
- 新增实际 embedding 的 CPU scorer 微基准入口。
- 原始 ROSE CPU 测试：40 passed；修改后含新 benchmark 调度测试共 43 passed，包含并发/非有限值回归测试。
- 相邻 router 测试合跑结果为 46 passed、16 个 setup error；错误发生在 Ray 初始化，
  macOS 沙箱拒绝 psutil/sysctl 枚举进程，没有执行到这些用例的断言。这不是 router 回归通过的证据。
- Ruff、git diff --check、bash -n 通过；用不执行训练的参数捕获验证了脚本默认值、环境变量覆盖和末尾 Hydra 参数转发。
- 补充验证：ROSE 与 ReplayBuffer CPU 用例合跑为 51 passed、38 setup errors；
  后者同样在 TransferQueue 初始化 Ray 时因 macOS sysctl 权限失败，不能声称 TQ 集成验证通过。
  本轮检查了四份启动脚本的语法及参数捕获，未实际执行其中的安装、拷贝或训练命令。
- 微基准入口用临时 embedding 表完成 smoke test，不同 chunk 结果一致。
- 实机吞吐、NPU 内存和训练质量仍需以上对照实验验证。
