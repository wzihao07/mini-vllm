# mini-vllm —— vLLM + vLLM-Ascend 的缩小版教学实现

**这是什么**：vLLM（含 HiSparse 稀疏卸载）和 vLLM-Ascend 的"麻雀"复刻。类名、函数名、属性名与真实仓**一致**，逻辑大幅简化——**不能运行**，但完整呈现各模块的功能、归属关系和调用链。

**基准版本**（名字与结构对齐这两个快照）：
- vllm 主仓：`v0.34.0`
- vllm-ascend：`hisparse-fused-lim-copy-sfa-fix` 分支（含融合算子胶水）

**跳转约定**：跨文件交接处一律写成**真实的 import＋调用**——点函数名/类名即可跳转到下一环（如 main 里的 `ServeSubcommand().cmd(args)` 点 `cmd` 直达 serve.py）。辅助注释里另有 `→ 路径 :: 符号` 链指针标去向。顺着调用链读＝请求的一生。

**简化原则**：删掉了错误处理、分布式细节、性能优化、全部记账分支；保留了 ①类结构与属性 ②方法签名 ③调用链 ④关键分支的三态语义。每个文件头部标注它对应的真实文件路径。

## 怎么读（推荐顺序＝一个请求的一生）

1. **启动故事**：`vllm/entrypoints/`（从命令行到引擎）→ `vllm/config/vllm.py`（配置装配）→ `vllm/v1/engine/core.py`（EngineCore 拉起调度器和 worker、出 KV 图纸）
2. **KV 四组的诞生**：`vllm/v1/core/kv_cache_planning.py`（分组/定容/编排）→ `vllm/v1/core/block_pool.py`（块池，null=0）
3. **worker 施工**：`vllm/v1/worker/gpu/model_runner.py`（两遍跑 initialize_kv_cache）→ `vllm/v1/worker/gpu/block_table.py`（块表收集，残留的来源）
4. **HiSparse 登场**：`vllm/v1/hisparse/`（runtime/binding/layout——四组绑定、dg、三本账契约）
5. **每步循环**：`vllm/v1/core/sched/scheduler.py`（排批＋发块＋connector 钩子）→ `vllm/distributed/kv_transfer/kv_connector/v1/hisparse/`（scheduler/worker 两侧的传话插件）→ `vllm/v1/core/hisparse/coordinator.py`（驻留三阶段状态机）
6. **decode 读路径**：`vllm_ascend/attention/indexer.py`（topk_selector 钩子）→ `sfa_hisparse.py`（swap_in 分支路由）→ `vllm_ascend/hisparse/cache_ops.py`（resolver 三级查找）

> 注：**融合算子胶水（`fused_ops.py` 的 LIM/Copy-SFA 适配）不在本仓**——那是挂起中的独立任务，本仓只呈现 HiSparse 的既有主干（resolver 路径）。

## 术语速查（首现释义）

- **HiSparse**：混合稀疏卸载——历史 KV 放 host 内存（内存条），decode 时只把 top-k 选中的行搬回显存
- **四组**：source（host 全量母本池）/ resident（显存驻留页）/ hot（显存每请求热区）/ indexer（永不卸载的打分缓存）
- **state row**：请求的持久状态行号（热区、dg、三本账挂在它身上），区别于每步重排的 batch 行
- **dg**：`device_global_indices`，"内容→槽"反查表：热区第 s 槽当前缓存内容对应的全局行号
- **全局行号**：token 的 KV 在 source 池的绝对行坐标（`source_block_table 值 × 128 + 页内偏移`）
- **三级查找**：驻留页直读 → 热区槽 → host 搬运（resolver/LIM 对每个 top-k token 依次试）

## 文件 ↔ 真实仓映射

| 本文件 | 真实路径（vllm 主仓 / vllm-ascend） |
|---|---|
| vllm/entrypoints/cli/main.py | vllm/entrypoints/cli/main.py |
| vllm/entrypoints/openai/api_server.py | vllm/entrypoints/openai/api_server.py |
| vllm/entrypoints/openai/serving_chat.py | vllm/entrypoints/openai/serving_chat.py |
| vllm/entrypoints/cli/serve.py | vllm/entrypoints/cli/serve.py（ServeSubcommand/cmd_init） |
| vllm/entrypoints/common/cli_args.py | vllm/entrypoints/common/cli_args.py（make_arg_parser，:432） |
| vllm/entrypoints/launchers/api_server/entry.py | vllm/entrypoints/launchers/api_server/entry.py |
| vllm/entrypoints/llm.py | vllm/entrypoints/llm.py（LLM，:62） |
| vllm/config/vllm.py | vllm/config/vllm.py（VllmConfig＋子配置合述） |
| vllm/v1/engine/async_llm.py | vllm/v1/engine/async_llm.py（AsyncLLM） |
| vllm/v1/engine/core_client.py | vllm/v1/engine/core_client.py（客户端家族＋工厂） |
| vllm/v1/engine/core.py | vllm/v1/engine/core.py（EngineCore＋EngineCoreProc(ZMQ 子类)；DP/Actor 变体略） |
| vllm/v1/engine/llm_engine.py | vllm/v1/engine/llm_engine.py |
| vllm/v1/executor/abstract.py | vllm/v1/executor/abstract.py（Executor 基类） |
| vllm/v1/executor/uniproc_executor.py | vllm/v1/executor/uniproc_executor.py（UniProcExecutor） |
| vllm/v1/executor/multiproc_executor.py | vllm/v1/executor/multiproc_executor.py（MultiprocExecutor/WorkerProc；ray_executor_v2 多机） |
| vllm/v1/worker/worker_base.py | vllm/v1/worker/worker_base.py（WorkerBase＋WorkerWrapperBase） |
| vllm/v1/worker/gpu_worker.py | vllm/v1/worker/gpu_worker.py（Worker） |
| vllm/v1/core/sched/scheduler.py | vllm/v1/core/sched/scheduler.py |
| vllm/v1/core/kv_cache_manager.py | vllm/v1/core/kv_cache_manager.py |
| vllm/v1/core/single_type_kv_cache_manager.py | vllm/v1/core/single_type_kv_cache_manager.py |
| vllm/v1/core/block_pool.py | vllm/v1/core/block_pool.py |
| vllm/v1/core/kv_cache_planning.py | vllm/v1/core/kv_cache_planning.py |
| vllm/v1/core/hisparse/coordinator.py | vllm/v1/hisparse/coordinator.py（调度器侧，路径在 core 下为叙事归组） |
| vllm/v1/worker/gpu/model_runner.py | vllm/v1/worker/gpu/model_runner.py（GPUModelRunner） |
| vllm/v1/worker/gpu/block_table.py | vllm/v1/worker/gpu/block_table.py |
| vllm/v1/hisparse/runtime.py | vllm/v1/hisparse/runtime.py |
| vllm/v1/hisparse/binding.py | vllm/v1/hisparse/binding.py |
| vllm/v1/hisparse/layout.py | vllm/v1/hisparse/layout.py |
| vllm/v1/hisparse/index_group.py | vllm/v1/attention/backends/mla/index_group.py（模型侧组） |
| vllm/v1/hisparse/backend.py | vllm/v1/hisparse/backend.py |
| vllm/distributed/kv_transfer/kv_connector/v1/hisparse/connector.py | 同路径（scheduler 侧） |
| vllm/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py | 同路径（worker 侧） |
| vllm_ascend/platform.py | vllm_ascend/platform.py |
| vllm_ascend/hisparse/backend.py | vllm_ascend/hisparse/backend.py |
| vllm_ascend/hisparse/cache_ops.py | vllm_ascend/hisparse/cache_ops.py |
| vllm_ascend/attention/indexer.py | vllm_ascend/attention/indexer.py |
| vllm_ascend/attention/sfa_hisparse.py | vllm_ascend/attention/sfa_hisparse.py |
| vllm_ascend/worker/v2/model_runner.py | vllm_ascend/worker/v2/model_runner.py |
| vllm_ascend/worker/v2/attn_utils.py | vllm/v1/worker/gpu/attn_utils.py（get_kv_cache_spec:140——逐层问规格＋HiSparse 派生） |
| vllm_ascend/worker/worker.py | vllm_ascend/worker/worker.py（NPUWorker:179——插件注入落点） |

## 与学习文档的关系

`~/hisparse-study/hisparse-skeleton.md`（骨架故事版）和 `hisparse-flow-tour.md`（七站深读）讲**叙事**；本仓给**代码形态**——三者的函数名可互相对上。
