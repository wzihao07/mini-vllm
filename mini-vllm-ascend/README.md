# mini-vllm-ascend

**vllm-ascend 插件纵深教学仓：以 HiSparse（host-resident 稀疏 MLA）为贯穿例。**

姊妹仓 [mini-vllm](../mini-vllm) 讲 Core 引擎链（请求 → EngineCore → Executor → Worker → 前向）；
本仓讲**插件侧纵深**——vllm-ascend 怎把 HiSparse 这个 host 驻留方案在 NPU 上落地：
插件卡注册 → indexer 选 top-k → 绑定期施工 → resolver 三级查找 → SFA 注意力 → host 池 DMA。

## 老规矩（本仓铁律）

1. **每个文件先读真实源码再写**（基准：vllm-ascend 分支 `hisparse-fused-lim-copy-sfa-fix`，
   含 PR #20926 及后续演进；Core 对照基准 vllm v0.34.0）
2. 类/函数/属性名**符号级对齐**真实仓，行号注释指向真实文件
3. 跨文件交接＝真实 import＋调用（点符号可跳转）
4. 全程 NPU 叙事（HCCL / ACLGraph / AscendC / SDMA）
5. **边界**：含融合算子胶水（`hisparse/fused_ops.py`——native 调用位＋mock
   双路径，**不含** `csrc/` 内核实现本身）；不含 pcp 之外的分布式细节

## 文件 ↔ 真实仓映射表

| mini 路径 | 真实路径（vllm_ascend/） | 真实体量 | 讲什么 |
|---|---|---|---|
| platform.py | platform.py（:307 挂载点） | 2469 行 | 插件怎么被 Core 发现（get_hisparse_backend_cls） |
| hisparse/backend.py | hisparse/backend.py | 273 行 | 插件卡：子类化 Core HiSparseBackend＋模块级工厂 |
| core/kv_cache_interface.py | core/kv_cache_interface.py | 557 行 | Ascend 侧 spec（MLA 本体＋indexer 池＋tail 池） |
| attention/indexer.py | attention/indexer.py | 1939 行 | top-k 诞生：QLI 元数据三件套＋indexer cache/backend |
| hisparse/binding.py | hisparse/binding.py | 252 行 | 绑定期：slab 对齐＋indexer spec 校验＋C8 视图 |
| hisparse/cache_ops.py | hisparse/cache_ops.py | 566 行 | 算子集：ResolverWorkspace＋resolver＋scatter/pack/gather |
| hisparse/fused_ops.py | hisparse/fused_ops.py | 716 行 | 融合算子胶水：FusedPlan 批规划＋native/mock 双路径 |
| attention/sfa_hisparse.py | attention/sfa_hisparse.py | 913 行 | KV 写＋注意力执行（AscendHiSparseImpl） |
| hisparse/host_mirror.py | hisparse/host_mirror.py | 331 行 | eager 行级 DMA（HostMirrorConnector） |
| hisparse/c8.py | hisparse/c8.py | 87 行 | C8 量化打包＋物理索引映射 |
| hisparse/host_pool.py | hisparse/host_pool.py | 407 行 | pinned host 池＋固定映射＋MemFabric 共享区 |
| hisparse/recycled_invalidate.py | hisparse/recycled_invalidate.py | 134 行 | 回收块失效（防脏读） |
| hisparse/worker.py | hisparse/worker.py | 69 行 | 连接器 worker 半边（DMA 初始化＋页恢复） |
| hisparse/connector.py | hisparse/connector.py | 20 行 | 连接器薄壳（子类化 Core） |
| hisparse/pcp.py | hisparse/pcp.py | 185 行 | PCP 草稿路径（扩展件） |

对照（Core 侧，已在 mini-vllm）：`vllm/v1/hisparse/`（runtime/binding/coordinator/layout）。

## 阅读顺序（八站改编）

1. **platform.py** —— 插件怎么被发现：平台钩子返回 backend 类名字符串
2. **hisparse/backend.py** —— 插件卡全貌：check_available / create_cache_ops / 工作区预分配
3. **core/kv_cache_interface.py** —— Ascend 交什么规格：三个 spec 决定池怎么分
4. **attention/indexer.py** —— top-k 在哪诞生：indexer forward 选出 host 行引用
5. **hisparse/binding.py** —— 绑定期：张量视图怎么对齐、indexer 池怎么交接
6. **hisparse/cache_ops.py ＋ fused_ops.py** —— 读路径心脏：resolver 三级查找＋搬运算子集；融合算子胶水（批规划＋native/mock 分发）
7. **attention/sfa_hisparse.py ＋ host_mirror.py ＋ c8.py** —— KV 写回＋行级 DMA＋量化打包
8. **hisparse/host_pool.py ＋ recycled_invalidate.py ＋ worker.py ＋ connector.py** —— host 池账本＋回收＋连接器两半边

贯穿例子沿用讲稿：**请求 R 的第 30001 个 token T**（sparse MLA，top-k 选行，hot 768 行/请求）。

## 与 mini-vllm 的衔接点（别只从 execute_model 进）

本仓不是从 execute_model 一个口接进引擎链的——**六个岔口**，前五个在启动期（装配线），最后一个每步跑（生产线）：

| 引擎链时机（mini-vllm） | 拐进本仓的文件 | 干什么 |
|---|---|---|
| ① 平台注册（worker_cls 改写时） | platform.py `get_hisparse_backend_cls` | 报后端类名字符串 |
| ② load_model（Attention 层构造） | indexer.py `get_kv_cache_spec` | 报 indexer 池规格 |
| ③ determine_available_memory | backend.py `prepare_hisparse_workspaces` | profile 前备 scratch |
| ④ initialize_from_config（施工） | backend.py `create_cache_ops` → binding.py | 装算子集＋视图对齐＋host_pool 挂接 |
| ⑤ compile_or_warm_up（捕图） | sfa_hisparse.py `build_for_cudagraph_capture` | 捕获期确定性元数据 |
| ⑥ execute_model（每步） | host_mirror.begin_execution → indexer → cache_ops/fused_ops → sfa_hisparse → finish_forward | HiSparse 读路径全链 |

①-⑤ 装配线（跑一次），⑥ 生产线（每步跑）。⑤ 必须在 ④ 之后——绑定期定下的地址要进图。

**路线说明（2026-12-07 用户定调）**：本仓只覆盖 **HiSparse 卸载路线**。`execute_model` 里的 `d2h_retire`（:805）属于 **sparse KV offload** 体系（`distributed/kv_transfer/sparse_kv_offload/`，与 HiSparse 互斥——platform 配置期校验），HiSparse 部署下 `d2h_enabled=False` 直接空转，**不在本仓学习范围**。
