# NPU 例子：get_kv_cache_specs 的一生（GLM-5.3 ＋ HiSparse，多卡 TP=4）

> 部署：4 卡 NPU、GLM-5.3 sparse MLA、block=128、热区 6 块/请求（768 行）。
> 全链 NPU 视角，每步标真实锚点。

## 完整调用链（点符号可跳）

```
EngineCore._initialize_kv_caches（core.py）
 └ self.model_executor.get_kv_cache_specs()              ← abstract.py:213
    │ collective_rpc("get_kv_cache_spec")——多卡：广播到 4 个 worker
    ▼
  WorkerProc.worker_busy_loop 收到消息                      ← multiproc_executor.py
    └ _execute_worker_rpc → getattr(self.worker, ...)    ← WorkerWrapperBase
       └ wrapper.__getattr__("get_kv_cache_spec")        ← worker_base.py:392
          │ wrapper 类上没有这个方法（裸类）→ 兜底转发
          ▼
        NPUWorker.get_kv_cache_spec                      ← worker.py（继承 WorkerBase:106）
           │ 薄壳一行
           ▼
           self.model_runner.get_kv_cache_spec()         ← NPUModelRunner:427 覆写
              │
              ▼
              attn_utils.get_kv_cache_spec(vllm_config)  ← 本目录 attn_utils.py:140 ★实现本体
```

## 实现本体（attn_utils.py:140）——NPU 例走一遍

模型已加载（`NPUWorker._init_executor` 里 `wrapper.load_model()` 先跑，
每层一个 Attention 模块、后端是 `AscendHiSparseImpl`）。

**第一段：逐层问规格**

```python
for layer_name, attn_module in attn_layers.items():
    spec = attn_module.get_kv_cache_spec(vllm_config)
    kv_cache_spec[layer_name] = spec
```

每层答："我要 block_size=128、bf16、这些头这些维"——来自**模块属性＋
attention_config**，不碰权重数值。

**第二段：HiSparse 派生（hisparse_config 非 None 时）**

```python
kv_cache_spec = resolve_hisparse_specs(vllm_config, kv_cache_spec, attn_layers)
```

字符串手术：每层规格克隆出派生实例＋host 池——**四组雏形在这里诞生**：

```python
{
    "model.layers.0.self_attn":                     MLA 本体（indexer 池规格）,
    "model.layers.0.self_attn.hisparse_hot":        热区规格（768 行/请求）,
    "model.layers.0.self_attn.hisparse_resident":   驻留页规格,
    "_hisparse_source":                              host 母本池规格,
    ...每层同理...
}
```

## 去向（出图纸的第一步）

这份规格是 `get_kv_cache_configs` 的三入参之一：

```
① kv_cache_specs（本例产物——"每层要什么"）
② available_memory（profile 遍量——"每 worker 剩多少"）
③ global_kv_cache_groups（跨 worker 合并分组——"谁跟谁一组"）
          ▼
get_kv_cache_configs: 分组 → 定容 → 收敛 → KVCacheConfig 图纸
```

## 为什么这个时序

| 前置 | 为什么必须在它前面 |
|---|---|
| load_model | 没有模型就没有 Attention 模块实例可问 |
| NPUPlatform 钩子 | hisparse_config 的自动填充（__post_init）决定第二段跑不跑 |

| 后继 | 为什么依赖它 |
|---|---|
| profile 遍（占位配置） | 占位配置的形状来自本例规格（每层什么规格才知道占多少） |
| 定容＋施工 | 图纸的分组输入就是规格 |
