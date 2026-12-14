'''对应真实文件：vllm/v1/worker/gpu/attn_utils.py（:140 起）'''
"""get_kv_cache_spec：逐层问模型的 Attention 模块"你要什么样的 KV"。

读的是模型结构（模块对象＋配置），不是权重数值——所以 load_model
必须先跑完（没有模型就没有 Attention 实例可问）。NPU 例子走全程。
"""


def get_kv_cache_spec(vllm_config) -> dict:
    '''真实 :140-158。NPU 例：GLM-5.3（sparse MLA）＋HiSparse'''

    # ══ 例：NPUWorker 链上走到这里（vllm_config.hisparse_config 非 None）══
    #
    # 模型已加载（NPUWorker._init_executor 里 wrapper.load_model() 先跑），
    # get_layers_from_vllm_config 取出全部 Attention 模块实例：
    #
    #   attn_layers = {
    #     "model.layers.0.self_attn": Attention(模块实例),
    #     "model.layers.1.self_attn": Attention(模块实例),
    #     ...
    #   }

    kv_cache_spec = {}
    # for layer_name, attn_module in attn_layers.items():
    for layer_name, attn_module in _example_glm53_layers(vllm_config).items():
        # KV 共享层跳过（用目标层的池子，不单独要规格）
        # if attn_module.kv_sharing_target_layer_name: continue

        # 问每层要规格——来自模块属性＋attention_config，不碰权重数值：
        # block_size、kv dtype、头数、页形状
        spec = attn_module.get_kv_cache_spec(vllm_config)
        # customize_attention_spec(后端名, spec)  ← 按后端微调
        kv_cache_spec[layer_name] = spec

    # ══ HiSparse 派生（hisparse_config 非 None 时）══
    if vllm_config.attention_config.hisparse_config is not None:
        '''resolve_hisparse_specs：字符串手术——每层 MLA 的规格克隆出
        派生实例（f"{layer}.hisparse_hot" / f"{layer}.hisparse_resident"），
        加上 host 池规格 → 四组雏形就在这里诞生'''
        kv_cache_spec = _resolve_hisparse_specs(vllm_config, kv_cache_spec)

    # 返回：{层名 → KVCacheSpec}，NPU 例（GLM-5.3, block=128）：
    #   {
    #     "model.layers.0.self_attn":                          MLA 规格本体（indexer 池）,
    #     "model.layers.0.self_attn.hisparse_hot":             热区规格（768 行/请求）,
    #     "model.layers.0.self_attn.hisparse_resident":        驻留页规格,
    #     "_hisparse_source":                                   host 母本池规格,
    #     ...
    #   }
    return kv_cache_spec


def _example_glm53_layers(vllm_config):
    '''示意：真实是 get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
    从已加载的 model 对象里取。这里返回假实例供教学走读'''
    class _ExampleAttn:
        def __init__(self, backend):
            self.backend = backend

        def get_kv_cache_spec(self, vllm_config):
            return {"backend": self.backend, "block_size": 128, "kv_dtype": "bf16"}

    return {
        f"model.layers.{i}.self_attn": _ExampleAttn("AscendHiSparseImpl")
        for i in range(2)
    }


def _resolve_hisparse_specs(vllm_config, kv_cache_spec):
    '''示意：真实在 layout.py/_partition_hisparse_specs——把每层规格
    克隆成 .hisparse_hot/.hisparse_resident 派生实例＋host 池'''
    derived = dict(kv_cache_spec)
    for layer_name in list(kv_cache_spec):
        base = kv_cache_spec[layer_name]
        derived[f"{layer_name}.hisparse_hot"] = dict(base, region="hot")
        derived[f"{layer_name}.hisparse_resident"] = dict(base, region="resident")
    derived["_hisparse_source"] = {"region": "host", "host_resident": True}
    return derived
