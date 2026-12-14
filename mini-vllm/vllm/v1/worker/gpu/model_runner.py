'''对应真实文件：vllm/v1/worker/gpu/model_runner.py（:206 起，2591 行的骨架版）'''
"""GPUModelRunner：worker 侧的施工队长兼前向总指挥。

真实基类是 LoRAModelRunnerMixin（:206）。启动两遍跑是它的招牌：
第一遍占位施工（minimal_config，图显存测量用，量完即拆），
第二遍按真图纸施工（张量保留）。两遍走同一个 initialize_kv_cache。
"""


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config, device):
        self.vllm_config = vllm_config
        self.device = device
        self.model = None
        '''真实文件已把大文件拆成子模块：model_states/（每步状态）、
        pool/、spec_decode/、warmup.py 等——initialize_attn_backend /
        initialize_metadata_builders / initialize_kv_cache_tensors 三个
        子步骤在 v0.34.0 已收进 initialize_kv_cache 体内或子模块'''

    def load_model(self, load_dummy_weights: bool = False, *args, model=None, **kwargs) -> None:
        ''':398 装载模型权重；Attention 层随模型构造（每层一个 Attention
        模块，经注册表拿到后端实现——Ascend 上就是 sfa_hisparse.AscendHiSparseImpl）'''
        self.model = load_weights(self.vllm_config.model_config)

    def initialize_kv_cache(self, kv_cache_config, is_profiling: bool = False, kv_cache_allocation_context=None, extensible: bool = False) -> None:
        ''':644 按图纸施工（两遍跑的同一入口）：
        第一遍（is_profiling=True）：minimal_config（每序列 1 块），
        宿主是 profile_cudagraph_memory——图捕获录的是指针，KV 池
        张量必须真实存在才能录进图；量完图池显存就拆
        （_cleanup_profiling_kv_cache）。
        第二遍：真图纸（四组＋num_blocks），张量保留。
        体内完成：块表几何解析 → attention 后端初始化（层登记，造
        HiSparseRuntime＋句柄）→ 元数据构建器 → allocate_kv_cache
        真实分配张量 → kv_transfer_group.register_kv_caches 绑定'''
        kv_caches = self._allocate_kv_cache(kv_cache_config)
        '''点 register_kv_caches 跳 → kv_connector/v1/hisparse/worker.py'''
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import get_connector_worker

        get_connector_worker().register_kv_caches(kv_caches)

    def _init_minimal_kv_cache_for_profiling(self) -> None:
        '''真实 :6173：第一遍（占位施工）的入口——按最小块数造配置：
        min_blocks = min(max_num_reqs, max_cudagraph_capture_size) or 1
        （注释原话 "the minimum number of blocks required is 1 block
        *per sequence*"），然后走同一个 initialize_kv_cache'''
        # minimal_config = builder.get_kv_cache_config_from_groups(
        #     ..., num_blocks=min_blocks)
        self.initialize_kv_cache(minimal_config, is_profiling=True)  # :6195 ★第一遍
        self.cache_config.num_gpu_blocks = minimal_config.num_blocks

    def profile_cudagraph_memory(self) -> int:
        '''真实 :6296（真实调用方 gpu_worker.py:708）：量图池显存——
        占位施工 → 真捕获一遍图 → 量显存 → 拆（:6317
        _cleanup_profiling_kv_cache）。返回估算字节数，
        determine_available_memory 从余量里再扣它'''
        with set_current_vllm_config(self.vllm_config):
            self._init_minimal_kv_cache_for_profiling()
        # ...真捕获＋量显存...
        self._cleanup_profiling_kv_cache()
        return cudagraph_memory_estimate

    def profile_run(self, randomize_inputs: bool = False) -> None:
        ''':1070 假前向：喂 dummy 批，量峰值显存（Worker.determine_available_memory 调）。
        注意：体内**不施工 KV**——_dummy_run 的 slot_mapping 填 -1
        （注释原话 "fill with -1 so concat_and_cache kernels skip the
        KV write"）、attn_metadata 默认 None（只有 force_attention 或
        FULL 图模式才建），假前向不碰真 KV 张量；量图池显存的
        占位施工在 determine_available_memory 的下一段
        （profile_cudagraph_memory）'''
        ...

    def execute_model(self, scheduler_output, intermediate_tensors=None, dummy_run: bool = False, skip_attn_for_dummy_run: bool = False, is_profile: bool = False) -> ModelRunnerOutput:
        ''':1826 每步三段：
        ①连接器开步（:2124 kv_connector.pre_forward → HiSparse 的
          start_load_kv:338 → connector_worker.start_step:407）
        ②备输入：:1672 块表 gather（BlockTables.gather_block_tables）＋注意力元数据
        ③前向：indexer 选 top-k → attention 后端（swap_in＋注意力）
        → 采样 → ModelRunnerOutput'''
        '''真实 :1672'''
        block_tables = self.block_tables.gather_block_tables(idx_mapping, num_reqs_padded)
        '''真实 :2124：连接器前向准备——包装层内部在 has_sync_kv_loads
        时立即 start_load_kv（:124，HiSparse 恒 True→start_step）'''
        self.kv_connector.pre_forward(scheduler_output, input_batch)
        '''真实 :124：sync 加载立即启动（HiSparse 场景恒走）'''
        self.kv_connector.start_load_kv(get_forward_context())
        '''图捕获前：包装层调 reset_capture_state（gpu/kv_connector.py:134）'''
        self.kv_connector.reset_capture_state()
        return ModelRunnerOutput(...)
