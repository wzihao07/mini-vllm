'''对应真实文件：vllm_ascend/platform.py（:234 起）'''
"""NPUPlatform：Ascend 的平台插件。Core 的两个钩子在这里被覆写。"""


class NPUPlatform(Platform):
    '''钩子①：KV 图纸 builder 类名——真实调用方 Core kv_cache_planning（反射解析后实例化）'''
    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config) -> str:
        return "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"

    '''钩子②：HiSparse 设备算子提供者类名——真实调用方 Core hisparse/runtime（消费后调 create_cache_ops）'''
    @classmethod
    def get_hisparse_backend_cls(cls) -> str:
        from vllm_ascend.hisparse.host_pool import share_host_pool_for_planning

        if share_host_pool_for_planning.get():
            return "vllm_ascend.hisparse.backend.AscendSharedHostHiSparseBackend"
        '''→ vllm_ascend/hisparse/backend.py :: AscendHiSparseBackend'''
        return "vllm_ascend.hisparse.backend.AscendHiSparseBackend"

    @staticmethod
    def _resolve_worker_cls(vllm_config) -> None:
        '''真实 platform.py:1758-1766（启动钩子）：worker_cls=="auto" 时
        改写成硬件画像的 default_worker_cls（hardware_profile.py:422
        ＝ "vllm_ascend.worker.worker.NPUWorker"）——插件注入的第一级'''
        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm_ascend.worker.worker.NPUWorker"
