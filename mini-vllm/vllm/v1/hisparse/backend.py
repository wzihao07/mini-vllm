'''对应真实文件：vllm/v1/hisparse/backend.py（140 行全文的骨架版）'''
"""HiSparseBackend：设备操作钩子的基类（真实 docstring 原话：
"Device operations used by the common HiSparse runtime and connector."）。

GPU 参考实现是同文件的 CUDAHiSparseBackend；Ascend 侧在
vllm_ascend/hisparse/backend.py 的 AscendHiSparseBackend 子类化它。
挂载点：Platform.get_hisparse_backend_cls()。
"""


class HiSparseBackend:
    supports_shared_host_pool = False
    stats_dtype = torch.uint64

    def check_available(self) -> None:
        '''真实调用方：平台初始化期（backend 类解析后）'''
        raise NotImplementedError

    def pin_tensor(self, tensor) -> None:
        '''把 host 池张量钉住（DMA 可达）——真实调用方：host 池注册期'''
        raise NotImplementedError

    def unpin_tensor(self, tensor) -> None: ...

    def create_cache_ops(self, runtime: HiSparseRuntime):
        '''造干活者的算子集（resolver 工作区等），leader 分配、follower 共享'''
        raise NotImplementedError

    def validate_kv_cache_config(self, kv_cache_config) -> None:
        '''分配/钉住前校验——真实调用方 EngineCore 出图纸后（validate_kv_cache_config）'''

    def prepare_kv_cache_views(self, kv_cache_config, kv_caches, forward_context) -> None:
        '''绑定前适配设备视图——真实调用方 binding.py 绑定期；一次性钩子'''

    def create_ipc_event(self) -> Any:  # 真实调用方：多进程共享 host 池握手
        ...
    def export_event(self, event) -> Any: ...
    def import_event(self, device, handle) -> Any: ...

    def gather_resident_rows(self, source, destination, row_ids) -> None:
        # 真实调用方：prefill 暂存 ensure_gpu_sources（D2D 搬运驻留行）
        '''把驻留行拷进暂存区，不改负载格式（Core 已给出通用实现）'''
        ...

    def is_current_stream_capturing(self) -> bool:
        '''图捕获期间跳过易碎操作（set_request_state_indices 靠它）'''
        raise NotImplementedError

    def swap_blocks_batch(self, src, dst, sizes) -> None:
        # 真实调用方：kvworker host 块 DMA（swap 通道）
        '''在当前流上排 device↔host 的批量拷贝'''
        raise NotImplementedError


class CUDAHiSparseBackend(HiSparseBackend):
    '''GPU 参考实现（同文件 :82 起）——Ascend 版见 vllm_ascend/hisparse/backend.py'''
