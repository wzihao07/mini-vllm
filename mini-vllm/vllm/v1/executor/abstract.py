'''对应真实文件：vllm/v1/executor/abstract.py（:54 起）'''
"""Executor 基类：按部署形态管理 Worker 的统一接口。

一切对 worker 的操作都走 collective_rpc——名字叫"RPC"，
单卡实现里就是直呼 driver_worker 的同名方法。
"""

from abc import ABC, abstractmethod


class Executor(ABC):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config
        '''构造即初始化：子类在 _init_executor 里拉起 worker'''
        self._init_executor()

    @abstractmethod
    def _init_executor(self) -> None:
        '''拉起 worker（单卡：造 WorkerWrapperBase；多卡：spawn/ray）'''
        ...

    def initialize_from_config(self, kv_cache_configs) -> None:
        '''KV 图纸下发：EngineCore._initialize_kv_caches 拿到图纸后调这里'''
        self.collective_rpc("initialize_from_config", args=(kv_cache_configs,))

    def determine_available_memory(self) -> list:
        '''真实 :193-194：同样一行 collective_rpc——广播到每个 worker 的
        determine_available_memory（Worker 侧跑 profile_run 量显存）。
        Multiproc/UniProc 都不覆写，直接继承本实现；多卡返回 list
        （每 rank 一个字节数，可能各不相同——定容时取 min 收敛）'''
        return self.collective_rpc("determine_available_memory")

    def get_kv_cache_specs(self) -> list:
        '''真实 :213：各 worker 的 KV 规格——RPC 分发到每个 worker 的
        get_kv_cache_spec（NPU 例：NPUWorker → NPUModelRunner →
        attn_utils.get_kv_cache_spec 逐层问 Attention 模块＋HiSparse 派生）。
        真实体就是一行 collective_rpc'''
        return self.collective_rpc("get_kv_cache_spec")

    def get_supported_kv_cache_layouts(self) -> list:
        '''真实 :216：各 worker 后端支持的布局（按偏好排序）'''
        return self.collective_rpc("get_supported_kv_cache_layouts")

    def execute_model(self, scheduler_output):
        '''真实 :244-250：广播 execute_model，回包取 [0]——
        NPU 例（TP=4）：4 个 worker 都跑，但只有 PP 末卡的
        NPUModelRunner 产出 ModelRunnerOutput（NPUWorker.execute_model
        在非末卡返回 None），所以取 rank 0（首组末卡）的即可'''
        output = self.collective_rpc(
            "execute_model", args=(scheduler_output,),
        )
        return output[0]

    @abstractmethod
    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False):
        '''在所有 worker 上执行同名方法（单卡＝直呼一个）'''
        ...

    def shutdown(self) -> None:
        self.collective_rpc("shutdown")

def select_executor_cls(distributed_executor_backend) -> type:
    '''真实 abstract.py:70-92：按部署形态挑 executor 类'''
    if distributed_executor_backend == "ray":
        from vllm.v1.executor.ray_executor_v2 import RayExecutorV2

        return RayExecutorV2
    if distributed_executor_backend == "mp":
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        return MultiprocExecutor
    if distributed_executor_backend == "uni":
        from vllm.v1.executor.uniproc_executor import UniProcExecutor

        return UniProcExecutor
    raise TypeError(f"unknown backend: {distributed_executor_backend}")
