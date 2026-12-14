'''对应真实文件：vllm/v1/worker/gpu_worker.py（:216 起）'''
"""Worker：GPU 侧的设备级生命周期管家（真实文件 1800+ 行，此处只留骨架）。"""

from vllm.v1.worker.worker_base import WorkerBase


class Worker(WorkerBase):
    def __init__(self, vllm_config, local_rank, rank):
        ...

    def init_device(self):
        '''设 device、初始化分布式环境（真实 :451 起）'''
        ...
        self._init_workspace_and_model_runner()

    def _init_workspace_and_model_runner(self) -> None:
        '''真实 :562：建工作区管理器，然后造 runner'''
        self.model_runner: GPUModelRunner = self._make_model_runner()

    def _make_model_runner(self) -> "GPUModelRunner":
        '''真实 :570 原话："Construct the platform's model runner; subclasses
        override this."——NPUWorker._make_model_runner（worker/worker.py:674）
        覆写本方法返回 NPUModelRunner'''
        '''→ vllm/v1/worker/gpu/model_runner.py :: GPUModelRunner'''
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner

        return GPUModelRunner(self.vllm_config, self.device)

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        '''真实 :586：转给 runner'''
        self.model_runner.load_model(load_dummy_weights=load_dummy_weights)

    def determine_available_memory(self) -> int:
        '''真实 :673：先跑 profile（假前向），量出"扣掉模型后剩多少"。
        也支持 kv_cache_memory_bytes 直接指定、跳过 profile。
        NPU 版覆写：vllm_ascend/worker/worker.py:736（差异：
        torch.npu.memory_stats 读峰值、HiSparse 先备工作区、
        **不跑** profile_cudagraph_memory——npugraph_memory_bytes:240
        起始为 0，ACLGraph 显存不在这段量）'''
        self.model_runner.profile_run(randomize_inputs=True)
        # 真实 :707-708：量图池显存（仅 cuda_alike/xpu 且图模式≠NONE）——
        # 里面触发第一遍占位施工 initialize_kv_cache(minimal_config,
        # is_profiling=True)，量完即拆
        cudagraph_memory_estimate = 0
        if current_platform.is_cuda_alike() and cudagraph_mode != CUDAGraphMode.NONE:
            cudagraph_memory_estimate = self.model_runner.profile_cudagraph_memory()
        return self.init_snapshot.free_memory - self.profile_peak - cudagraph_memory_estimate

    def execute_model(self, scheduler_output):
        '''NPU 版覆写：vllm_ascend/worker/worker.py:954（差异：
        torch.npu 显存打点、msMonitor、PP 中间张量收发）'''
        return self.model_runner.execute_model(scheduler_output)

    def initialize_from_config(self, kv_cache_configs):
        self.model_runner.initialize_kv_cache(kv_cache_configs[0])
