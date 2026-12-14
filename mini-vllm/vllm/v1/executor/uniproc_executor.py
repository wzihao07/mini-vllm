'''对应真实文件：vllm/v1/executor/uniproc_executor.py（:51 起）'''
"""UniProcExecutor：单卡形态（注意大写 P）。兄弟实现见同目录：
multiproc_executor.py（每卡一个子进程）/ ray_executor_v2.py（多机 Ray）。
"""


class UniProcExecutor(Executor):
    def _init_executor(self) -> None:
        ''':52-75 造 worker 包装（rpc_rank=0）→ init_worker → init_device
        → load_model。真实实现还处理网卡/env 和弹性 EP'''
        '''→ vllm/v1/worker/worker_base.py :: WorkerWrapperBase'''
        from vllm.v1.worker.worker_base import WorkerWrapperBase

        self.driver_worker = WorkerWrapperBase(rpc_rank=0)
        self.driver_worker.init_worker(all_kwargs=[dict(vllm_config=self.vllm_config)])
        self.driver_worker.init_device()
        self.driver_worker.load_model()

    def execute_model(self, scheduler_output, non_block: bool = False):
        ''':119 走 RPC 风格（即便单卡也是这副形状——接口统一）'''
        output = self.collective_rpc("execute_model", args=(scheduler_output,), single_value=True)
        return output

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False, **kw):
        '''单卡实现：直呼 driver_worker 的同名方法'''
        return [getattr(self.driver_worker, method)(*args, **(kwargs or {}))]
