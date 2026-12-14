'''对应真实文件：vllm/v1/engine/core.py'''
"""EngineCore（心脏，:129）＋ EngineCoreProc（ZMQ 包装子类，:1328）。
"""


class EngineCore:
    """Inner loop of vLLM's Engine.（真实 docstring 原话）"""

    def __init__(self, vllm_config, executor_class, log_stats):
        ''':174 造 Scheduler（它进而造 KVCacheManager 和 connector，见 scheduler.py）'''
        from vllm.v1.core.sched.scheduler import Scheduler

        self.scheduler = Scheduler(vllm_config)
        '''真实选型在 executor/abstract.py:70-92 select_executor_cls：
        按 distributed_executor_backend 挑（"mp" 多卡 Multiproc /
        "uni" 单卡 UniProc / "ray" 多机）。例子里默认多卡'''
        from vllm.v1.executor.abstract import select_executor_cls

        self.model_executor = select_executor_cls(distributed_executor_backend)(vllm_config)
        ''':145 _initialize_kv_caches：量显存（profile 遍）→ 出 KV 图纸 → 下发施工'''
        self._initialize_kv_caches(vllm_config)
        '''图纸落地后：编译/热身（图捕获）——经 Executor（真实 abstract.py:137）'''
        self.model_executor.compile_or_warm_up_model()

    def _initialize_kv_caches(self, vllm_config):
        ''':273 真实链：get_kv_cache_specs（各 worker 规格）→
        get_global_kv_cache_groups（跨 worker 合并分组）→
        determine_available_memory（profile 遍量显存）→
        get_kv_cache_configs（分组/定容/收敛，见 kv_cache_planning.py）→
        initialize_from_config（图纸下发，worker 第二遍跑真实施工）'''
        '''worker 规格（RPC 到各 worker 调 WorkerBase.get_kv_cache_spec）'''
        kv_cache_specs = self.model_executor.get_kv_cache_specs()
        global_groups = get_global_kv_cache_groups(vllm_config, kv_cache_specs)
        available_memory = self.model_executor.determine_available_memory()
        from vllm.v1.core.kv_cache_planning import get_kv_cache_configs

        self.model_executor.initialize_from_config(
            get_kv_cache_configs(vllm_config, kv_cache_specs, available_memory, global_groups)
        )

    def add_request(self, request, request_wave: int = 0):
        ''':436 请求入调度器的等待队列'''
        self.scheduler.add_request(request)

    def abort_requests(self, request_ids: list[str]):
        ''':482 批量撤回'''
        self.scheduler.remove_requests(request_ids)

    def step(self) -> tuple[dict[int, EngineCoreOutputs], bool]:
        ''':713 每步心跳：调度出计划 → worker 前向 → 调度器记账。
        返回（各客户端的输出包, 本步是否真跑了模型）'''
        scheduler_output = self.scheduler.schedule()
        model_output = self.model_executor.execute_model(scheduler_output)
        self.scheduler.update_from_output(model_output)
        return {0: EngineCoreOutputs.from_model_output(model_output)}, True


class EngineCoreProc(EngineCore):
    """ZMQ-wrapper for running EngineCore in background process.（真实原话）

    子进程里跑的实例就是它——既是心脏（继承 EngineCore），又加了
    ZMQ 收发。前台从不实例化它。
    """

    def __init__(self, vllm_config, executor_class, log_stats, input_queue, output_queue):
        '''握手后接上两条队列；step_fn 绑到自身的 step'''
        super().__init__(vllm_config, executor_class, log_stats)
        self.input_queue = input_queue    # 收前台消息
        self.output_queue = output_queue  # 发输出给前台
        self.step_fn = self.step

    @staticmethod
    def run_engine_core(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
        '''进程入口（Process(target=...) 指向这里）：只有子进程执行本方法。
        连上前台建的两条队列 → 构造 EngineCoreProc → 进 run_busy_loop。
        真实签名还带握手/唤醒/信号处理（wakeup_engine、signal_handler）'''
        engine_core = EngineCoreProc(*args, **kwargs)
        engine_core.run_busy_loop()

    def run_busy_loop(self):
        '''主循环：有活干活（step＋发输出），没活收输入'''
        while self.is_running():
            if self.has_work():
                self._process_engine_step()
            else:
                self._process_input_queue()

    def _process_engine_step(self):
        '''step 一轮，把 EngineCoreOutputs 塞进 output_queue（真实 :1885 起）'''
        outputs, model_executed = self.step_fn()
        for output in outputs.items():
            self.output_queue.put_nowait(output)

    def _process_input_queue(self):
        '''收输入队列消息（真实 :493 起）：EngineCoreRequest → add_request；
        AbortRequest → abort_requests；ShutdownRequest → 退出'''
        msg = self.input_queue.recv()
        if msg.is_abort:
            self.abort_requests([msg.request_id])
        elif msg.is_new_request:
            self.add_request(msg.request)

    def is_running(self) -> bool: ...
    def has_work(self) -> bool: ...

    def shutdown(self):
        '''关停链：EngineCore → Executor.shutdown（abstract.py:390）→ worker'''
        self.model_executor.shutdown()
