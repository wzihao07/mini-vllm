'''对应真实文件：vllm/v1/worker/worker_base.py（:47/:240）'''
"""WorkerBase（worker 的抽象基类）＋ WorkerWrapperBase（executor 面前的包装）。"""


class WorkerBase:
    """worker 的基类：设备级生命周期管家，持有 model_runner。"""

    def __init__(self, vllm_config):
        self.vllm_config = vllm_config

    def init_device(self):
        '''初始化卡/驱动上下文（GPU 版在 gpu_worker.py；NPU 版在
        vllm_ascend 的 Worker 子类）'''
        ...

    def load_model(self):
        '''装模型（转给 model_runner.load_model）'''
        ...

    def get_kv_cache_spec(self) -> dict:
        '''真实 :106：KV 规格——真实调用方 EngineCore._initialize_kv_caches
        经 Executor.get_kv_cache_specs（RPC 到各 worker）→ 本方法 →
        model_runner.get_kv_cache_spec（实现本体，逐层问 Attention 模块）'''
        return self.model_runner.get_kv_cache_spec()

    def compile_or_warm_up_model(self) -> "CompilationTimes":
        '''真实 :124：编译/热身——真实调用方 Executor.compile_or_warm_up_model（abstract.py:137）'''
        ...


class WorkerWrapperBase:
    """executor 面前的薄包装（:240，注意：真实不继承 WorkerBase——
    裸类才能让 __getattr__ 兜底转发生效）：懒构造真 worker、转发方法。

    ★平台插件从这里进场（真实 :305-321 init_worker 体内）：
    worker_cls 是 parallel_config.worker_cls 字符串（默认 "auto"），
    NPUPlatform 启动钩子（platform.py:1758-1766）已把 "auto" 改写成
    "vllm_ascend.worker.worker.NPUWorker"（hardware_profile.py:422）；
    包装层 resolve_obj_by_qualname(字符串) 反射出类并构造——
    全程无 if platform 判断，插件靠"改配置字符串＋反射"完成注入。"""

    def init_worker(self, all_kwargs):
        """真实 :305-321：按 worker_cls 字符串反射出 Worker 类并构造。
        NPU 场景此刻 worker_class 已是 NPUWorker（NPUWorker(GPUWorker)）"""
        parallel_config = self.vllm_config.parallel_config
        if isinstance(parallel_config.worker_cls, str):
            worker_class = resolve_obj_by_qualname(parallel_config.worker_cls)
        self.worker = worker_class(**all_kwargs[0])

    def __getattr__(self, attr):
        """真实 :366：属性兜底转发——只在正常查找失败时触发（Python 语义）。
        executor 调 wrapper.load_model() 时 wrapper 类上没有这个方法 →
        经这里转发给真 Worker.load_model → 再到 model_runner.load_model
        （实现本体）。所以"点 load_model 跳到 model_runner"反映的正是
        这条真实执行链的终点"""
        return getattr(self.worker, attr)
