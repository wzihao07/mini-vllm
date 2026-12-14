'''对应真实文件：vllm/v1/engine/core_client.py'''
"""对讲机家族（前台侧客户端）＋模式工厂。

真实类清单（v0.34.0 行号）：
EngineCoreClient(ABC):96 / InprocClient:392 / MPClient:628 /
SyncMPClient:985 / AsyncMPClient:1181 / DPAsyncMPClient:1538 /
DPLBAsyncMPClient:1777
"""

from abc import ABC, abstractmethod

from vllm.v1.engine.core import EngineCore, EngineCoreProc


class EngineCoreClient(ABC):
    """接口＋工厂。真实 docstring 原话（子类用途）：
    * InprocClient: In process EngineCore (for V0-style LLMEngine use)
    * SyncMPClient: ZMQ + background proc EngineCore (for LLM)
    * AsyncMPClient: ZMQ + background proc EngineCore w/ asyncio (for AsyncLLM)
    """

    @staticmethod
    def make_client(multiprocess_mode: bool, asyncio_mode: bool, vllm_config, executor_class, log_stats, renderer=None):
        '''模式矩阵（谁挑实现：AsyncLLM 不走这里——它直连 make_async_mp_client；
        LLMEngine 走这里传 asyncio_mode=False）：
        asyncio 且非多进程 → NotImplementedError（真实原话：不支持）
        多进程＋asyncio    → make_async_mp_client（AsyncLLM 路线）
        多进程＋同步       → SyncMPClient（LLM 离线路线）
        都否               → InprocClient（同进程，引擎核心住前台）
        '''
        if asyncio_mode and not multiprocess_mode:
            raise NotImplementedError("Running EngineCore in asyncio without multiprocessing")
        if multiprocess_mode and asyncio_mode:
            return EngineCoreClient.make_async_mp_client(vllm_config, executor_class, log_stats, renderer=renderer)
        if multiprocess_mode and not asyncio_mode:
            return SyncMPClient(vllm_config, executor_class, log_stats, renderer=renderer)
        return InprocClient(vllm_config, executor_class, log_stats)

    @staticmethod
    def make_async_mp_client(vllm_config, executor_class, log_stats, client_addresses=None, client_count=1, client_index=0, renderer=None):
        '''AsyncLLM 的入口（async_llm.py:194 调这里）。DP 分支＝用户视角的
        "三种客户端怎么挑"：外部 LB → 每 rank 一个客户端；内部 LB → 自均衡'''
        parallel_config = vllm_config.parallel_config
        client_args = (vllm_config, executor_class, log_stats, client_addresses, client_count, client_index)
        if parallel_config.data_parallel_size > 1:
            if parallel_config.data_parallel_external_lb:
                '''External load balancer - client per DP rank.（真实注释原话）'''
                return DPAsyncMPClient(*client_args, renderer=renderer)
            '''Internal load balancer - client balances to all DP ranks.'''
            return DPLBAsyncMPClient(*client_args, renderer=renderer)
        return AsyncMPClient(*client_args, renderer=renderer)

    @abstractmethod
    def shutdown(self, timeout=None): ...
    @abstractmethod
    def get_output(self): ...


class InprocClient(EngineCoreClient):
    """同进程实现：唯一直接持引擎核心的客户端（self.engine_core）。"""

    def __init__(self, vllm_config, executor_class, log_stats):
        '''心脏直接造在前台进程里——没有子进程、没有队列。
        → vllm/v1/engine/core.py :: EngineCore.__init__'''
        self.engine_core = EngineCore(vllm_config, executor_class, log_stats)

    def add_request(self, request):
        return self.engine_core.add_request(request)

    def get_output(self):
        return self.engine_core.step()

    def shutdown(self, timeout=None): ...


class MPClient(EngineCoreClient):
    """跨进程基类：spawn 子进程＋只握 ZMQ 队列句柄。

    子进程里跑的是 EngineCoreProc（它继承 EngineCore——所以"子进程里
    的心脏"和"进程外壳"是同一个实例）。
    DP 关键（真实 engine/utils.py:272-288 launch_core_engines）：
    spawn 循环按 local_engine_count 次数执行——DP>1 时本客户端
    拉起的是【一队】EngineCoreProc（名字 EngineCore_DP0/DP1/...），
    不是单个！单 DP 时队里只有一个。子类决定怎么用这队：
    DPAsyncMPClient＝一 rank 一客户端（外部 LB）；
    DPLBAsyncMPClient＝一个客户端接全队＋自均衡（get_core_engine_for_request:1819
    按各家 inflight/waiting 计分挑最闲的 eng_index）。
    """

    def __init__(self, *client_args, renderer=None):
        '''真实：经 launch_core_engines（utils.py:272 起）按引擎数 spawn'''
        self.processes = []
        for index in range(local_engine_count):
            self.processes.append(
                context.Process(
                    target=EngineCoreProc.run_engine_core,
                    name=f"EngineCore_DP{start_index + index}" if is_dp else "EngineCore",
                    kwargs=common_kwargs | {"dp_rank": start_index + index},
                )
            )
        '''每引擎一对 ZMQ 队列＋就绪握手；renderer：MM 预热在 fork 后
        由客户端后台启动（与引擎加载重叠）'''


    def shutdown(self, timeout=None):
        '''握手退场：发 ShutdownRequest，子进程 run_busy_loop 收到后退出'''
        self.input_queue.send(serialize(ShutdownRequest()))


class SyncMPClient(MPClient):
    """同步版（LLM 离线路线）：调用方主动驱动收发，无后台协程"""

    def add_request(self, request):
        '''真实 :1021：经 _send_input 发送 ADD 消息'''
        self._send_input(ADD, request)

    def abort_requests(self, request_ids):
        '''真实 :1025：经 _send_input 发送 ABORT'''
        self._send_input(ABORT, request_ids)

    def _send_input(self, request_type, request):
        '''真实 :1072：发 (Identity, RequestType, SerializedRequest) 三元组进输入队列'''
        self.input_queue.send(serialize((self.core_engine, request_type, request)))


class AsyncMPClient(MPClient):
    """异步版（AsyncLLM 路线）：后台 output_handler 协程持续泵输出队列、
    按 request_id 分发给各请求的等待者"""

    async def add_request_async(self, request):
        self.input_queue.send(serialize(request))

    async def get_output_async(self):
        '''等后台泵协程分发过来（不直接碰队列）'''
        ...




class DPAsyncMPClient(AsyncMPClient):
    """DP＋外部负载均衡：每个 DP rank 一个客户端，路由由外部 LB 决定"""


class DPLBAsyncMPClient(DPAsyncMPClient):
    """DP＋内部负载均衡：一个客户端接全部 DP rank 的队列，
    自己把请求均衡地发出去（真实 :1819-1868 get_core_engine_for_request：
    逐引擎比 score＝max(client_count×inflight, waiting+running)，
    挑分最低的 eng_index 下单）"""

    def get_core_engine_for_request(self, request) -> int:
        '''真实 :1819-1868：轮询全队引擎的负载计数，挑最闲的 rank'''
        current_counts = self.engine_counts
        num_engines = len(current_counts)
        eng_index = 0
        for i in range(num_engines):
            idx = (self.eng_start_index + i) % num_engines
            '''score 低＝更闲（inflight 在途/等待/运行三账取最大）'''
            score = max(self.client_count * current_counts[idx][0],
                        current_counts[idx][1] + current_counts[idx][2])
            if score < best_score:
                eng_index = idx
        current_counts[eng_index][0] += self.client_count
        return eng_index
