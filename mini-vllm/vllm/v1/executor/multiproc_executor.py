'''对应真实文件：vllm/v1/executor/multiproc_executor.py（:149/:742/:996 起）'''
"""MultiprocExecutor：单机多卡形态——每张卡 spawn 一个 Worker 子进程。

真实类清单：MultiprocExecutor:149 / UnreadyWorkerProcHandle:705 /
WorkerProcHandle:715 / WorkerProc:742（worker 侧进程主体，含 worker_main:996）。
例：单机 4 卡 TP=4 → 1 前台 + 1 EngineCoreProc + 4 Worker 子进程。
"""

from vllm.v1.executor.abstract import Executor


class MultiprocExecutor(Executor):
    def _init_executor(self) -> None:
        ''':156-260 启动期四件事：
        ①校验 world_size ＝ TP×PP×PCP（DP 不在内——一个 Executor 只服务
          一个 DP rank，多 DP 副本是多个引擎核心的事，由客户端层分发）
        ②建广播消息队列 rpc_broadcast_mq（MessageQueue:202——发 SchedulerOutput 用）
        ③逐 rank 调 make_worker_process spawn worker 子进程（:234/:847）
        ④等全部 worker 就绪（wait_until_ready:294）'''
        tp_size, pp_size, pcp_size = self._get_parallel_sizes()
        assert self.world_size == tp_size * pp_size * pcp_size
        self.rpc_broadcast_mq = MessageQueue(...)
        scheduler_output_handle = self.rpc_broadcast_mq.export_handle()
        for rank in range(self.world_size):
            handle = WorkerProc.make_worker_process(
                vllm_config=self.vllm_config,
                local_rank=rank % self.local_world_size,
                rank=rank,
                distributed_init_method=...,
                input_shm_handle=scheduler_output_handle,
                is_driver_worker=(rank == 0),
            )
        self.rpc_broadcast_mq.wait_until_ready()
        '''每 worker 一条回复队列（handle 由子进程就绪握手上报——真实
        :73 的 peer_response_handles 交换）——get_response 从这 dequeue'''
        self.response_mqs = [handle.response_mq for handle in handles]

    def execute_model(self, scheduler_output, non_block: bool = False):
        ''':430-443：走 collective_rpc——广播一份 + 收各家输出，
        以 unique_reply_rank（＝output_rank，rank0）的回复为准'''
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            unique_reply_rank=self.output_rank,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
            kv_output_aggregator=self.kv_output_aggregator,
            ec_output_aggregator=self.ec_output_aggregator,
        )

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None, non_block=False, unique_reply_rank=None, kv_output_aggregator=None, ec_output_aggregator=None):
        '''真实 :471-565：多卡版的 RPC 实现。
        发：真实用 shm_broadcast——SchedulerOutput 经共享内存广播，
        各 worker 收同一份（"副本"由共享内存机制承担，不是复制 N 份）；
        :516 enqueue((send_method, args, kwargs, output_rank)) 一条消息进队列。
        收：get_response 闭包（:522）逐家 response_mq dequeue
        (status, result) 二元组——status 是 worker 侧塞回复时打的标签
        （SUCCESS / FAILURE / 带连接器输出的失败），失败非容错模式直接抛；
        聚合：_aggregate（:497）取 outputs[output_rank]，各 aggregator
        （KV/EC 输出聚合器）把各家连接器输出合并进去——即"取齐"。
        真实返回 FutureWrapper（:92）——result() 时才跑 get_response
        （non_block 异步路径）；本教学版同步收完直接返回'''
        self.rpc_broadcast_mq.enqueue((method, args, kwargs, unique_reply_rank))

        aggregators = [a for a in (kv_output_aggregator, ec_output_aggregator) if a is not None]

        def get_response():
            '''真实 :522 闭包：逐家 dequeue 收回复（status, result）'''
            responses = []
            response_mqs = (self.response_mqs[unique_reply_rank],) if unique_reply_rank is not None else self.response_mqs
            for mq in response_mqs:
                status, result = mq.dequeue(timeout=timeout)
                if status != "SUCCESS":
                    '''真实：FAILURE 直接 raise RuntimeError（容错模式
                    降级收 KVConnectorOutput）——教学版抛错即可'''
                    raise RuntimeError(f"RPC call to {method} failed: {result}")
                responses.append(result)
            return responses

        def _aggregate(responses):
            '''真实 :497-506：取 output_rank 的结果＋aggregator 合并'''
            rank = unique_reply_rank or 0
            result = responses[rank]
            for a in aggregators:
                result = a.aggregate(responses, output_rank=rank)
            return result

        return _aggregate(get_response())


class WorkerProc:
    '''worker 侧进程主体（:742 起）。__init__（:782-830）：
    ①造 WorkerWrapperBase(rpc_rank, global_rank) → init_worker
    ②worker.init_device()（绑自己的卡）
    ③worker.load_model()（装自己那份模型＋TP 切分权重）
    ④建 worker_response_mq（自己的回复队列，父进程从这收）'''

    def __init__(self, vllm_config, local_rank, rank):
        wrapper = WorkerWrapperBase(rpc_rank=local_rank, global_rank=rank)
        wrapper.init_worker(all_kwargs)
        self.worker = wrapper
        self.worker.init_device()
        self.worker.load_model()
        self.worker_response_mq = MessageQueue(...)
        '''父进程侧持 response_mqs 列表（每 worker 一条，构造时由
        make_worker_process 传 handle 过去——见 :209 export_handle）；
        get_response 从这些队列 dequeue 收回复'''

    @staticmethod
    def make_worker_process(vllm_config, local_rank, rank, distributed_init_method, input_shm_handle, shared_worker_lock, is_driver_worker) -> "UnreadyWorkerProcHandle":
        '''真实 :847-895：spawn 一个 worker 子进程。
        input_shm_handle＝广播队列的共享内存句柄（收 SchedulerOutput 用）；
        ready/death 两根管道：子进程就绪上报、父进程死亡检测'''
        context = get_mp_context()
        ready_reader, ready_writer = context.Pipe(duplex=False)
        death_reader, death_writer = context.Pipe(duplex=False)
        proc = context.Process(target=WorkerProc.worker_main, kwargs=dict(
            vllm_config=vllm_config, local_rank=local_rank, rank=rank,
            input_shm_handle=input_shm_handle, is_driver_worker=is_driver_worker,
            ready_pipe=ready_writer, death_pipe=death_writer,
        ))
        proc.start()
        return UnreadyWorkerProcHandle(proc, ready_reader)

    @staticmethod
    def worker_main(*args, **kwargs):
        '''真实 :996-1090：子进程入口（spawn 的 target）。四段：
        ①配置日志＋信号处理（SIGTERM/SIGINT → 优雅退出）
        ②关掉从父进程继承的其他管道 fd（防 fork 下 EOF 失效）
        ③构造 WorkerProc（→内部造 WorkerWrapperBase→Worker→ModelRunner，
          init_device＋load_model 都在此时完成）
        ④就绪上报（ready_writer 写 READY 握手，父进程 wait_until_ready 收）
        → 进入 worker_busy_loop 死循环'''
        worker = WorkerProc(*args, **kwargs)
        worker.monitor_death_pipe(death_pipe, shutdown_requested)
        worker.ready_writer.send({"status": WorkerProc.READY_STR})
        worker.rpc_broadcast_mq.wait_until_ready()
        worker.worker_response_mq.wait_until_ready()
        worker.worker_busy_loop()

    def worker_busy_loop(self):
        '''真实 :1188-1196：worker 的主循环（对偶于 EngineCoreProc.run_busy_loop）
        收：rpc_broadcast_mq.dequeue(indefinite=True)——阻塞等广播队列的下一条
        执行：_execute_worker_rpc——按方法名 getattr(self.worker, method) 调用
        （execute_model/init_device/load_model/shutdown 全经这条统一通道）'''
        while True:
            rpc_request = self.rpc_broadcast_mq.dequeue(indefinite=True)
            self._execute_worker_rpc(rpc_request)

    def _execute_worker_rpc(self, rpc_request):
        '''真实 :1198 起：一条 RPC 一个栈帧（方便看门狗定位卡死）。
        method 是 str → getattr(self.worker, method)；
        是 bytes → cloudpickle 反序列化的自定义可调用'''
        method, args, kwargs, output_rank = rpc_request
        func = getattr(self.worker, method)
        result = func(*args, **kwargs)
        self.worker_response_mq.enqueue(result)
