'''对应真实文件：vllm_ascend/worker/worker.py（:179/:639/:736/:954/:1015/:1063/:1254 起）'''
"""NPUWorker：NPU 插件的 Worker 子类——平台注入的落点。

怎么跳进来的（三级链条，全程无 if platform）：
①启动期 NPUPlatform 钩子（platform.py:1758-1766）：parallel_config.worker_cls
  为 "auto" 时改写成 hardware_profile.default_worker_cls
  ＝ "vllm_ascend.worker.worker.NPUWorker"（hardware_profile.py:422）
②WorkerWrapperBase.init_worker（worker_base.py:305-321）：
  resolve_obj_by_qualname(字符串) 反射出类
③MultiprocExecutor.worker_main → WorkerProc.__init__ → wrapper.init_worker
  造的就是它

NPU 侧完整启动链（多卡例：TP=4）：
MultiprocExecutor.make_worker_process → spawn worker_main（每卡一个）
  → WorkerProc(...) → WorkerWrapperBase.init_worker → 反射出 NPUWorker
  → NPUWorker.init_device（:639 设 NPU device＋HCCL 分布式）
  → _init_workspace_and_model_runner（继承 GPUWorker:562）
  → _make_model_runner 覆写（:674）→ NPUModelRunner（worker/v2/model_runner.py:162）

引擎生命周期全链（每步都有 NPU 覆写，方法按真实行号）：
init_device:639 → load_model:1015 → get_kv_cache_spec:1200 →
determine_available_memory:736 → initialize_from_config:1254 →
compile_or_warm_up_model:1063 → execute_model:954
"""

from vllm.distributed.kv_transfer.kv_transfer_state import (
    ensure_kv_transfer_initialized,
)
from vllm.utils.mem_utils import MemorySnapshot, memory_profiling
from vllm.v1.worker.gpu_worker import Worker as GPUWorker


class NPUWorker(GPUWorker):
    '''真实 :179：直接继承 GPU 侧 Worker——设备级生命周期主干全复用'''

    def __init__(self, vllm_config, local_rank, rank):
        '''真实 :180 起：torch_npu 初始化差异'''
        # init_device 末尾拍照定额度（真实 :601-603）：
        #   torch.npu.empty_cache()  ← 清掉加载期碎片再拍
        self.init_snapshot = MemorySnapshot(device=self.device)
        self.requested_memory = (
            self.init_snapshot.total_memory * self._get_gpu_memory_utilization()
        )
        '''requested_memory＝显存利用率 × 卡上总量——后面
        determine_available_memory 的收敛公式用它的视角扣非 KV 占用'''

    def init_device(self):
        '''真实 :639：设 NPU device、初始化 HCCL 分布式环境'''
        ...
        self._init_workspace_and_model_runner()

    def _init_workspace_and_model_runner(self) -> None:
        '''继承自 GPUWorker（:562）——工作区＋造 runner'''
        self.model_runner = self._make_model_runner()

    def load_model(self) -> None:
        '''真实 :1015 覆写（GPU 版 gpu_worker.py:586）：sleep 模式下
        权重装进 CaMemAllocator 的 "weights" 池——sleep 时整池让渡给
        系统，wake 时再抢回来；非 sleep 模式 nullcontext 直通'''
        # context = allocator.use_memory_pool(tag="weights")（:1018）
        # with context: self.model_runner.load_model(...)
        ...

    def get_kv_cache_spec(self) -> dict:
        '''真实 :1200 覆写（薄壳）：转给 NPUModelRunner.get_kv_cache_spec
        → attn_utils 逐层问规格＋HiSparse 派生'''
        return self.model_runner.get_kv_cache_spec()

    def determine_available_memory(self) -> int:
        '''真实 :736 覆写（GPU 版 gpu_worker.py:673）——NPU 差异四处：
        ①读 torch 峰值用 torch.npu.memory_stats（不是 torch.cuda）
        ②HiSparse 部署先 prepare_hisparse_workspaces 备好工作区
          再量显存（不然量出的余量不含 scratch，施工时 OOM）
        ③HiSparse 时 non_kv_cache_memory 沿用 Core 实测值
          （含此前 profile 遗留的 owner 池），不再重算
        ④**不跑** GPU 版 :708 的 profile_cudagraph_memory——ACLGraph
          的显存不在这段量（npugraph_memory_bytes:240 起始为 0，
          真捕获在 compile_or_warm_up_model 阶段、真图纸施工之后）。
          注意真实 :791 那句 "BEFORE graph capture" 注释是从 GPU 版
          继承的话术，本方法体内并无图捕获段'''
        # ② HiSparse 工作区先就位（真实 :748）
        if self.vllm_config.attention_config.hisparse_config is not None:
            from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

            prepare_hisparse_workspaces(
                self.vllm_config.compilation_config.static_forward_context)

        # profile：假前向量峰值（真实 :777-784）
        with memory_profiling(
            self.init_snapshot,
            weights_memory=int(self.model_runner.model_memory_usage),
        ) as profile_result:
            self.model_runner.profile_run(randomize_inputs=False)
            # ① NPU 峰值读取（真实 :783，GPU 版是 torch.cuda）：
            profile_torch_peak = torch.npu.memory_stats(self.device).get(
                "allocated_bytes.all.peak", 0)

        # 收敛（真实 :826）：请求额度 - 非 KV 占用
        self.available_kv_cache_memory_bytes = (
            self.requested_memory - profile_result.non_kv_cache_memory)
        return self.available_kv_cache_memory_bytes

    def initialize_from_config(self, kv_cache_config) -> None:
        """真实 :1254 覆写（GPU 版 gpu_worker.py:857 说 Allocate *GPU* KV
        cache，NPU 版 docstring 原话 Allocate *NPU* KV cache）。顺序敏感：
        connector 先看图纸再施工，施工后 Ascend 侧还有两件收尾"""
        # ① 投机解码（昇腾自研法）：dspark/dflash 的草稿注意力层名
        #    写进图纸（:1256-1273）——connector 规划 target 层
        #    scratch/池迁移前必须看到 loader 名下的草稿池
        # ② layerwise 复用规划（:1274-1284）：plan_layerwise_cache_reuse
        #    算出哪些层能共用一份 device 底衬 → apply 进图纸
        # ③ ensure_kv_transfer_initialized（:1285）——必须在
        #    initialize_kv_cache **之前**：施工会把 connector 无关的组
        #    （如 KV 共享层）注进图纸，晚了 connector 就看不见
        ensure_kv_transfer_initialized(self.vllm_config, kv_cache_config)
        # ④ 施工（:1291-1294）：allocation_context 把可丢弃的 KV 池
        #    限制在"底衬分配"——账本类元数据留池外，sleep/wake 不丢
        self.model_runner.initialize_kv_cache(
            kv_cache_config,
            kv_cache_allocation_context=self._maybe_get_memory_pool_context(
                tag="kv_cache"),
        )
        # ⑤ C8 v-scale connector 包装（:1297，Ascend 特有）
        # ⑥ needs_kv_cache_zeroing → _init_kv_zero_meta（:1301 起）
        #    ——调度器据此发 new_block_ids_to_zero，worker 侧消费

    def compile_or_warm_up_model(self) -> "CompilationTimes":
        '''真实 :1063 覆写：warmup 批次集合里剔除已被 ACLGraph 捕获
        覆盖的尺寸（图内跑过的不再逐尺寸热身）；真实注释原话
        "need to adapt for graph mode"'''
        ...

    def log_memory_stats(self) -> None:
        '''真实 :942 覆写：execute_model 每步打的显存水位
        （docstring 原话 "Profiles the torch reserved memory, torch
        allocated memory in execute_model()"）。NPU 差异：读数走
        torch.npu.memory_reserved/memory_allocated（GPU 版 torch.cuda）'''
        self.torch_reserved = torch.npu.memory_reserved()
        self.torch_allocated = torch.npu.memory_allocated()

    def execute_model(self, scheduler_output):
        '''真实 :954 覆写——薄壳，主干一行转 model_runner。
        NPU 侧多出的杂务（真实 :954-1000 节选）：
        · log_memory_stats()——torch.npu 显存水位打点
        · msmonitor 使能时 dp.step()——昇腾性能监控按步采样
        · PP（流水线并行）非末卡：把中间张量 isend 给下一卡，
          本方法返回 None（真身只在末卡产出 ModelRunnerOutput）'''
        self.log_memory_stats()  # torch.npu 显存打点（NPU 差异）
        # PP 非首卡先 irecv 上一卡的中间张量（真实 :970-983）
        # intermediate_tensors = get_pp_group().irecv_tensor_dict(...)
        return self.model_runner.execute_model(scheduler_output, intermediate_tensors=None)

    def _make_model_runner(self):
        '''真实 :674-687 覆写（GPU 版 :570 的平台钩子）：换 NPU runner'''
        from vllm_ascend.worker.v2.model_runner import NPUModelRunner

        model_runner = NPUModelRunner(self.vllm_config, self.device)
        return model_runner
