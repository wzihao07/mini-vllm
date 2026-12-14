'''对应真实文件：vllm_ascend/worker/v2/model_runner.py（:162 起）'''
"""NPUModelRunner：继承 Core 的 GPUModelRunner，NPU 化的差异点。

真实覆写清单（节选，行号为真）：__init__:179 / pcp_manager_cls:341 /
load_model:344 / sample_tokens:388 / pool:417 / get_kv_cache_spec:427 /
_init_kv_zero_meta:439 / _initialize_kv_cache_upstream:461 /
initialize_kv_cache:492 / _register_sparse_kv_caches:711 /
capture_model:742 / execute_model:764 / profile_run:878
"""

'''→ vllm/v1/worker/gpu/model_runner.py :: GPUModelRunner（父类）'''
from vllm.v1.worker.gpu.model_runner import GPUModelRunner


class NPUModelRunner(GPUModelRunner):
    '''插件架构：Ascend 不重写执行流水（load_model → 两遍 initialize_kv_cache
    → execute_model 主干继承 Core 的 gpu 路径——目录名 "gpu" 是历史叫法），
    只覆写设备相关的差异点'''

    def __init__(self, vllm_config, device: torch.device):
        super().__init__(vllm_config, device)
        ...

    def load_model(self, load_dummy_weights: bool = False, *args, **kwargs) -> None:
        ''':344 装载差异：torch_npu 环境下的权重加载/格式处理'''
        ...

    def get_kv_cache_spec(self) -> dict:
        '''真实 :427 覆写：点 get_kv_cache_spec 跳 →
        vllm_ascend/worker/v2/attn_utils.py（逐层问规格＋HiSparse 派生）'''
        from vllm_ascend.worker.v2.attn_utils import get_kv_cache_spec

        return get_kv_cache_spec(self.vllm_config)

    def initialize_kv_cache(self, kv_cache_config, *args, **kwargs) -> None:
        ''':492 两遍跑覆写：Core 流程＋Ascend 侧差异
        （_initialize_kv_cache_upstream、_register_sparse_kv_caches）'''
        ...

    def _init_kv_zero_meta(self) -> None:
        ''':439 KV zeroer 的元数据初始化——真实调用方
        NPUWorker.initialize_from_config 第六步（needs_kv_cache_zeroing
        时）：调度器据此发 new_block_ids_to_zero，本侧备好账本'''
        ...

    def profile_run(self, randomize_inputs: bool = False) -> None:
        '''真实 :878 覆写（GPU 版在 gpu/model_runner.py）。NPU 差异两处
        （docstring 原话节选）：
        · MoE 模型要多跑一遍 mc2_tokens_capacity 的假前向——给 MC2
          算子预留 HCCL buffer，再跑标准 profile_run
        · override_mrv2_in_profile_run(True)——profile 期间强制 MoE
          负载均衡（量的峰值才是稳态峰值）
        真实调用方：NPUWorker.determine_available_memory（worker.py:779）
        ——在 memory_profiling 上下文里跑，量出非 KV 占用'''
        # sparse KV offload 使能时先备 topk profile 缓冲（:884-886）
        # MC2 分支（:890-903）：先 dummy_run(mc2_tokens_capacity, ...) 预留
        # HCCL buffer，再 super().profile_run(**profile_kwargs)（:905）
        super().profile_run(randomize_inputs=randomize_inputs)

    def capture_model(self, *, profile_only: bool = False) -> int:
        '''真实调用方：Executor.compile_or_warm_up_model 经 worker 链下来'''
        ''':742 图捕获用 ACLGraph（而不是 CUDA graph）——HiSparse 的
        reset_capture_state → reset_hot_state 链路为图捕获准备'''
        ...

    def execute_model(self, scheduler_output, intermediate_tensors=None,
                      dummy_run: bool = False, is_profile: bool = False,
                      *args, **kwargs):
        '''真实 :764 覆写——super().execute_model 主干复用 Core 的
        GPUModelRunner，NPU 侧在前后插自己的活：
        · d2h_retire（真实 :805，sparse KV offload 路径）：被抢占请求
          的 KV 先从 device 池退驻 host——PR #20289 的成果。注意路线：
          sparse KV offload 与 HiSparse **互斥**（platform 配置期校验），
          HiSparse 部署下 d2h_enabled=False 空转；HiSparse 的每步头尾
          协议是 mirror.begin_execution/finish_forward（host_mirror.py）
        · finish_execution(failed=...)（真实 :810）：无论成败都要
          收尾 model_state（失败也要释放步内锁住的槽位）'''
        # d2h_retire(self, scheduler_output.preempted_req_ids)  ← :805（sparse KV offload 路径，HiSparse 下空转）
        output = super().execute_model(
            scheduler_output,
            intermediate_tensors=intermediate_tensors,
            dummy_run=dummy_run,
            is_profile=is_profile,
        )
        # finally: self.model_state.finish_execution(failed=...)  ← :810
        return output
