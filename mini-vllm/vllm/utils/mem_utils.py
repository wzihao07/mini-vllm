'''对应真实文件：vllm/utils/mem_utils.py（:105/:198/:230 起）'''
"""显存快照与 profile 量测：determine_available_memory 的度量底座。

NPU 例：NPUWorker.init_device 末尾拍 MemorySnapshot，
determine_available_memory 在 memory_profiling 上下文里跑假前向，
出的 MemoryProfilingResult 喂给收敛公式。
"""


class MemorySnapshot:
    """真实 :105：某一时刻的显存水位（dataclass，字段为真）"""

    torch_peak: int = 0
    '''已分配张量的峰值（NPU 上来自
    torch.npu.memory_stats(...).get("allocated_bytes.all.peak")，:140）'''
    free_memory: int = 0
    total_memory: int = 0
    '''free/total 来自 torch.accelerator.get_memory_info(device)（:143）——
    NPU 上即昇腾驱动报的卡上空闲/总量'''

    def __sub__(self, other: "MemorySnapshot") -> "MemorySnapshot":
        '''真实 :168-174：两次快照相减＝这段窗口的增量'''
        ...


class MemoryProfilingResult:
    """真实 :198：profile 跑完的结算单（dataclass，字段为真）"""

    torch_peak_increase: int = 0
    '''profile 期间 torch 分配峰值的抬升（激活开销）'''
    non_torch_increase: int = 0
    '''非 torch 侧的增量（NPU 上的 workspace/CANN 上下文等）'''
    weights_memory: int = 0
    non_kv_cache_memory: int = 0
    '''非 KV 占用合计（真实 :800：non_torch_increase +
    torch_peak_increase + weights_memory——HiSparse 时沿用 Core 实测）'''
    before_profile: MemorySnapshot
    after_profile: MemorySnapshot


def memory_profiling(init_snapshot, weights_memory: int):
    '''真实 :230：@contextmanager——进去前拍快照，出来算增量，
    yield MemoryProfilingResult 给 with 体用'''
    ...
