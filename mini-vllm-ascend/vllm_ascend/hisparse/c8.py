'''对应真实文件：vllm_ascend/hisparse/c8.py（87 行）'''
"""C8 量化：KV 行（nope/rope）与刻度分离存放，物理索引按行映射。

C8＝int8/fp8 存值＋per-block 刻度；配套 triton kernel 在
vllm_ascend/ops/triton/hisparse.py（经 triton-ascend 上 NPU）。
"""


def pack_c8_components(nope: torch.Tensor, rope: torch.Tensor,
                       scales: torch.Tensor) -> torch.Tensor:
    '''真实 :14：把 nope/rope 两段＋刻度打包成一个 C8 行布局'''


def c8_storage_view(cache: torch.Tensor) -> tuple:
    '''真实 :37：池张量的 C8 存储视图（值区/刻度区/行宽/容量 四元组）'''


def map_c8_physical_indices(indices: torch.Tensor, block: int,
                            stride_rows: int, capacity: int) -> torch.Tensor:
    '''真实 :63：逻辑行号 → C8 物理行号（按块步长换算——
    indexes_kv_by_block_stride 路线的寻址算术）'''


def compact_c8_indices(indices: torch.Tensor) -> torch.Tensor:
    '''真实 :77：索引去洞紧凑化（gather 前的清理）'''
